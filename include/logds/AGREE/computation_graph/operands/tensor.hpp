// tensor.hpp - Tensor<A>: Python "Tensor" equivalent (data, grad, name, requires_grad, shape prototype).
#pragma once
#include <algorithm>
#include <utility>
#include "logds/AGREE/computation_graph/operands/backends/backend.hpp"
#include "logds/AGREE/computation_graph/operands/operand_cache.hpp"
#include "logds/AGREE/computation_graph/operands/intermediate/sparse_coo.hpp"   // complete coo::Coo: CompactGrad::stamp/realign use its members (operand_cache.hpp only forward-declares it)

namespace logds::AGREE {

enum class TensorKind { Input, Parameter, Intermediate };

template <class A>
struct Tensor {
    std::optional<A> data;
    std::optional<A> grad;
    // COMPACT gradient of a sparse parameter with a fixed mask (JIT / in-place mode): only the nnz values at the stored cells (storage order of `pattern`), no dense buffer. The dense `grad` is
    // built from it only when somebody reads it (materialize_compact: optimisers, clipping, users). While `cg.valid` the dense `grad` is logically zero plus this.
    // `v` is in the storage order the pattern had WHEN IT WAS COMPUTED (reorders / order): a planner may re-store the shared pinned Coo in another loop order afterwards (the forward / transposed SpMM of
    // the same parameter), so the values are re-aligned to the pattern's current order before they are added to or scattered (realign()).
    struct CompactGrad {
        std::shared_ptr<const coo::Coo> pattern; std::vector<float> v; bool valid = false; std::size_t reorders = 0; std::vector<int> order;
        void stamp() { reorders = pattern ? pattern->reorders() : 0; order = pattern ? pattern->order() : std::vector<int>{}; }
        void realign() {
            if (!valid || !pattern || pattern->reorders() == reorders) return;
            const coo::Coo& p = *pattern; const std::size_t n = p.nnz(), r = p.dims.size();
            std::vector<int> ord = order; if (ord.empty()) { ord.resize(r); for (std::size_t a = 0; a < r; ++a) ord[a] = static_cast<int>(a); }
            std::vector<std::pair<std::uint64_t, std::uint32_t>> pk(n);   // (key packed in the OLD level order, entry in the new storage order)
            for (std::size_t j = 0; j < n; ++j) {
                std::uint64_t k = p.original_key(j); std::int64_t co[16] = {};
                for (std::size_t a = r; a-- > 0;) { co[a] = static_cast<std::int64_t>(k % static_cast<std::uint64_t>(p.dims[a])); k /= static_cast<std::uint64_t>(p.dims[a]); }
                std::uint64_t q = 0; for (std::size_t l = 0; l < r; ++l) q = q * static_cast<std::uint64_t>(p.dims[static_cast<std::size_t>(ord[l])]) + static_cast<std::uint64_t>(co[static_cast<std::size_t>(ord[l])]);
                pk[j] = {q, static_cast<std::uint32_t>(j)};
            }
            std::sort(pk.begin(), pk.end());   // position in the old storage order = rank of the old packed key
            std::vector<float> nv(n); for (std::size_t rank = 0; rank < n; ++rank) nv[pk[rank].second] = v[rank];
            v = std::move(nv); stamp();
        }
    } cg;
    std::string name;
    bool requires_grad = false;
    Shape shape_prototype;
    TensorKind kind = TensorKind::Intermediate;
    std::shared_ptr<OperandCache> cache = std::make_shared<OperandCache>();   // density / COO view of `data`, valid for one step (operand_cache.hpp)

    Tensor(std::optional<A> d, std::string n, bool rg, Shape proto, TensorKind k = TensorKind::Intermediate)
        : data(std::move(d)), name(std::move(n)), requires_grad(rg), shape_prototype(std::move(proto)), kind(k) {}

    // In-place mode (JIT): the gradient keeps its allocation from one training step to the next and is only zero-filled.
    // In-place mode: completes the node gradient in its own buffer (adds the extra terms, clips to +-node_bound) and returns it.
    A& finish_grad(const Backend<A>& b, const std::vector<const A*>& terms, double node_bound) {
        if (!grad) grad = b.zeros_like(value_of_data());
        else ensure_zero_grad(b);
        for (const A* t : terms) b.add_(*grad, *t);
        if (!std::isinf(node_bound)) b.clip_(*grad, -node_bound, node_bound);
        return *grad;
    }
    const A& value_of_data() const {
        if (!data) throw std::runtime_error(std::format("Il tensore '{}' non contiene dati (forward non eseguito?)", name));
        return *data;
    }

    // Gradient reset. In in-place (JIT) mode the buffer is NOT cleared: it is only marked `grad_stale` (logically zero, old values in memory) and the
    // first contribution of the next backward pass OVERWRITES it (gemm with beta = 0, copy instead of add), which saves one full pass per tensor and
    // step. Whoever reads a gradient outside the accumulation paths calls ensure_zero_grad() first; GradientTape sweeps the tensors that received no
    // contribution at the end of backward (materialize_grads), so after a backward pass every gradient holds real values.
    void zero_grad(const Backend<A>& b) {
        cg.valid = false; cg.pattern.reset();
        // Inputs and frozen parameters never receive a gradient (accumulate_grad returns early for them): allocating and zero-filling a
        // buffer the size of the tensor every step was pure overhead (8 MB per step for a sparse [8,1024,128] input).
        if (kind != TensorKind::Intermediate && !requires_grad) { grad.reset(); grad_stale = false; return; }
        if (!data) {
            // scratch epilogue (FusedChainOp): the value lives in a shared scratch buffer, only its shape is known
            if (b.inplace() && grad && scratch_shape && b.shape(*grad) == *scratch_shape) {
                grad_stale = true;
                return;
            }
            grad.reset();
            grad_stale = false;
            return;
        }
        if (b.inplace() && grad && b.shape(*grad) == b.shape(*data)) {
            grad_stale = true;
        } else {
            grad = b.zeros_like(*data);
            grad_stale = false;
        }
    }
    void ensure_zero_grad(const Backend<A>& b) {
        if (grad && grad_stale) b.fill_zero_(*grad);
        grad_stale = false;
    }
    // Builds the dense gradient from the compact one (zero buffer + scatter) and drops the compact form; a no-op when there is none.
    void materialize_compact(const Backend<A>& b) {
        if (!cg.valid) return;
        cg.realign();
        if (!grad) { grad = b.zeros_like(value_of_data()); grad_stale = false; } else ensure_zero_grad(b);
        b.scatter_pattern_add_(*grad, *cg.pattern, cg.v);
        cg.valid = false; cg.pattern.reset();
    }
    bool grad_stale = false;
    std::optional<IntShape> scratch_shape;  // set when `data` is intentionally empty because the value was computed into a shared scratch
};

template <class A>
const A& value_of(const std::optional<A>& o, std::string_view what = "tensore") {
    if (!o) throw std::runtime_error(std::format("Il {} non contiene dati (forward non eseguito?)", what));
    return *o;
}

}  // namespace logds::AGREE
