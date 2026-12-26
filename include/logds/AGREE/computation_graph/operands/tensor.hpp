// tensor.hpp - Tensor<A>: Python "Tensor" equivalent (data, grad, name, requires_grad, shape prototype).
#pragma once
#include <algorithm>
#include <utility>
#include "logds/AGREE/computation_graph/operands/backends/backend.hpp"
#include "logds/AGREE/computation_graph/operands/structures/layout.hpp"
#include "logds/AGREE/computation_graph/operands/operand_cache.hpp"
#include "logds/AGREE/computation_graph/operands/intermediate/sparse_coo.hpp"   // complete coo::Coo: CompactGrad::stamp/realign use its members (operand_cache.hpp only forward-declares it)

namespace logds::AGREE {

enum class TensorKind { Input, Parameter, Intermediate };

template <class A>
struct Tensor {
    // The value is a plain A; whether it is there, and how it is to be read, is the one byte `layout` (Absent = no value). Dense-only backends only ever see Absent / Dense.
    // The gradient is a plain A with the presence byte `grad_present`; a released-but-allocated value keeps its memory (drop_*), release_*() frees it.
    A data{};
    A grad{};
    Layout layout = Layout::Absent;
    bool grad_present = false;
    // The gradient of an INTERMEDIATE tensor can be held as a Coo (cache->gcoo, absent cells = 0) while grad_layout == Coo: the confined backward kernels deliver it, the accumulation merges it, the producer of the
    // tensor reads it through backward_coo. grad_present stays false then (the dense buffer is not valid). Parameters and inputs always get dense gradients (what optimisers and users read).
    Layout grad_layout = Layout::Dense;
    bool has_grad_coo() const { return grad_layout == Layout::Coo && cache->gcoo != nullptr; }
    void drop_grad_coo() { grad_layout = Layout::Dense; if (cache->gcoo) cache->gcoo.reset(); }
    bool has_data() const { return layout == Layout::Dense; }          // the dense value is there
    bool has_value() const { return layout != Layout::Absent; }        // a value in ANY layout (a Coo-resident one keeps its Coo in cache->pinned)
    bool is_sparse_layout() const { return layout != Layout::Absent && layout != Layout::Dense; }   // Coo / Csf / RowSparse / Stream: no dense buffer
    bool has_grad() const { return grad_present; }
    // A parameter registered FROM a sparse tensor: its stored cells are the value and the mask (the optimisers update those cells only, operators that can restrict its gradient to them do).
    bool fixed_mask = false;
    // held as a sparse tensor by the caller or the loader, also while an operator has a dense copy of it around
    bool stored_sparse() const { return kind != TensorKind::Intermediate && cache->pinned != nullptr; }
    IntShape value_shape(const Backend<A>& b) const;   // the shape of the value in any layout, without converting it
    void set_data(A d) { data = std::move(d); layout = Layout::Dense; drop_facets(); }
    void drop_facets() { cache->resident = false; if (cache->pinned) cache->pinned.reset(); if (cache->rows) cache->rows.reset(); if (cache->stream) cache->stream.reset(); }
    void set_grad(A g) { grad = std::move(g); grad_present = true; }
    A& emit() { layout = Layout::Dense; drop_facets(); return data; }   // the buffer a kernel writes the value into (allocation is kept from step to step); marks it present
    void drop_data() { layout = Layout::Absent; }
    void drop_grad() { grad_present = false; drop_grad_coo(); }
    void release_data() { data = A{}; layout = Layout::Absent; }
    void release_grad() { grad = A{}; grad_present = false; drop_grad_coo(); }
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

    Tensor(A d, std::string n, bool rg, Shape proto, TensorKind k = TensorKind::Intermediate)
        : data(std::move(d)), layout(Layout::Dense), name(std::move(n)), requires_grad(rg), shape_prototype(std::move(proto)), kind(k) {}
    Tensor(std::nullopt_t, std::string n, bool rg, Shape proto, TensorKind k = TensorKind::Intermediate)
        : name(std::move(n)), requires_grad(rg), shape_prototype(std::move(proto)), kind(k) {}

    // In-place mode (JIT): the gradient keeps its allocation from one training step to the next and is only zero-filled.
    // In-place mode: completes the node gradient in its own buffer (adds the extra terms, clips to +-node_bound) and returns it.
    A& finish_grad(const Backend<A>& b, const std::vector<const A*>& terms, double node_bound) {
        if (!grad_present) set_grad(b.zeros_like(value_of_data()));
        else ensure_zero_grad(b);
        for (const A* t : terms) b.add_(grad, *t);
        if (!std::isinf(node_bound)) b.clip_(grad, -node_bound, node_bound);
        return grad;
    }
    // The dense value. A Coo-resident tensor is converted on demand (counted in layout_stats().densified); the const overload never converts (a Coo-resident value has no dense buffer).
    A& value_of_data() {
        if (is_sparse_layout()) densify();
        if (!has_data()) throw std::runtime_error(std::format("Il tensore '{}' non contiene dati (forward non eseguito?)", name));
        return data;
    }
    void densify();   // Coo -> Dense (LayoutOps<A>); keeps the Coo as the sparse facet (cache->pinned)
    const A& value_of_data() const {
        if (!has_data()) throw std::runtime_error(std::format("Il tensore '{}' non contiene dati (forward non eseguito?)", name));
        return data;
    }

    // Gradient reset. In in-place (JIT) mode the buffer is NOT cleared: it is only marked `grad_stale` (logically zero, old values in memory) and the
    // first contribution of the next backward pass OVERWRITES it (gemm with beta = 0, copy instead of add), which saves one full pass per tensor and
    // step. Whoever reads a gradient outside the accumulation paths calls ensure_zero_grad() first; GradientTape sweeps the tensors that received no
    // contribution at the end of backward (materialize_grads), so after a backward pass every gradient holds real values.
    void zero_grad(const Backend<A>& b) {
        cg.valid = false; cg.pattern.reset(); drop_grad_coo();
        // Inputs and frozen parameters never receive a gradient (accumulate_grad returns early for them): allocating and zero-filling a
        // buffer the size of the tensor every step was pure overhead (8 MB per step for a sparse [8,1024,128] input).
        if (kind != TensorKind::Intermediate && !requires_grad) { drop_grad(); grad_stale = false; return; }
        if (!has_data()) {
            // scratch epilogue (FusedChainOp): the value lives in a shared scratch buffer, only its shape is known
            if (b.inplace() && grad_present && scratch_shape && b.shape(grad) == *scratch_shape) {
                grad_stale = true;
                return;
            }
            drop_grad();
            grad_stale = false;
            return;
        }
        if (b.inplace() && grad_present && b.shape(grad) == b.shape(data)) {
            grad_stale = true;
        } else if (!b.inplace() && kind == TensorKind::Intermediate && LayoutOps<A>::kSparse) {
            // no dense zero buffer up front: a confined backward kernel may deliver a Coo gradient (cache->gcoo); materialize_grads() writes the zeros for tensors that got nothing
            drop_grad(); grad_stale = false;
        } else {
            set_grad(b.zeros_like(data));
            grad_stale = false;
        }
    }
    void ensure_zero_grad(const Backend<A>& b) {
        if (grad_present && grad_stale) b.fill_zero_(grad);
        grad_stale = false;
    }
    // Builds the dense gradient from the compact one (zero buffer + scatter) and drops the compact form; a no-op when there is none.
    void materialize_compact(const Backend<A>& b) {
        if (!cg.valid) return;
        cg.realign();
        if (!grad_present) { set_grad(b.zeros(value_shape(b))); grad_stale = false; } else ensure_zero_grad(b);
        b.scatter_pattern_add_(grad, *cg.pattern, cg.v);
        cg.valid = false; cg.pattern.reset();
    }
    bool grad_stale = false;
    std::optional<IntShape> scratch_shape;  // set when `data` is intentionally empty because the value was computed into a shared scratch
};

template <class A>
const A& value_of(Tensor<A>& t, std::string_view what = "tensore") {
    if (t.is_sparse_layout()) t.densify();
    if (!t.has_data()) throw std::runtime_error(std::format("Il {} non contiene dati (forward non eseguito?)", what));
    return t.data;
}
template <class A>
const A& value_of(const Tensor<A>& t, std::string_view what = "tensore") {
    if (!t.has_data()) throw std::runtime_error(std::format("Il {} non contiene dati (forward non eseguito?)", what));
    return t.data;
}

template <class A>
void Tensor<A>::densify() { LayoutOps<A>::densify(*this); }

template <class A>
IntShape Tensor<A>::value_shape(const Backend<A>& b) const {
    if constexpr (LayoutOps<A>::kSparse) { if (is_sparse_layout()) return LayoutOps<A>::shape_of(*this); }
    return b.shape(data);
}

}  // namespace logds::AGREE
#include "logds/AGREE/computation_graph/operands/backends/std/layout_std.hpp"   // LayoutOps<NdVec> (the only tensor type with non-dense layouts); the generic one is below it

