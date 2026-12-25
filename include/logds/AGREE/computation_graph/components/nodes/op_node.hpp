// op_node.hpp - OpNode<A> (the Python OpNode), the CRTP plumbing, and the auto-registrar.
//
// Every concrete operator lives in its own header (ops/<Name>Op.hpp). Operators are templates on the
// tensor type A, hence header-only; the one-line `inline const AutoRegisterOp<...>` at the bottom of
// each header is what makes the class creatable by its string name (no central map, no macros).
#pragma once
#include <algorithm>
#include <array>
#include <format>
#include <functional>

#include "logds/AGREE/computation_graph/operands/backends.hpp"
#include "logds/AGREE/grad_engine/grad_clip.hpp"
#include "logds/AGREE/utilities/params.hpp"
#include "logds/AGREE/utilities/catalog.hpp"
#include "logds/AGREE/design_patterns/registry.hpp"
#include "logds/AGREE/computation_graph/operands/tensor.hpp"
#include "logds/AGREE/computation_graph/components/nodes/sparse_ew.hpp"

namespace logds::AGREE {

// kinds understood by Backend::unary_into / unary_grad_acc_ (must match simd::UnaryKind in backends/simd_kernels.hpp)
namespace unary_kind { inline constexpr int relu = 0, leaky = 1, square = 2, exp_clipped = 3, silu = 4, scale = 5; }


template <class A>
class OpNode {
public:
    using TensorT = Tensor<A>;
    using TensorPtr = std::shared_ptr<TensorT>;
    using BackendPtr = std::shared_ptr<const Backend<A>>;

    OpNode(std::string name, std::vector<TensorPtr> inputs, BackendPtr backend, Shape out_shape, OpParams params)
        : name_(std::move(name)), inputs_(std::move(inputs)), b_(std::move(backend)), output_shape_(std::move(out_shape)), params_(std::move(params)) {
        bool req_grad = false;
        for (auto& t : inputs_) req_grad = req_grad || t->requires_grad;
        output_ = std::make_shared<TensorT>(std::nullopt, name_ + "_out", req_grad, output_shape_);
    }
    virtual ~OpNode() = default;

    virtual std::string_view type_name() const = 0;
    // Python: static_shape_inference(input_shapes). Now an instance method because the output geometry
    // of many operators depends on their parameters (axes, permutation, equation, ...).
    virtual Shape infer_output_shape(const std::vector<Shape>& input_shapes) const = 0;
    virtual const TensorPtr& forward() = 0;
    // Epilogue fusion hook (JIT, FusedChainOp): the operator consumes the GEMM result `pre` of a preceding Linear WITHOUT its bias and computes
    // its own output from pre + bias in one sweep. Returns false (and touches nothing) when it cannot; the chain then adds the bias and calls forward().
    virtual bool forward_fused_bias([[maybe_unused]] A& pre, [[maybe_unused]] const A& bias) { return false; }
    virtual void backward(const A& upstream_grad) = 0;
    // Coo-valued upstream gradient (absent cells = 0): an operator with a kernel for it says so with backward_accepts_coo() and implements backward_coo; the tape otherwise densifies the gradient (counted)
    // and calls backward(). The operator delivers its input gradients through accumulate_grad / accumulate_grad_coo, so a confined gradient stays a Coo down to the next operator that cannot read it.
    // Zero-preserving element-wise maps get a Coo backward for free: map_grad(x, up) is the operator's dense backward formula for the INPUT gradient applied to 1-D arrays (x and the upstream at the
    // cells of the upstream's pattern); the result is the input gradient on that pattern. Exact when x is finite everywhere (0 * f'(x) = 0 at the cells where the upstream is absent); an operator whose
    // gradient does not read x says so with map_grad_reads_x() = false.
    virtual A map_grad([[maybe_unused]] const A& x, [[maybe_unused]] const A& up) const { throw std::logic_error("map_grad: not a zero-preserving map"); }
    virtual bool map_grad_reads_x() const { return true; }
    // Shared Coo backward of out = x0 * x1 (Hadamard, Product-AND):
    // Coo upstream gradient U of out = x0 * x1: the gradient of x_i is U * x_j, nonzero only on the cells of U (a cell where U is absent gives 0 * x_j = 0 provided x_j is finite there).
    // x_j dense: a value gather at the cells of U (dense_finite); x_j Coo: an intersection product (every stored value finite). Anything else: the dense backward.
    void product2_backward_coo([[maybe_unused]] const coo::Coo& up) {
        if constexpr (std::is_same_v<A, NdVec>) {
            std::shared_ptr<coo::Coo> g[2]; bool ok = true;
            for (std::size_t i = 0; i < 2 && ok; ++i) {   // check both gates (and build both gradients) BEFORE delivering anything: a failed gate must leave the dense backward a clean slate
                auto& Xi = *this->inputs_[i]; auto& Xj = *this->inputs_[1 - i];
                if (!Xi.requires_grad) continue;
                if (Xj.layout == Layout::Dense && !this->coo_bwd(1 - i)) { if (sparse_ew::dense_finite(Xj)) g[i] = sparse_ew::mul_dense_forward(up, Xj.data); }
                else if (const coo::Coo* cj = this->coo_bwd(1 - i)) { if (sparse_ew::finite_vals(*cj)) g[i] = sparse_ew::mul_coo_intersect(up, *cj); }
                ok = g[i] != nullptr;
            }
            if (ok) {
                for (std::size_t i = 0; i < 2; ++i) if (g[i]) this->accumulate_grad_coo(*this->inputs_[i], std::move(g[i]));
                layout_stats().sparse_bwd.fetch_add(1, std::memory_order_relaxed);
                return;
            }
            A d(IntShape(up.dims.begin(), up.dims.end()), 0.f); sparse_ew::scatter_add(d, up); backward(d);   // the dense backward
        }
    }
    // Coo backward of a two-input cell-wise operator whose input gradients are up * d_i(x0, x1) (Goedel, Product-OR, ...): map_grad2(i, x0, x1, up) is the dense formula for input i on 1-D arrays
    // (the operands and the upstream gathered at the cells of the upstream's pattern). Exact when both operands are finite everywhere (absent upstream -> 0 * finite = 0); otherwise the dense backward.
    virtual A map_grad2([[maybe_unused]] std::size_t i, [[maybe_unused]] const A& x0, [[maybe_unused]] const A& x1, [[maybe_unused]] const A& up) const { throw std::logic_error("map_grad2: not implemented"); }
    void binary_backward_coo(const coo::Coo& up) {
        if constexpr (std::is_same_v<A, NdVec>) {
            if (inputs_.size() == 2 && sparse_ew::x_finite(*inputs_[0]) && sparse_ew::x_finite(*inputs_[1])) {
                auto x0 = sparse_ew::gather_at(up, *inputs_[0]); auto x1 = sparse_ew::gather_at(up, *inputs_[1]);
                if (x0 && x1) {
                    A uv = A::uninitialised({static_cast<std::int64_t>(up.nnz())});
                    if (up.nnz()) std::memcpy(uv.values().data(), up.val.data(), up.nnz() * sizeof(float));
                    for (std::size_t i = 0; i < 2; ++i) if (inputs_[i]->requires_grad) accumulate_grad_coo(*inputs_[i], sparse_ew::with_values(up, map_grad2(i, *x0, *x1, uv)));
                    layout_stats().sparse_bwd.fetch_add(1, std::memory_order_relaxed);
                    return;
                }
            }
            A d(IntShape(up.dims.begin(), up.dims.end()), 0.f); sparse_ew::scatter_add(d, up); backward(d);
        }
    }
    // Shared Coo backward of out = sum of the inputs (cell-wise sum): every input receives the upstream pattern as it is (shapes must match; otherwise the dense backward).
    void sum_backward_coo(const coo::Coo& up) {
        if constexpr (LayoutOps<A>::kSparse) {
            bool ok = true;
            for (auto& t : inputs_) if (t->requires_grad && LayoutOps<A>::shape_of(*t) != IntShape(up.dims.begin(), up.dims.end())) ok = false;
            if (ok) {
                for (auto& t : inputs_) if (t->requires_grad) accumulate_grad_coo(*t, std::make_shared<coo::Coo>(up));
                layout_stats().sparse_bwd.fetch_add(1, std::memory_order_relaxed);
                return;
            }
            A d(IntShape(up.dims.begin(), up.dims.end()), 0.f); sparse_ew::scatter_add(d, up); backward(d);
        }
    }
    // PURE INDEX MAP (reshape, squeeze, permute, slice): output cell = input cell moved to another key (or dropped), exact for ANY stored values. map_coo is the forward on a Coo input
    // (nullptr: not applicable, the dense path runs), unmap_coo the backward: the upstream Coo moved back into the input's extents.
    virtual bool index_map() const { return false; }
    virtual std::shared_ptr<coo::Coo> map_coo([[maybe_unused]] const coo::Coo& c) const { return nullptr; }
    virtual std::shared_ptr<coo::Coo> unmap_coo([[maybe_unused]] const coo::Coo& up, [[maybe_unused]] const coo::Dims& in_dims) const { return nullptr; }
    virtual bool backward_accepts_coo() const { return zero_preserving() || index_map(); }
    virtual void backward_coo(const coo::Coo& upstream) {
        if constexpr (LayoutOps<A>::kSparse) {
            if (index_map()) {
                auto& X = *inputs_[0];
                if (!X.requires_grad) return;
                const IntShape xs = LayoutOps<A>::shape_of(X);
                if (auto g = unmap_coo(upstream, coo::Dims(xs.begin(), xs.end()))) { accumulate_grad_coo(X, std::move(g)); layout_stats().sparse_bwd.fetch_add(1, std::memory_order_relaxed); return; }
                A d(IntShape(upstream.dims.begin(), upstream.dims.end()), 0.f); sparse_ew::scatter_add(d, upstream); backward(d);
                return;
            }
            if (!zero_preserving()) throw std::logic_error("backward_coo: not implemented");
            auto& X = *inputs_[0];
            if (!X.requires_grad) return;
            if (!map_grad_reads_x() || sparse_ew::x_finite(X)) {
                std::shared_ptr<A> xv = map_grad_reads_x() ? sparse_ew::gather_at(upstream, X) : std::make_shared<A>(A::uninitialised({static_cast<std::int64_t>(upstream.nnz())}));
                if (xv) {
                    A uv = A::uninitialised({static_cast<std::int64_t>(upstream.nnz())});
                    if (upstream.nnz()) std::memcpy(uv.values().data(), upstream.val.data(), upstream.nnz() * sizeof(float));
                    const A r = map_grad(*xv, uv);
                    accumulate_grad_coo(X, sparse_ew::with_values(upstream, r));
                    layout_stats().sparse_bwd.fetch_add(1, std::memory_order_relaxed);
                    return;
                }
            }
            A d(IntShape(upstream.dims.begin(), upstream.dims.end()), 0.f); sparse_ew::scatter_add(d, upstream); backward(d);   // a gate failed: the dense backward
        }
    }

    // Layouts (structures/layout.hpp). An operator that can READ a Coo input says so with accepts_coo(); one that can also WRITE a Coo output (zero-preserving: absent stays 0) says
    // so with can_emit_coo(). The tape decides at run time, once per graph, which outputs are emitted as Coo (set_emit_coo): only when every consumer accepts a Coo (so nothing
    // is converted back) and the node is not a sink. An operator with no sparse kernel needs no code at all: its inputs are densified on demand by value_of() (counted).
    // An operator that is an element-wise ZERO-PRESERVING map (f(0) = 0, scalar parameters finite) says so with zero_preserving() and gives its dense formula in map_values(): the
    // sparse forward in every layout (Coo / Csf / RowSparse / Stream, sparse_ew::map_forward) then comes for free, the layout of the input is the layout of the output.
    virtual bool zero_preserving() const { return false; }
    virtual A map_values([[maybe_unused]] const A& v) const { throw std::logic_error("map_values: not a zero-preserving map"); }
    // An n-ary operator that combines same-shape operands cell by cell: merge_kind() 1 = INTERSECTION (product-like: absent in any operand -> 0, exact for finite values), 2 = UNION
    // (f(0, 0) = 0: sum, min, max, ...); combine(a, b) is its dense formula for two operands (n-ary operators are folded left to right). sparse_ew::merge_forward does the rest.
    virtual int merge_kind() const { return 0; }
    virtual A combine([[maybe_unused]] const A& a, [[maybe_unused]] const A& c) const { throw std::logic_error("combine: not a merge operator"); }
    virtual bool accepts_coo() const { return zero_preserving() || merge_kind() != 0 || index_map(); }
    virtual bool can_emit_coo() const { return zero_preserving() || merge_kind() != 0 || index_map(); }
    // Layout masks (layout_bit): the sparse layouts the operator READS without a conversion, and the ones it CAN DELIVER. The tape negotiates once per graph the layouts a node may emit:
    // deliver_mask() AND the accepts_mask() of every consumer (Stream only for a single consumer and when the tape allows it: a stream is re-run on each read). Dense is always accepted and
    // always possible. emit_coo() stays "some sparse layout is allowed".
    // Static layout inference (the tape, backwards from the sinks, like shape inference): the layouts the INPUTS should arrive in when this node's output must be in `out`. The operators of this library ADAPT (a zero-preserving map delivers a Coo when its consumers cannot read the input layout, an operator that cannot read a layout densifies it once, counted), and
    // working on the stored values then converting once at the end is never worse than converting first, so the default puts no requirement on the inputs (~0); an operator that cannot adapt overrides it. An operator that decides its own output layout at run time from the operands it receives (the Einsum) returns blocks_layout()
    // = true: nothing is propagated through it and nothing downstream of it is fixed a priori (the sink applies its format on arrival).
    virtual bool blocks_layout() const { return false; }
    virtual std::uint32_t input_mask_for(std::uint32_t out) const { (void)out; return ~0u; }
    virtual std::uint32_t accepts_mask() const { return index_map() ? layout_bit(Layout::Coo) : accepts_coo() ? kAnySparse : 0u; }
    virtual std::uint32_t deliver_mask() const { return index_map() ? layout_bit(Layout::Coo) : can_emit_coo() ? kAnySparse : 0u; }
    void set_emit_mask(std::uint32_t m) { emit_mask_ = m; emit_coo_ = (m & kAnySparse) != 0; }
    void set_emit_coo(bool on) { set_emit_mask(on ? deliver_mask() : 0u); }
    std::uint32_t emit_mask() const { return emit_mask_; }
    bool emit_allows(Layout l) const { return (emit_mask_ & layout_bit(l)) != 0; }
    bool emit_coo() const { return emit_coo_; }

    const OpParams& effective_params() const { return params_; }  // user values merged with defaults
    // properties the node has accumulated at run time (the einsum's cached routing decisions ...): (key, text) pairs added to the node of the .dot graph. Text is built here, on dump, never on the decision path.
    virtual void decision_notes([[maybe_unused]] std::vector<std::pair<std::string, std::string>>& out) const {}

    // JIT support. A fused operator stands for several original operators: expanded() returns them in execution order
    // (a plain operator returns itself) so that checkpoints / .dot can describe the un-fused architecture, and
    // internal_tensors() lists the intermediate tensors it owns (their gradients must be cleared with the others).
    virtual std::vector<const OpNode*> expanded() const { return {this}; }
    virtual std::vector<TensorPtr> internal_tensors() const { return {}; }
    const std::string& name() const { return name_; }
    const std::vector<TensorPtr>& inputs() const { return inputs_; }
    const TensorPtr& output() const { return output_; }
    // JIT rewrites: the replacement operator computes into the tensor its predecessor owned, so every consumer keeps reading the same tensor object (same shape; set before the first forward)
    void adopt_output(TensorPtr t) { output_ = std::move(t); }
    const Shape& output_shape() const { return output_shape_; }
    // gradient clipping policy (grad_clip.hpp); fused operators forward it to the operators they contain
    virtual void set_grad_clip(const GradClip& c) { clip_ = c; }
    const GradClip& grad_clip() const { return clip_; }

protected:
    const Backend<A>& b() const { return *b_; }
    // the Coo that represents input i (Coo-resident, bound sparse input), or nullptr; always nullptr for the dense-only tensor types and in the in-place (JIT) mode
    const coo::Coo* coo_in(std::size_t i) const {
        if constexpr (LayoutOps<A>::kSparse) { if (!b_->inplace()) return LayoutOps<A>::facet(*inputs_[i]); }
        return nullptr;
    }
    // the same for the BACKWARD kernels: an input held as RowSparse / Stream is read as a Coo (one counted conversion, cached as the Coo facet) so the confined gradient kernels apply to every sparse layout;
    // the forward kernels keep coo_in (they handle each layout natively and must not consume a stream)
    const coo::Coo* coo_bwd(std::size_t i) const {
        if constexpr (LayoutOps<A>::kSparse) {
            if (b_->inplace()) return nullptr;
            Tensor<A>& t = *inputs_[i];
            return t.is_sparse_layout() ? LayoutOps<A>::as_coo(t) : LayoutOps<A>::facet(t);
        }
        return nullptr;
    }
    bool emit_coo_ = false;
    std::uint32_t emit_mask_ = 0;
    // forward of a merge operator whose operands are ALL sparse (any layout): true when it delivered a Coo output
    bool sparse_merge_forward() {
        if constexpr (LayoutOps<A>::kSparse) {
            const int k = merge_kind();
            if (!k || !emit_coo_ || b_->inplace()) return false;
            std::vector<Tensor<A>*> ins; for (auto& t : inputs_) ins.push_back(t.get());
            if (!sparse_ew::merge_forward(ins, *output_, k == 1, [this](const A& a, const A& c) { return combine(a, c); })) return false;
            layout_stats().sparse_fwd.fetch_add(1, std::memory_order_relaxed);
            return true;
        }
        return false;
    }
    // forward of an index map on a sparse input: true when it delivered a Coo output (the input is read as a Coo: a counted conversion when it is in another layout)
    bool sparse_index_forward() {
        if constexpr (LayoutOps<A>::kSparse) {
            if (!emit_coo_ || b_->inplace() || !index_map() || !emit_allows(Layout::Coo)) return false;
            Tensor<A>& X = *inputs_[0];
            const coo::Coo* c = LayoutOps<A>::facet(X);   // only a tensor that IS sparse (Coo-resident, or a dense one with a sparse twin): a plain dense input is never converted
            if (!c) return false;
            auto y = map_coo(*c);
            if (!y) return false;
            LayoutOps<A>::set_coo(*output_, std::move(y), Layout::Coo);
            layout_stats().sparse_fwd.fetch_add(1, std::memory_order_relaxed);
            return true;
        }
        return false;
    }
    // forward of a zero-preserving map on a sparse input (any layout): true when it delivered the output (not in the JIT in-place mode, not when the output is not to be emitted sparse)
    bool sparse_map_forward() {
        if constexpr (LayoutOps<A>::kSparse) {
            if (!emit_coo_ || b_->inplace() || !zero_preserving()) return false;
            Tensor<A>& X = *inputs_[0];
            const Layout l = X.layout == Layout::Dense ? Layout::Coo : X.layout;   // a dense tensor with a sparse twin reads as its Coo
            bool as_coo = false;
            if (!emit_allows(l)) { if (!emit_allows(Layout::Coo)) return false; as_coo = true; }   // the consumers cannot read the input's layout: deliver a Coo (a counted conversion)
            if (!sparse_ew::map_forward(X, *output_, as_coo, [this](const A& v) { return map_values(v); })) return false;
            layout_stats().sparse_fwd.fetch_add(1, std::memory_order_relaxed);
            return true;
        }
        return false;
    }

    // KEPT (intentional stabiliser): every contribution is clipped to [-c, c] (c = 2 by default, GradClip) before accumulation.
    // DISCREPANCY[D22]: Python does `tensor.grad += ...` in place, which raises when the contribution is
    // not broadcastable onto the gradient buffer; with value semantics a mismatched shape would instead
    // silently *grow* the buffer, so the shape is checked explicitly and the same error is raised.
    // A Coo gradient contribution (a confined backward kernel): merged into the tensor's gradient without a dense buffer when the tensor is an intermediate and the run is not in-place;
    // parameters / inputs / in-place mode get it scattered into their dense gradient (what optimisers read). Same clip as accumulate_grad (the absent zeros clip to zero).
    void accumulate_grad_coo(TensorT& tensor, std::shared_ptr<coo::Coo> g) const {
        if constexpr (LayoutOps<A>::kSparse) {
            if (!tensor.requires_grad || !g) return;
            if (!std::isinf(clip_.contribution)) sparse_ew::clip_values(*g, clip_.contribution);
            if (b().inplace() || tensor.kind != TensorKind::Intermediate) {
                tensor.materialize_compact(b());
                if (tensor.has_grad_coo()) sparse_ew::densify_grad(tensor);
                if (!tensor.has_grad()) { tensor.set_grad(A(IntShape(g->dims.begin(), g->dims.end()), 0.f)); tensor.grad_stale = false; } else tensor.ensure_zero_grad(b());
                sparse_ew::scatter_add(tensor.grad, *g);
                return;
            }
            if (tensor.has_grad()) { tensor.ensure_zero_grad(b()); sparse_ew::scatter_add(tensor.grad, *g); return; }   // a dense contribution is already there: scatter into it
            if (tensor.has_grad_coo()) {
                if (auto sum = sparse_ew::coo_add(*tensor.cache->gcoo, *g)) { tensor.cache->gcoo = std::move(sum); return; }
                sparse_ew::densify_grad(tensor); sparse_ew::scatter_add(tensor.grad, *g); return;   // a non-identity order: the dense sum
            }
            tensor.cache->gcoo = std::move(g); tensor.grad_layout = Layout::Coo;
        }
    }
    void accumulate_grad(TensorT& tensor, const A& grad_value) const {
        if (!tensor.requires_grad) return;
        if constexpr (LayoutOps<A>::kSparse) { if (tensor.has_grad_coo()) sparse_ew::densify_grad(tensor); }   // a dense contribution joins a Coo gradient: make the dense gradient first
        tensor.materialize_compact(b());   // a dense contribution joins a compact one: make the dense gradient first
        if (!tensor.has_grad()) {
            tensor.set_grad(tensor.has_data() ? b().zeros_like(tensor.data) : tensor.stored_sparse() ? b().zeros(tensor.value_shape(b())) : b().zeros_like(grad_value));
            tensor.grad_stale = false;
        }
        if (b().inplace()) {  // JIT mode: grad += clip(contribution) in ONE pass, no temporaries (the D22 check is the broadcast test)
            if (!broadcasts_into(b().shape(grad_value), b().shape(tensor.grad)))
                throw ShapeValidationError(std::format("Gradiente di forma {} non accumulabile su '{}' di forma {}", repr(b().shape(grad_value)),
                                                       tensor.name, repr(b().shape(tensor.grad))));
            bool overwrite = tensor.grad_stale;  // first contribution of this backward pass: write, do not add to the old content
            if (overwrite && b().shape(grad_value) != b().shape(tensor.grad)) {  // broadcast contribution: needs a real zero to add to
                b().fill_zero_(tensor.grad);
                overwrite = false;
            }
            tensor.grad_stale = false;
            b().add_clipped_(tensor.grad, grad_value, clip_.contribution, overwrite);
            return;
        }
        A sum = b().add(tensor.grad, b().clip(grad_value, -clip_.contribution, clip_.contribution));
        if (b().shape(sum) != b().shape(tensor.grad))
            throw ShapeValidationError(std::format("Gradiente di forma {} non accumulabile su '{}' di forma {}", repr(b().shape(grad_value)),
                                                   tensor.name, repr(b().shape(tensor.grad))));
        tensor.set_grad(std::move(sum));
    }
    // COMPACT gradient contribution of a sparse parameter: `v` are the values at the stored cells of `pat` (storage order). Every contribution is clipped to [-c, c] like accumulate_grad.
    // In JIT mode with a logically zero buffer (stale, or none) the values are kept as nnz floats (Tensor::cg) and further contributions add nnz vectors; anything else (another pattern, a
    // dense contribution already there, a non-JIT backend) is added into the dense gradient by a scatter, so the result is always the dense gradient times nothing else: same values.
    void accumulate_grad_compact(TensorT& tensor, const std::shared_ptr<const coo::Coo>& pat, std::vector<float>&& v) const {
        if (!tensor.requires_grad) return;
        const double c = clip_.contribution; const bool clipping = !std::isinf(c); const float lo = static_cast<float>(-c), hi = static_cast<float>(c);
        auto clip_all = [&]() { if (clipping) for (float& x : v) x = std::min(std::max(x, lo), hi); };
        auto dense_add = [&]() {   // fallback: scatter into the dense gradient
            clip_all();
            if (!tensor.has_grad()) { tensor.set_grad(tensor.has_data() ? b().zeros_like(tensor.data) : b().zeros(tensor.value_shape(b()))); tensor.grad_stale = false; }
            else tensor.ensure_zero_grad(b());
            b().scatter_pattern_add_(tensor.grad, *pat, v);
        };
        if (!b().inplace()) { tensor.materialize_compact(b()); dense_add(); return; }
        if (tensor.cg.valid) {
            tensor.cg.realign();   // the shared pattern may have been re-stored by another einsum since the first contribution
            if (tensor.cg.pattern.get() == pat.get() && tensor.cg.v.size() == v.size()) {   // epilogue fused into the accumulation: one pass, clip + add (no separate clip pass, no temporary)
                float* d = tensor.cg.v.data(); for (std::size_t i = 0; i < v.size(); ++i) d[i] += clipping ? std::min(std::max(v[i], lo), hi) : v[i];
                return;
            }
            tensor.materialize_compact(b()); dense_add(); return;
        }
        if (tensor.has_grad() && !tensor.grad_stale) { dense_add(); return; }   // a dense contribution may already be there (or the buffer holds zeros of a fresh step: correct either way)
        clip_all(); tensor.cg.pattern = pat; tensor.cg.v = std::move(v); tensor.cg.valid = true; tensor.cg.stamp();
    }
    // JIT in-place mode: the gradient buffer of `t` for a one-pass accumulation, or nullptr when its shape differs from `like` (the generic
    // accumulate_grad then raises / handles the mismatch exactly as before). Allocates the zeroed buffer on first use.
    // `overwrite` is set when the buffer was stale (logically zero): the caller must then WRITE its contribution instead of adding to the old
    // content. The stale mark is cleared only when a pointer is returned, so on nullptr nothing has changed.
    A* grad_buffer_like(TensorT& t, const A& like, bool& overwrite) const {
        t.materialize_compact(b());
        if (!t.has_grad()) {
            t.set_grad(b().zeros_like(t.has_data() ? t.data : like));
            t.grad_stale = false;
        }
        if (b().shape(t.grad) != b().shape(like)) return nullptr;
        overwrite = t.grad_stale;
        t.grad_stale = false;
        return &t.grad;
    }
    // JIT fast path of the simple unary operators (ReLU, LeakyReLU, Square, Exp, SiLU): X.grad (+)= clip(up * f'(...)) in one pass. Returns false when the
    // backend has no such kernel / not in in-place mode; nothing has been touched then (the caller runs its composite formula). kind = unary_kind::*.
    bool unary_backward_fast(int kind, Tensor<A>& X, const A& up, const A* y, const A* aux, double alpha) {
        auto& bk = b();
        if (!bk.inplace() || !bk.supports_unary()) return false;
        const A& x = value_of(X, "input");
        if (!(bk.shape(up) == bk.shape(x))) return false;
        bool ow = false;
        A* g = grad_buffer_like(X, x, ow);
        if (!g) return false;
        bk.unary_grad_acc_(kind, *g, x, y, aux, up, alpha, clip_.contribution, ow);
        return true;
    }
    // KEPT (anti-NaN): inputs of exp are clipped to [-15, 15].
    A safe_sigmoid(const A& x) const {
        return b().act_sigmoid(x);
    }
    A safe_softplus(const A& x) const {
        return b().where(b().gts(x, 15.0), x, b().log1p(b().exp(b().clip(x, -15.0, 15.0))));
    }
    A safe_softplus_derivative(const A& x) const {
        return b().rdivs(1.0, b().adds(b().exp(b().neg(b().clip(x, -15.0, 15.0))), 1.0));
    }
    const A& data_of(std::size_t i) const { return value_of(*inputs_.at(i), "tensore di input"); }

    std::string name_;
    std::vector<TensorPtr> inputs_;
    BackendPtr b_;
    Shape output_shape_;
    OpParams params_;
    TensorPtr output_;
    GradClip clip_;
};

// CRTP base. The Derived class supplies
//     static constexpr std::string_view kName;
//     static inline const OpParams kDefaults{...};      // accepted parameter names and their defaults
//     static Shape static_shape_inference(const std::vector<Shape>&, const OpParams& resolved);
// and this base wires them into the virtual interface, validates the parameter names (unknown names
// raise like Python's TypeError) and runs the shape inference at construction (topology build time).
template <class Derived, class A>
class OpCRTP : public OpNode<A> {
public:
    using Base = OpNode<A>;
    using typename Base::BackendPtr;
    using typename Base::TensorPtr;

    OpCRTP(std::string name, std::vector<TensorPtr> inputs, BackendPtr backend, const OpParams& user = {})
        : OpCRTP(std::move(name), std::move(inputs), std::move(backend), Resolved{resolve(user)}) {}

    std::string_view type_name() const final { return Derived::kName; }
    Shape infer_output_shape(const std::vector<Shape>& s) const final { return Derived::static_shape_inference(s, this->params_); }

private:
    struct Resolved {
        OpParams params;
    };
    OpCRTP(std::string name, std::vector<TensorPtr> inputs, BackendPtr backend, Resolved r)
        : Base(std::move(name), inputs, std::move(backend), Derived::static_shape_inference(shapes_of(inputs), r.params), r.params) {}

    static OpParams resolve(const OpParams& user) {
        std::vector<std::string_view> accepted;
        for (auto& [k, _] : Derived::kDefaults.items()) accepted.push_back(k);
        user.require_only(accepted, Derived::kName);
        if constexpr (requires { Derived::kRequired; })  // parameters without a sensible default (Python: positional args)
            for (auto key : Derived::kRequired)
                if (!user.has(key)) throw std::invalid_argument(std::format("{}: parametro obbligatorio '{}' mancante", Derived::kName, key));
        OpParams merged = Derived::kDefaults;
        for (auto& [k, v] : user.items()) merged.set(k, v);
        return merged;
    }
    static std::vector<Shape> shapes_of(const std::vector<TensorPtr>& in) {
        std::vector<Shape> r;
        for (auto& t : in) r.push_back(t->shape_prototype);
        return r;
    }
};

namespace detail {
inline const Dim& dim(const Shape& s, std::size_t i) {
    if (i >= s.size()) throw ShapeValidationError("Rango insufficiente per l'operazione richiesta.");
    return s[i];
}
inline Shape unary_shape(const std::vector<Shape>& s, std::string_view who) {
    if (s.size() != 1) throw ShapeValidationError(std::format("{} richiede esattamente 1 input.", who));
    return s[0];
}
inline void require_arity(const std::vector<Shape>& s, std::size_t n, std::string_view who) {
    if (s.size() != n) throw ShapeValidationError(std::format("{} richiede esattamente {} input.", who, n));
}
inline void require_same_shape(const std::vector<Shape>& s, std::string_view msg) {
    for (std::size_t i = 1; i < s.size(); ++i)
        if (s[i] != s[0]) throw ShapeValidationError(std::format("{} Ricevuto: {} e {}", msg, repr(s[0]), repr(s[i])));
}
// Normalises a possibly negative axis against a rank (shape-inference flavour: throws ShapeValidationError).
inline int axis_of(std::int64_t axis, std::size_t rank, std::string_view who) {
    const auto r = static_cast<std::int64_t>(rank);
    const auto a = axis < 0 ? axis + r : axis;
    if (a < 0 || a >= r) throw ShapeValidationError(std::format("{}: asse {} fuori range per rango {}", who, axis, rank));
    return static_cast<int>(a);
}
}  // namespace detail

// ---------------------------------------------------------------------------------------------
// Registry (one Factory singleton per tensor type A) and the auto-registrar.
// ---------------------------------------------------------------------------------------------
template <class A>
using OpRegistry = Factory<OpNode<A>, std::string, std::string, std::vector<std::shared_ptr<Tensor<A>>>,
                           std::shared_ptr<const Backend<A>>, const OpParams&>;

// Registers an extra string name for an operator that is already self-registered under Op::kName.
template <template <class> class Op>
struct AutoRegisterOpAlias {
    explicit AutoRegisterOpAlias(const std::string& alias) {
        for_each_tensor_type([&]<class A>() { Catalog::instance().alias(CatalogKind::Operator, Op<A>::kName, alias); });
        for_each_tensor_type([&]<class A>() {
            OpRegistry<A>::instance().add(
                alias, [](std::string name, std::vector<std::shared_ptr<Tensor<A>>> in, std::shared_ptr<const Backend<A>> b,
                          const OpParams& p) -> std::unique_ptr<OpNode<A>> { return std::make_unique<Op<A>>(std::move(name), std::move(in), std::move(b), p); });
        });
    }
};

template <template <class> class Op>
struct AutoRegisterOp {
    AutoRegisterOp() {
        for_each_tensor_type([]<class A>() { Catalog::instance().add_operator<Op<A>>(); });
        for_each_tensor_type([]<class A>() {
            OpRegistry<A>::instance().add(
                std::string(Op<A>::kName),
                [](std::string name, std::vector<std::shared_ptr<Tensor<A>>> in, std::shared_ptr<const Backend<A>> b,
                   const OpParams& p) -> std::unique_ptr<OpNode<A>> {
                    return std::make_unique<Op<A>>(std::move(name), std::move(in), std::move(b), p);
                });
        });
    }
};

}  // namespace logds::AGREE
