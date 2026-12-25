// EinsteinSumOp.hpp - EinsteinSum: N-ary tensor contraction (einsum) on an arbitrary equation such as "ij,jk->ik".
#pragma once
#include "logds/AGREE/computation_graph/components/nodes/op_node.hpp"
#include "logds/AGREE/computation_graph/components/nodes/ForeSum/equation/einsum_equation.hpp"
#include "logds/AGREE/computation_graph/components/nodes/ForeSum/equation/einsum_path.hpp"
#include "logds/AGREE/computation_graph/components/nodes/ForeSum/einsum_engine.hpp"
#include "logds/AGREE/computation_graph/operands/intermediate/sparse_coo.hpp"
#include "logds/AGREE/computation_graph/components/nodes/ForeSum/routes/routes.hpp"
#include "logds/AGREE/computation_graph/components/nodes/grad_pattern.hpp"

namespace logds::AGREE {

/**
 * N-ary tensor contraction (einsum) on an arbitrary equation such as "ij,jk->ik".
 * DISCREPANCY[D3] (three independent problems in the Python version):
 * 1. Backend/NumPyBackend define no `einsum`, so forward() raised AttributeError. Every backend now has one.
 * 2. static_shape_inference returned (shapes[0][0], shapes[-1][-1]) whatever the equation said; the output
 * shape is now derived from the equation (symbolic dims such as "B" are propagated).
 * 3. backward() was wrong for everything but one case: a unary op passed the upstream gradient through
 * unchanged, and for n >= 2 it computed dot(up, other.T) for EVERY operand (correct only for operand 0 of a
 * matmul). The gradient of operand i is now the einsum of the upstream gradient with the other operands,
 * built by rewriting the equation: d/dX_i einsum(S_1,..,S_n->O) = einsum(O,S_j(j!=i)->S_i).
 */
template <class A>
class EinsteinSumOp final : public OpCRTP<EinsteinSumOp<A>, A> {
public:
    static constexpr std::string_view kName = "EinsteinSum";
    static constexpr std::array<std::pair<std::string_view, std::string_view>, 2> kChoices{std::pair<std::string_view, std::string_view>{"engine", "default|auto|legacy"}, std::pair<std::string_view, std::string_view>{"grad_pattern", "off|on"}};   // accepted spellings (catalog.hpp: the GUI's suggestions)
    static inline const OpParams kDefaults{
        {"equation", ""},
        {"engine", "default"},   // auto | legacy | default (the process-wide setting, einsum_engine.hpp)
        {"grad_pattern", "off"}, // on: the gradient of an operand whose sparse pattern is known (bound sparse input, or the non-zeros of the step's COO view) is computed ONLY at the stored cells
                                 // (SDDMM, cost nnz*N instead of rows*cols*N); the other cells get gradient 0 = training with a fixed mask. Only PARAMETERS are restricted (an activation's gradient must stay
                                 // complete or everything upstream is wrong). off (default): the full dense gradient.
    };
    static constexpr std::array<std::string_view, 1> kRequired{"equation"};
    using Base = OpCRTP<EinsteinSumOp<A>, A>;
    using typename Base::BackendPtr;
    using typename Base::TensorPtr;

    EinsteinSumOp(std::string name, std::vector<TensorPtr> inputs, BackendPtr backend, const OpParams& p = {})
        : Base(std::move(name), std::move(inputs), std::move(backend), p),
          equation_(this->params_.get_string("equation", "")),
          spec_(EinsumSpec::parse(this->params_.get_string("equation", ""), this->inputs_.size())) {
        EinsumEngine e;
        if (parse_einsum_engine(this->params_.get_string("engine", "default"), e)) engine_ = static_cast<int>(e);
        grad_pattern_ = this->params_.get_string("grad_pattern", "off") == "on";
    }

    static Shape static_shape_inference([[maybe_unused]] const std::vector<Shape>& s, [[maybe_unused]] const OpParams& P) {
        const auto spec = EinsumSpec::parse(P.get_string("equation", ""), s.size());
        return spec.infer_shape(s);
    }

    bool blocks_layout() const override { return true; }
    // reads a sparse operand without densifying it: the engine gets the Coo view and its cost model decides (it densifies, counted, only when a dense route is cheaper)
    bool accepts_coo() const override { return true; }
    bool can_emit_coo() const override { return true; }   // delivers whichever native format the registry finds cheapest among the allowed ones (Coo / RowSparse / Dense)
    std::uint32_t deliver_mask() const override { return layout_bit(Layout::Coo) | layout_bit(Layout::RowSparse) | layout_bit(Layout::Stream); }   // Stream only when the tape allows it (a single consumer, forward / inference)
   // decides its operand routes and its output layout at run time (the auto dispatcher), never a priori

    const TensorPtr& forward() override {
        [[maybe_unused]] auto& b = this->b();
        [[maybe_unused]] auto x = [this](std::size_t i) -> const A& { return this->data_of(i); };
        [[maybe_unused]] auto sig = [this](const A& v) { return this->safe_sigmoid(v); };
        [[maybe_unused]] auto sp = [this](const A& v) { return this->safe_softplus(v); };
        [[maybe_unused]] auto& out_t = *this->output_;
        if (this->inputs_.empty()) { out_t.set_data(b.adds(b.zeros(IntShape{}), 1.0)); return this->output_; }   // "->": no operand, the empty product: a scalar 1 (the JIT normally replaces the node by a constant)
        std::vector<A> operands;
        for (std::size_t i = 0; i < this->inputs_.size(); ++i) {
            if constexpr (std::is_same_v<A, NdVec>) {   // a sparse-resident operand (Coo / Csf / RowSparse / Stream): shape only, the engine reads it through its pinned Coo (OperandCache::resident)
                Tensor<A>& t = *this->inputs_[i];
                if (t.is_sparse_layout() && LayoutOps<A>::as_coo(t)) { operands.push_back(A(LayoutOps<A>::shape_of(t), FloatBuf{})); layout_stats().sparse_fwd.fetch_add(1, std::memory_order_relaxed); continue; }
            }
            operands.push_back(x(i));
        }
        std::vector<OperandCache*> caches;
        for (std::size_t i = 0; i < this->inputs_.size(); ++i) caches.push_back(this->inputs_[i]->cache.get());
        if constexpr (std::is_same_v<A, NdVec>) {
            // the result in the layout the registry finds cheapest among those the consumers read (negotiated emit mask); dense unless a sparse delivery is allowed and wins
            // Stream: the single consumer pulls the result in batches (nothing is materialised here); only when some operand is sparse, otherwise a dense route is the right one
            if (!b.inplace() && this->emit_allows(Layout::Stream) && engine_ != static_cast<int>(EinsumEngine::Legacy) && (engine_ >= 0 || einsum_engine() == EinsumEngine::Auto)) {
                auto as_shape = [](const auto& d) { Shape sh; for (auto v : d) sh.push_back(Dim(static_cast<std::int64_t>(v))); return sh; };
                std::vector<Shape> shapes; for (std::size_t i = 0; i < operands.size(); ++i) shapes.push_back(as_shape(caches[i]->resident && caches[i]->pinned ? caches[i]->pinned->dims : operands[i].shape()));
                const Shape os = spec_.infer_shape(shapes);
                coo::Dims od; for (const auto& d : os) od.push_back(std::get<std::int64_t>(d));
                if (auto src = einsum_engine_stream(equation_, operands, &caches, od)) {
                    LayoutOps<A>::set_stream(out_t, std::move(src)); layout_stats().sparse_fwd.fetch_add(1, std::memory_order_relaxed); return this->output_;
                }
            }
            if (!b.inplace() && (this->emit_mask() & kAnySparse) && engine_ != static_cast<int>(EinsumEngine::Legacy) && (engine_ >= 0 || einsum_engine() == EinsumEngine::Auto)) {
                EinsumDelivery dv; dv.allowed = this->emit_mask();
                const coo::routes::DecisionScope ds(&slot(0));
                std::optional<EinsumEngineScope> sc; if (engine_ >= 0) sc.emplace(static_cast<EinsumEngine>(engine_));
                NdVec r = einsum_engine_run(equation_, operands, sparse_mask_, &caches, &dv);
                using F = coo::routes::Format;
                if (dv.format == F::Dense) out_t.set_data(std::move(r));
                else if (dv.format == F::Coo) { LayoutOps<A>::set_coo(out_t, std::make_shared<coo::Coo>(std::move(dv.coo))); layout_stats().sparse_fwd.fetch_add(1, std::memory_order_relaxed); }
                else { LayoutOps<A>::set_rows(out_t, std::make_shared<coo::RowSparse>(std::move(dv.rows))); layout_stats().sparse_fwd.fetch_add(1, std::memory_order_relaxed); }
                return this->output_;
            }
        }
        { const coo::routes::DecisionScope ds(&slot(0)); out_t.set_data(scoped_einsum(equation_, operands, sparse_mask_, &caches)); }   // the node remembers how its forward einsum was decided
        return this->output_;
    }

    void backward([[maybe_unused]] const A& up) override { backward_core(up, nullptr); }

    // A Coo upstream gradient is read by the gradient einsums as a resident operand (pinned Coo in a step-local cache, no dense copy); the engine's cost model decides the routes as always.
    // Not with the legacy engine (it needs dense operands) nor with grad_pattern (it needs the values): the upstream is densified (counted) and the usual backward runs.
    bool backward_accepts_coo() const override { return std::is_same_v<A, NdVec>; }
    void backward_coo([[maybe_unused]] const coo::Coo& up) override {
        if constexpr (std::is_same_v<A, NdVec>) {
            const bool engine_ok = engine_ != static_cast<int>(EinsumEngine::Legacy) && (engine_ >= 0 || einsum_engine() == EinsumEngine::Auto);
            const bool restricted = grad_pattern_ || std::any_of(this->inputs_.begin(), this->inputs_.end(), [](const auto& t) { return t->fixed_mask; });
            if (this->b().inplace() || restricted || !engine_ok) { A d(IntShape(up.dims.begin(), up.dims.end()), 0.f); sparse_ew::scatter_add(d, up); backward(d); return; }
            OperandCache uc; uc.pinned = std::make_shared<coo::Coo>(up); uc.resident = true;
            backward_core(A(IntShape(up.dims.begin(), up.dims.end()), FloatBuf{}), &uc);
            layout_stats().sparse_bwd.fetch_add(1, std::memory_order_relaxed);
        }
    }

    void backward_core([[maybe_unused]] const A& up, [[maybe_unused]] OperandCache* up_cache) {
        [[maybe_unused]] auto& b = this->b();
        [[maybe_unused]] auto& in = this->inputs_;
        [[maybe_unused]] auto val = [&](std::size_t i) -> const A& { return value_of(*in[i], "input"); };
        [[maybe_unused]] auto yv = [this]() -> const A& { return value_of(*this->output_, "output"); };
        [[maybe_unused]] auto acc = [this](Tensor<A>& t, const A& g) { this->accumulate_grad(t, g); };
        [[maybe_unused]] auto sig = [this](const A& v) { return this->safe_sigmoid(v); };
        [[maybe_unused]] auto spd = [this](const A& v) { return this->safe_softplus_derivative(v); };
        const coo::routes::PhaseScope bwd_phase(1);   // every einsum below is a gradient einsum: the registry sees it as a backward case
        for (std::size_t i = 0; i < in.size(); ++i) {
            if (!in[i]->requires_grad) continue;
            const auto plan = spec_.grad_plan(i);
            std::vector<A> operands{up};
            std::vector<std::pair<std::size_t, std::size_t>> shape_only;   // (operand slot, input): sparse operands given to the engine by shape and view
            std::vector<OperandCache*> caches{up_cache};   // the upstream gradient is never cached (a Coo upstream travels in a step-local resident cache)
            for (std::size_t j = 0; j < in.size(); ++j) {
                if (j == i) continue;
                if constexpr (std::is_same_v<A, NdVec>) {   // a sparse-resident operand: shape only, the engine reads its pinned Coo (as in the forward)
                    Tensor<A>& t = *in[j];
                    if (t.is_sparse_layout() && LayoutOps<A>::as_coo(t)) { shape_only.emplace_back(operands.size(), j); operands.push_back(A(LayoutOps<A>::shape_of(t), FloatBuf{})); caches.push_back(t.cache.get()); continue; }
                }
                operands.push_back(val(j)); caches.push_back(in[j]->cache.get());
            }
            IntShape target_shape;
            target_shape = in[i]->is_sparse_layout() ? in[i]->value_shape(b) : b.shape(val(i));
            for (char label : plan.ones_labels) {  // summed-out index: gradient is the upstream value broadcast along it
                operands.push_back(b.adds(b.zeros({target_shape[spec_.inputs[i].find(label)]}), 1.0));
                caches.push_back(nullptr);
            }
            if ((grad_pattern_ || in[i]->fixed_mask) && this->b().has_einsum_pattern()) {
                for (const auto& [at, j] : shape_only) operands[at] = val(j);   // the restricted-gradient kernels read dense operands: this operator densifies them
                if (this->b().inplace() && this->b().has_einsum_pattern_values()) {   // compact: nnz floats, no dense buffer (see Tensor::cg)
                    if (auto sp = grad_pattern_sp(*in[i], target_shape)) { this->accumulate_grad_compact(*in[i], sp, this->b().einsum_pattern_values(plan.equation, operands, *sp)); continue; }
                }
                if (const coo::Coo* pat = grad_pattern_of(*in[i], target_shape)) { acc(*in[i], this->b().einsum_pattern(plan.equation, operands, *pat)); continue; }
            }
            { const coo::routes::DecisionScope ds(&slot(1 + i)); acc(*in[i], scoped_einsum(plan.equation, operands, einsum_grad_mask(sparse_mask_, i, in.size()), &caches)); }   // ... and each gradient einsum (one slot per input)
        }
    }

    // bit k = operand k may be sparse (set by the JIT's sparsity analysis); only decides which operands the einsum engine measures
    void set_sparse_candidates(std::uint32_t m) { sparse_mask_ = m; }
    const std::string& equation() const { return equation_; }
    bool grad_pattern() const { return grad_pattern_; }
    // the routing decisions this node cached (routes::DecisionSlot), for the .dot graph: "route.fwd=<route>[ (replays/decisions)]", "route.bwd<i>=..."; the route text is built here, at the dump
    void decision_notes(std::vector<std::pair<std::string, std::string>>& out) const override {
        for (std::size_t j = 0; j < slots_.size(); ++j) {
            const coo::routes::DecisionSlot& d = slots_[j]; if (d.decisions == 0) continue;
            std::string v = d.verdict == coo::routes::Verdict::Routed ? coo::routes::route_name(d.route) : coo::routes::verdict_name(d.verdict);
            v += " (" + std::to_string(d.replays) + " replays / " + std::to_string(d.decisions) + " decisions)";
            out.emplace_back(j == 0 ? "route.fwd" : "route.bwd" + std::to_string(j - 1), std::move(v));
        }
    }
    const std::vector<coo::routes::DecisionSlot>& decision_slots() const { return slots_; }

private:
    coo::routes::DecisionSlot& slot(std::size_t j) const { if (slots_.size() <= j) slots_.resize(std::max<std::size_t>(j + 1, this->inputs_.size() + 1)); return slots_[j]; }
    mutable std::vector<coo::routes::DecisionSlot> slots_;   // [0] the forward einsum, [1 + i] the gradient of input i
    bool grad_pattern_ = false;
    // the node's engine (param `engine`) applies to the forward einsum and to every gradient einsum of the backward pass
    A scoped_einsum(const std::string& eq, const std::vector<A>& operands, std::uint32_t mask, const std::vector<OperandCache*>* caches) const {
        if (engine_ < 0) return this->b().einsum_ctx(eq, operands, mask, *caches);
        EinsumEngineScope scope(static_cast<EinsumEngine>(engine_));
        return this->b().einsum_ctx(eq, operands, mask, *caches);
    }
    int engine_ = -1;   // -1: process default
    std::uint32_t sparse_mask_ = ~0u;
    std::string equation_;
    EinsumSpec spec_;
};

inline const AutoRegisterOp<EinsteinSumOp> auto_register_einsteinsum{};

}  // namespace logds::AGREE
