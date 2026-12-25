// FusedMergedOp.hpp - ONE explicit n-ary operator that replaces a tree of operators of the same associative family.
//
// Rewrites performed by JitCompiler::find_merges (all of them remove nodes AND intermediate tensors):
//   Sum      CellWiseSum(CellWiseSum(a,b),c)                      -> CellWiseSum(a,b,c)
//   Prod     HadamardProduct / ProductAnd / AlternativeFuzzy(Product,AND) trees -> one n-ary product
//   ProdOr   ProductOr / AlternativeFuzzy(Product,OR) trees      -> one n-ary probabilistic sum (fold x+y-x*y)
//   Min/Max  GoedelAnd / GoedelOr / AlternativeFuzzy(Goedel,..)  -> n-ary min / max (first extremum receives the gradient,
//            which is exactly where the nested binary operators send it: ties go to the left operand)
//   Einsum   EinsteinSum(.., EinsteinSum(..), ..)                -> one einsum whose equation is REWRITTEN (inner output
//            labels take the labels the outer equation gave them, contracted labels get fresh letters) and evaluated
//            with a pairwise contraction plan (einsum_path.hpp)
//   Identity not(not(x)) -> x          Not   not(not(not(x))) -> not(x)      (Logical, mode "not": 1 - x)
//
// Equivalence contract (checked by src/examples/test_merge.cpp, same principle as the other JIT passes: the merged graph
// must return the same result as the original one):
//   * Sum, Min, Max, Identity, Not: forward and backward are BIT-IDENTICAL for the 0/1 masks and the data used in the tests
//     (clipping of the nested nodes is idempotent: clip2(clip5(clip2(g))) == clip2(g), masks are 0/1).
//   * Prod, ProdOr, Einsum: equal up to float rounding (different association order) - but ONLY when gradient clipping is OFF.
//     The nested graph clips the gradient of every inner node (grad_clip.hpp); the merged operator has no inner node, so with an
//     active clip the results differ whenever the clip fires (measured: 1155 on a saturating Hadamard test). JitCompiler therefore
//     merges these three families only for GradClip::off(); with clipping off the saturating tests agree to rounding (0.0 measured).
//     Sum / Min / Max / Not are exact for every policy with node >= contribution.
//   * Identity removes 1-(1-x): equal for masks, <= 1 ulp otherwise.
// Association: floating point products/sums are not associative, therefore an inner operator is absorbed only where the
// evaluation order is preserved (first operand, or either operand when the root is binary because x*y == y*x bitwise);
// Min/Max/Einsum have no such restriction.
//
// Like FusedChainOp the operator shares the exit's output tensor, so downstream nodes, transform() and losses on the exit
// name keep working; absorbed names are rejected with the usual explicit error. expanded() returns the original operators so
// checkpoints are written un-fused.
#pragma once
#include <optional>

#include "logds/AGREE/computation_graph/components/nodes/ForeSum/equation/einsum_equation.hpp"
#include "logds/AGREE/computation_graph/components/nodes/ew_fused.hpp"
#include "logds/AGREE/computation_graph/components/nodes/op_node.hpp"
#include "logds/AGREE/computation_graph/components/nodes/grad_pattern.hpp"
#include "logds/AGREE/computation_graph/components/nodes/ForeSum/routes/routes.hpp"
#include "logds/AGREE/computation_graph/components/nodes/ForeSum/equation/einsum_path.hpp"

namespace logds::AGREE {

template <class A>
class FusedMergedOp final : public OpNode<A> {
public:
    using Base = OpNode<A>;
    using typename Base::BackendPtr;
    using typename Base::TensorPtr;
    using OpPtr = std::shared_ptr<OpNode<A>>;

    // SumProd: x + (f1 * f2 * ...), leaves = [x, f1, f2, ...] (a CellWiseSum fed by a Hadamard tree; JIT with clipping off only)
    enum class Kind { Sum, Prod, ProdOr, Min, Max, Einsum, Identity, Not, SumProd };

    FusedMergedOp(std::string name, Kind kind, std::string equation, std::vector<TensorPtr> leaves, std::vector<OpPtr> originals, BackendPtr backend)
        : Base(std::move(name), std::move(leaves), std::move(backend), originals.back()->output_shape(),
               OpParams{{"components", describe(originals)}, {"equation", equation}}),
          kind_(kind),
          equation_(std::move(equation)),
          originals_(std::move(originals)),
          type_("Merged" + std::string(kind_name(kind_)) + "[" + describe(originals_) + "]") {
        if (kind_ == Kind::Einsum) spec_ = EinsumSpec::parse(equation_, this->inputs_.size());
        this->output_ = originals_.back()->output();
    }

    std::string_view type_name() const override { return type_; }
    // the routing decisions the Einsum node cached (routes::DecisionSlot) for the .dot graph; the route text is built here, at the dump
    void decision_notes(std::vector<std::pair<std::string, std::string>>& out) const override {
        for (std::size_t j = 0; j < slots_.size(); ++j) {
            const coo::routes::DecisionSlot& d = slots_[j]; if (d.decisions == 0) continue;
            std::string v = d.verdict == coo::routes::Verdict::Routed ? coo::routes::route_name(d.route) : coo::routes::verdict_name(d.verdict);
            v += " (" + std::to_string(d.replays) + " replays / " + std::to_string(d.decisions) + " decisions)";
            out.emplace_back(j == 0 ? "route.fwd" : "route.bwd" + std::to_string(j - 1), std::move(v));
        }
    }
    const std::vector<coo::routes::DecisionSlot>& decision_slots() const { return slots_; }
    // Einsum only: bit k = leaf k may be sparse (JIT sparsity analysis); decides which operands the einsum engine measures, never the value
    void set_sparse_candidates(std::uint32_t m) { sparse_mask_ = m; }

    Shape infer_output_shape(const std::vector<Shape>& s) const override {
        return kind_ == Kind::Einsum ? spec_->infer_shape(s) : s.at(0);
    }

    const TensorPtr& forward() override {
        auto& b = this->b();
        auto x = [this](std::size_t i) -> const A& { return this->data_of(i); };
        const std::size_t n = this->inputs_.size();
        if (kind_ == Kind::SumProd) {
            if (b.inplace()) {
                std::vector<const A*> f;
                for (std::size_t i = 1; i < n; ++i) f.push_back(&x(i));
                if (ew::sum_prod_forward(b, this->output_->emit(), x(0), f)) return this->output_;
            }
            A p = b.mul(x(1), x(2 < n ? 2 : 1));  // n >= 3 by construction (one sum operand + >= 2 factors)
            for (std::size_t i = 3; i < n; ++i) p = b.mul(std::move(p), x(i));
            this->output_->set_data(b.add(x(0), std::move(p)));
            return this->output_;
        }
        if (b.inplace() && (kind_ == Kind::Sum || kind_ == Kind::Prod)) {  // one block-wise pass into the persistent output (ops/ew_fused.hpp)
            std::vector<const A*> ins;
            for (std::size_t i = 0; i < n; ++i) ins.push_back(&x(i));
            if (ew::same_shape_raw(b, ins)) {
                ew::nary_forward(b, this->output_->emit(), ins, kind_ == Kind::Prod);
                return this->output_;
            }
        }
        // Sum / Prod: the first step allocates the result, the following ones reuse it (rvalue overloads, in-place mode) instead of copying x(0) and allocating per step
        A r = (n >= 2 && (kind_ == Kind::Sum || kind_ == Kind::Prod)) ? (kind_ == Kind::Sum ? b.add(x(0), x(1)) : b.mul(x(0), x(1))) : x(0);
        switch (kind_) {
            case Kind::Sum: for (std::size_t i = 2; i < n; ++i) r = b.add(std::move(r), x(i)); break;
            case Kind::Prod: for (std::size_t i = 2; i < n; ++i) r = b.mul(std::move(r), x(i)); break;
            case Kind::ProdOr: for (std::size_t i = 1; i < n; ++i) r = b.sub(b.add(r, x(i)), b.mul(r, x(i))); break;
            case Kind::Min: for (std::size_t i = 1; i < n; ++i) r = b.where(b.le(r, x(i)), r, x(i)); break;
            case Kind::Max: for (std::size_t i = 1; i < n; ++i) r = b.where(b.ge(r, x(i)), r, x(i)); break;
            case Kind::Einsum: {
                std::vector<A> ops;
                for (std::size_t i = 0; i < n; ++i) ops.push_back(x(i));
                if (n <= 2 || b.plans_einsum()) {   // the operands' caches reach the registry: a pinned COO parameter is read as it is (no nnz scan / conversion per call)
                    std::vector<OperandCache*> caches;
                    for (std::size_t i = 0; i < n; ++i) caches.push_back(this->inputs_[i]->cache.get());
                    const coo::routes::DecisionScope ds(&slot(0));   // the node caches how its forward einsum was decided (routes::DecisionSlot)
                    r = b.einsum_ctx(equation_, ops, sparse_mask_, caches);
                } else r = einsum_planned<A>(b, equation_, ops, sparse_mask_);
                break;
            }
            case Kind::Identity: break;
            case Kind::Not: r = b.logical_not(r); break;
            case Kind::SumProd: break;  // handled above
        }
        this->output_->set_data(std::move(r));
        return this->output_;
    }

    void backward(const A& up) override {
        auto& b = this->b();
        auto& in = this->inputs_;
        auto val = [&](std::size_t i) -> const A& { return value_of(*in[i], "input"); };
        auto acc = [this](Tensor<A>& t, const A& g) { this->accumulate_grad(t, g); };
        const std::size_t n = in.size();
        switch (kind_) {
            case Kind::Sum:
                for (auto& t : in)
                    if (t->requires_grad) acc(*t, up);
                break;
            case Kind::Identity:
                if (in[0]->requires_grad) acc(*in[0], up);
                break;
            case Kind::SumProd: {
                if (in[0]->requires_grad) acc(*in[0], up);
                const std::vector<std::shared_ptr<Tensor<A>>> factors(in.begin() + 1, in.end());
                if (b.inplace() && ew::prod_backward(b, factors, up, this->clip_.contribution)) break;
                for (std::size_t idx = 1; idx < n; ++idx) {
                    if (!in[idx]->requires_grad) continue;
                    A others; bool have = false;
                    for (std::size_t j = 1; j < n; ++j) {
                        if (j == idx) continue;
                        others = have ? b.mul(std::move(others), val(j)) : val(j); have = true;
                    }
                    acc(*in[idx], b.mul(std::move(others), up));
                }
                break;
            }
            case Kind::Not:
                if (in[0]->requires_grad) acc(*in[0], b.neg(up));
                break;
            case Kind::Prod:
            case Kind::ProdOr:
                if (kind_ == Kind::Prod && b.inplace() && ew::prod_backward(b, in, up, this->clip_.contribution)) break;
                for (std::size_t idx = 0; idx < n; ++idx) {
                    if (!in[idx]->requires_grad) continue;
                    // product of the other factors in index order (same float result as before); no copy of a plain factor, temporaries reused
                    A others; bool have = false;
                    const A* single = nullptr;  // the only other factor so far, still a reference to a stored tensor (Prod)
                    for (std::size_t j = 0; j < n; ++j) {
                        if (j == idx) continue;
                        if (kind_ == Kind::Prod) {
                            if (!single && !have) single = &val(j);
                            else if (single) { others = b.mul(*single, val(j)); single = nullptr; have = true; }
                            else others = b.mul(std::move(others), val(j));
                        } else {
                            A f = b.rsubs(1.0, val(j));
                            others = have ? b.mul(std::move(others), f) : std::move(f); have = true;
                        }
                    }
                    if (single) acc(*in[idx], b.mul(up, *single));
                    else acc(*in[idx], b.mul(std::move(others), up));  // commutative: bitwise equal to up * others
                }
                break;
            case Kind::Min:
            case Kind::Max: {
                // replay of the running extremum: take[k] = 1 where operand k strictly beats the extremum of 0..k-1
                std::vector<A> take(n, up);
                A r = val(0);
                for (std::size_t k = 1; k < n; ++k) {
                    A keep = kind_ == Kind::Min ? b.le(r, val(k)) : b.ge(r, val(k));
                    take[k] = b.rsubs(1.0, keep);
                    r = b.where(keep, r, val(k));
                }
                A alive = b.ones_like(r);
                for (std::size_t k = n; k-- > 1;) {
                    if (in[k]->requires_grad) acc(*in[k], b.mul(up, b.mul(take[k], alive)));
                    alive = b.mul(alive, b.rsubs(1.0, take[k]));
                }
                if (in[0]->requires_grad) acc(*in[0], b.mul(up, alive));
                break;
            }
            case Kind::Einsum: {
                const coo::routes::PhaseScope bwd_phase(1);   // gradient einsums: a backward case for the registry
                for (std::size_t i = 0; i < n; ++i) {
                    if (!in[i]->requires_grad) continue;
                    const auto plan = spec_->grad_plan(i);
                    std::vector<A> operands{up};
                    for (std::size_t j = 0; j < n; ++j)
                        if (j != i) operands.push_back(val(j));
                    const IntShape target_shape = in[i]->is_sparse_layout() ? in[i]->value_shape(b) : b.shape(val(i));
                    for (char label : plan.ones_labels) operands.push_back(b.adds(b.zeros({target_shape[spec_->inputs[i].find(label)]}), 1.0));
                    if ((grad_pattern_ || in[i]->fixed_mask) && b.has_einsum_pattern()) {   // a fixed-mask parameter: its gradient only at the stored cells (see EinsteinSumOp param grad_pattern)
                        if (b.inplace() && b.has_einsum_pattern_values()) {   // compact: nnz floats, no dense buffer (see Tensor::cg)
                            if (auto sp = grad_pattern_sp(*in[i], target_shape)) { this->accumulate_grad_compact(*in[i], sp, b.einsum_pattern_values(plan.equation, operands, *sp)); continue; }
                        }
                        if (const coo::Coo* pat = grad_pattern_of(*in[i], target_shape)) { acc(*in[i], b.einsum_pattern(plan.equation, operands, *pat)); continue; }
                    }
                    if (operands.size() <= 2 || b.plans_einsum()) {
                        std::vector<OperandCache*> caches{nullptr};   // the upstream gradient is never cached
                        for (std::size_t j = 0; j < n; ++j) if (j != i) caches.push_back(in[j]->cache.get());
                        caches.resize(operands.size(), nullptr);
                        const coo::routes::DecisionScope ds(&slot(1 + i));
                        acc(*in[i], b.einsum_ctx(plan.equation, operands, einsum_grad_mask(sparse_mask_, i, in.size()), caches));
                    } else acc(*in[i], einsum_planned<A>(b, plan.equation, operands, einsum_grad_mask(sparse_mask_, i, in.size())));
                }
                break;
            }
        }
    }

    std::vector<const OpNode<A>*> expanded() const override {
        std::vector<const OpNode<A>*> r;
        for (auto& op : originals_) r.push_back(op.get());
        return r;
    }
    std::vector<TensorPtr> internal_tensors() const override {
        std::vector<TensorPtr> r;
        for (std::size_t k = 0; k + 1 < originals_.size(); ++k) r.push_back(originals_[k]->output());
        return r;
    }
    Kind kind() const { return kind_; }
    void set_grad_pattern(bool on) { grad_pattern_ = on; }   // the JIT copies the flag of the absorbed EinsteinSum nodes
    const std::string& equation() const { return equation_; }

    static constexpr std::string_view kind_name(Kind k) {
        switch (k) {
            case Kind::Sum: return "Sum";
            case Kind::Prod: return "Prod";
            case Kind::ProdOr: return "ProdOr";
            case Kind::Min: return "Min";
            case Kind::Max: return "Max";
            case Kind::Einsum: return "Einsum";
            case Kind::Identity: return "Identity";
            case Kind::Not: return "Not";
            case Kind::SumProd: return "SumProd";
        }
        return "?";
    }

private:
    coo::routes::DecisionSlot& slot(std::size_t j) const { if (slots_.size() <= j) slots_.resize(std::max<std::size_t>(j + 1, this->inputs_.size() + 1)); return slots_[j]; }
    mutable std::vector<coo::routes::DecisionSlot> slots_;   // Einsum: [0] forward, [1 + i] the gradient of input i
    static std::string describe(const std::vector<OpPtr>& ops) {
        std::string s;
        for (auto& op : ops) s += (s.empty() ? "" : "+") + std::string(op->type_name());
        return s;
    }

    Kind kind_;
    std::uint32_t sparse_mask_ = ~0u;
    bool grad_pattern_ = false;
    std::string equation_;
    std::vector<OpPtr> originals_;
    std::string type_;
    std::optional<EinsumSpec> spec_;
};

}  // namespace logds::AGREE
