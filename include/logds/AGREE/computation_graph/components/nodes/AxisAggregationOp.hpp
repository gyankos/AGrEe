// AxisAggregationOp.hpp - Aggregate: Keeps the axes in `retained_axes` fixed and collapses all the others (SUM / PRODUCT / MAX / MIN).
#pragma once
#include "logds/AGREE/computation_graph/components/nodes/op_node.hpp"

namespace logds::AGREE {

/**
 * Keeps the axes in `retained_axes` fixed and collapses all the others (SUM / PRODUCT / MAX / MIN).
 * DISCREPANCY[D1/D4] (several problems in the Python version):
 * * static_shape_inference ignored retained_axes (it returned the full input shape); it is now parameter-aware.
 * * forward() did not `return self.output`; backward SUM did `ones_like(X) * upstream_grad`, which broadcasts
 * the (reduced) upstream gradient against the TRAILING axes and therefore only worked by luck; the reduced
 * axes are now re-inserted (expand_dims) before broadcasting.
 * * PRODUCT had no backward at all; it now has a zero-safe one (exactly one zero -> only that element gets the
 * product of the others, two or more zeros -> 0).
 * * the backend lacked `min` / `ones_like`.
 * DISCREPANCY[P9] (applied): for MAX / MIN Python sent the full upstream gradient to *every* element equal to the
 * extremum, so with k tied elements the gradient mass was multiplied by k (saturated inputs, e.g. clipped values, tie
 * massively). The gradient is now shared equally among the tied elements (a valid subgradient: the contributions sum to
 * the upstream value). With several collapsed axes the split is applied stage by stage, as the reduction is.
 */
template <class A>
class AxisAggregationOp final : public OpCRTP<AxisAggregationOp<A>, A> {
public:
    static constexpr std::string_view kName = "Aggregate";
    static inline const OpParams kDefaults{
        {"mode", "SUM"},
        {"retained_axes", std::vector<std::int64_t>{0}},
    };
    using Base = OpCRTP<AxisAggregationOp<A>, A>;
    using typename Base::BackendPtr;
    using typename Base::TensorPtr;

    AxisAggregationOp(std::string name, std::vector<TensorPtr> inputs, BackendPtr backend, const OpParams& p = {})
        : Base(std::move(name), std::move(inputs), std::move(backend), p),
          mode_(this->params_.get_string("mode", "SUM")),
          retained_(this->params_.get_ints("retained_axes", {0})) {
        if (mode_ != "SUM" && mode_ != "PRODUCT" && mode_ != "MAX" && mode_ != "MIN")
            throw std::invalid_argument(std::format("Aggregate: modalità '{}' non supportata (SUM|PRODUCT|MAX|MIN).", mode_));
    }

    static Shape static_shape_inference([[maybe_unused]] const std::vector<Shape>& s, [[maybe_unused]] const OpParams& P) {
        detail::require_arity(s, 1, "Aggregate");
        const Shape& sh = s[0];
        std::vector<bool> keep(sh.size(), false);
        for (auto a : P.get_ints("retained_axes", {0})) keep[detail::axis_of(a, sh.size(), "Aggregate")] = true;
        Shape out;
        for (std::size_t i = 0; i < sh.size(); ++i)
            if (keep[i]) out.push_back(sh[i]);
        return out;
    }

    const TensorPtr& forward() override {
        [[maybe_unused]] auto& b = this->b();
        [[maybe_unused]] auto x = [this](std::size_t i) -> const A& { return this->data_of(i); };
        [[maybe_unused]] auto sig = [this](const A& v) { return this->safe_sigmoid(v); };
        [[maybe_unused]] auto sp = [this](const A& v) { return this->safe_softplus(v); };
        [[maybe_unused]] auto& out = this->output_->data;
        stages_.clear();
        axes_.clear();
        A res = x(0);
        const int rank = static_cast<int>(b.shape(res).size());
        std::vector<bool> keep(rank, false);
        for (auto a : retained_) keep[normalize_axis(static_cast<int>(a), rank)] = true;
        for (int axis = rank - 1; axis >= 0; --axis) {  // backwards, so the remaining axis indices stay valid
            if (keep[axis]) continue;
            stages_.push_back(res);
            axes_.push_back(axis);
            if (mode_ == "SUM") res = b.sum(res, axis, false);
            else if (mode_ == "PRODUCT") res = b.prod(res, axis, false);
            else if (mode_ == "MAX") res = b.max(res, axis, false);
            else res = b.min(res, axis, false);
        }
        out = res;
        return this->output_;
    }

    void backward([[maybe_unused]] const A& up) override {
        [[maybe_unused]] auto& b = this->b();
        [[maybe_unused]] auto& in = this->inputs_;
        [[maybe_unused]] auto val = [&](std::size_t i) -> const A& { return value_of(in[i]->data, "input"); };
        [[maybe_unused]] auto yv = [this]() -> const A& { return value_of(this->output_->data, "output"); };
        [[maybe_unused]] auto acc = [this](Tensor<A>& t, const A& g) { this->accumulate_grad(t, g); };
        [[maybe_unused]] auto sig = [this](const A& v) { return this->safe_sigmoid(v); };
        [[maybe_unused]] auto spd = [this](const A& v) { return this->safe_softplus_derivative(v); };
        if (!in[0]->requires_grad) return;
        A g = up;
        for (std::size_t k = stages_.size(); k-- > 0;) {  // undo the reductions in reverse order
            const int axis = axes_[k];
            const A& s = stages_[k];
            A ge = b.expand_dims(g, axis);
            if (mode_ == "SUM") {
                g = b.mul(ge, b.ones_like(s));
            } else if (mode_ == "MAX" || mode_ == "MIN") {
                A extremum = mode_ == "MAX" ? b.max(s, axis, true) : b.min(s, axis, true);
                A ties = b.eq(s, extremum);                              // 1 where the element is (one of) the extremum
                g = b.mul(ge, b.div(ties, b.sum(ties, axis, true)));     // shared equally among the ties (P9)
            } else {  // PRODUCT, zero-safe
                A is_zero = b.eq(s, b.zeros_like(s));
                A nz = b.where(is_zero, 1.0, s);
                A p_nz = b.prod(nz, axis, true);
                A zeros_cnt = b.sum(is_zero, axis, true);
                A none = b.eq(zeros_cnt, b.zeros_like(zeros_cnt));
                A one = b.eq(zeros_cnt, b.ones_like(zeros_cnt));
                A factor = b.where(none, b.div(p_nz, nz), b.where(b.logical_and(one, is_zero), p_nz, b.zeros_like(nz)));
                g = b.mul(ge, factor);
            }
        }
        acc(*in[0], g);
    }

private:
    std::string mode_;
    std::vector<std::int64_t> retained_;
    mutable std::vector<A> stages_;  // input of each reduction step (needed by backward)
    mutable std::vector<int> axes_;
};

inline const AutoRegisterOp<AxisAggregationOp> auto_register_aggregate{};

}  // namespace logds::AGREE
