// AxisAggregationOp.hpp - Aggregate: Keeps the axes in `retained_axes` fixed and collapses all the others (SUM / PRODUCT / MAX / MIN); without `retained_axes` every axis is collapsed (a scalar).
#pragma once
#include <magic_enum/magic_enum.hpp>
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
// at namespace scope, not nested in the class template: magic_enum cannot reflect enums of a class template with clang-based compilers (icx/icpx)
enum class AxisAggregationMode : std::uint8_t { Sum, Product, Max, Min };
template <class A>
class AxisAggregationOp final : public OpCRTP<AxisAggregationOp<A>, A> {
public:
    static constexpr std::string_view kName = "Aggregate";
    static constexpr std::array<std::pair<std::string_view, std::string_view>, 1> kChoices{std::pair<std::string_view, std::string_view>{"mode", "SUM|PRODUCT|MAX|MIN"}};   // accepted spellings (catalog.hpp: the GUI's suggestions)
    static inline const OpParams kDefaults{
        {"mode", "SUM"},
        {"retained_axes", std::vector<std::int64_t>{}},   // none: every axis is reduced (the language's default); list the axes to keep
    };
    using Base = OpCRTP<AxisAggregationOp<A>, A>;
    using typename Base::BackendPtr;
    using typename Base::TensorPtr;

    using Mode = AxisAggregationMode;
    // the text is parsed ONCE here (the edge); everything else branches on the enumerator
    static Mode parse_mode(const std::string& text) {
        const auto m = magic_enum::enum_cast<Mode>(text, magic_enum::case_insensitive);
        if (!m) throw std::invalid_argument(std::format("Aggregate: modalità '{}' non supportata (SUM|PRODUCT|MAX|MIN).", text));
        return *m;
    }

    AxisAggregationOp(std::string name, std::vector<TensorPtr> inputs, BackendPtr backend, const OpParams& p = {})
        : Base(std::move(name), std::move(inputs), std::move(backend), p),
          mode_(parse_mode(this->params_.get_string("mode", "SUM"))),
          retained_(this->params_.get_ints("retained_axes", {})) {}

    static Shape static_shape_inference([[maybe_unused]] const std::vector<Shape>& s, [[maybe_unused]] const OpParams& P) {
        detail::require_arity(s, 1, "Aggregate");
        const Shape& sh = s[0];
        std::vector<bool> keep(sh.size(), false);
        for (auto a : P.get_ints("retained_axes", {})) keep[detail::axis_of(a, sh.size(), "Aggregate")] = true;
        Shape out;
        for (std::size_t i = 0; i < sh.size(); ++i)
            if (keep[i]) out.push_back(sh[i]);
        return out;
    }

    // a Coo input is reduced into the dense output directly (no dense copy of the input); false: not applicable, the dense path runs
    bool sparse_forward() {
        if constexpr (LayoutOps<A>::kSparse) {
            if (this->b().inplace()) return false;
            Tensor<A>& X = *this->inputs_[0];
            const coo::Coo* c = LayoutOps<A>::facet(X);
            if (!c) return false;
            const int rank = static_cast<int>(c->dims.size());
            std::vector<bool> drop(rank, true);
            for (auto a : retained_) drop[normalize_axis(static_cast<int>(a), rank)] = false;
            const auto kind = mode_ == Mode::Sum ? sparse_ew::ReduceKind::Sum : mode_ == Mode::Product ? sparse_ew::ReduceKind::Prod : mode_ == Mode::Max ? sparse_ew::ReduceKind::Max : sparse_ew::ReduceKind::Min;
            auto r = sparse_ew::reduce_coo(*c, drop, kind);
            if (!r) return false;
            stages_.clear(); axes_.clear();
            for (int axis = rank - 1; axis >= 0; --axis) if (drop[axis]) axes_.push_back(axis);
            in_shape_ = IntShape(c->dims.begin(), c->dims.end()); sparse_fwd_ = true;
            this->output_->set_data(*r);
            layout_stats().sparse_fwd.fetch_add(1, std::memory_order_relaxed);
            return true;
        }
        return false;
    }
    bool accepts_coo() const override { return true; }
    std::uint32_t accepts_mask() const override { return layout_bit(Layout::Coo); }

    const TensorPtr& forward() override {
        [[maybe_unused]] auto& b = this->b();
        [[maybe_unused]] auto x = [this](std::size_t i) -> const A& { return this->data_of(i); };
        [[maybe_unused]] auto& out_t = *this->output_;
        sparse_fwd_ = false;
        if (sparse_forward()) return this->output_;
        A res = reduce_dense(x(0), true);
        out_t.set_data(res);
        return this->output_;
    }
    // the stage-by-stage dense reduction (axes collapsed from the last to the first); record = keep each stage's input for the backward
    A reduce_dense(const A& xin, bool record) {
        auto& b = this->b();
        stages_.clear(); axes_.clear();
        A res = xin;
        const int rank = static_cast<int>(b.shape(res).size());
        std::vector<bool> keep(rank, false);
        for (auto a : retained_) keep[normalize_axis(static_cast<int>(a), rank)] = true;
        for (int axis = rank - 1; axis >= 0; --axis) {  // backwards, so the remaining axis indices stay valid
            if (keep[axis]) continue;
            if (record) stages_.push_back(res);
            axes_.push_back(axis);
            if (mode_ == Mode::Sum) res = b.sum(res, axis, false);
            else if (mode_ == Mode::Product) res = b.prod(res, axis, false);
            else if (mode_ == Mode::Max) res = b.max(res, axis, false);
            else res = b.min(res, axis, false);
        }
        return res;
    }

    void backward([[maybe_unused]] const A& up) override {
        [[maybe_unused]] auto& b = this->b();
        [[maybe_unused]] auto& in = this->inputs_;
        [[maybe_unused]] auto val = [&](std::size_t i) -> const A& { return value_of(*in[i], "input"); };
        [[maybe_unused]] auto yv = [this]() -> const A& { return value_of(*this->output_, "output"); };
        [[maybe_unused]] auto acc = [this](Tensor<A>& t, const A& g) { this->accumulate_grad(t, g); };
        [[maybe_unused]] auto sig = [this](const A& v) { return this->safe_sigmoid(v); };
        [[maybe_unused]] auto spd = [this](const A& v) { return this->safe_softplus_derivative(v); };
        if (!in[0]->requires_grad) return;
        A g = up;
        if (sparse_fwd_) {
            if (mode_ == Mode::Sum) {   // SUM reads no value: only the shapes of the stages (the input was never densified)
                std::vector<IntShape> shapes; IntShape sh = in_shape_;
                for (int axis : axes_) { shapes.push_back(sh); sh.erase(sh.begin() + axis); }
                for (std::size_t k = shapes.size(); k-- > 0;) g = b.mul(b.expand_dims(g, axes_[k]), b.ones_like(b.zeros(shapes[k])));
                acc(*in[0], g);
                return;
            }
            reduce_dense(val(0), true);   // MAX / MIN / PRODUCT need the values: the input is densified once here (counted), the stages are rebuilt
        }
        for (std::size_t k = stages_.size(); k-- > 0;) {  // undo the reductions in reverse order
            const int axis = axes_[k];
            const A& s = stages_[k];
            A ge = b.expand_dims(g, axis);
            if (mode_ == Mode::Sum) {
                g = b.mul(ge, b.ones_like(s));
            } else if (mode_ == Mode::Max || mode_ == Mode::Min) {
                A extremum = mode_ == Mode::Max ? b.max(s, axis, true) : b.min(s, axis, true);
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
    Mode mode_;
    bool sparse_fwd_ = false;   // the last forward reduced a Coo input without densifying it (stages_ is then empty; backward rebuilds what it needs)
    IntShape in_shape_;
    std::vector<std::int64_t> retained_;
    mutable std::vector<A> stages_;  // input of each reduction step (needed by backward)
    mutable std::vector<int> axes_;
};

inline const AutoRegisterOp<AxisAggregationOp> auto_register_aggregate{};

}  // namespace logds::AGREE
