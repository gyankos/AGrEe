// FilterOp.hpp - Filter: Filters a tensor against a constant. Forward: crisp 0/1 mask. Backward: INTENTIONAL surrogate gradient
#pragma once
#include "logds/AGREE/computation_graph/components/nodes/op_node.hpp"

namespace logds::AGREE {

/**
 * Filters a tensor against a constant. Forward: crisp 0/1 mask. Backward: INTENTIONAL surrogate gradient
 * (derivative of a temperature-scaled sigmoid centred on the constant) so the gradient reaches the weights
 * upstream of the boolean decision instead of vanishing. Kept exactly as in Python.
 * DISCREPANCY[D34]: an unsupported `mode` used to fail only at the first forward(); it is now rejected when
 * the node is built.
 */
template <class A>
class FilterOp final : public OpCRTP<FilterOp<A>, A> {
public:
    static constexpr std::string_view kName = "Filter";
    static constexpr std::array<std::pair<std::string_view, std::string_view>, 1> kChoices{std::pair<std::string_view, std::string_view>{"mode", ">|>=|<|<=|=|!="}};   // accepted spellings (catalog.hpp: the GUI's suggestions)
    static inline const OpParams kDefaults{
        {"mode", ">"},
        {"constant", 0.0},
        {"temperature", 0.1},
    };
    using Base = OpCRTP<FilterOp<A>, A>;
    using typename Base::BackendPtr;
    using typename Base::TensorPtr;

    enum class Mode : std::uint8_t { Gt, Ge, Lt, Le, Eq, Ne };
    // the symbol is parsed ONCE here (the edge: the YAML spells the comparison with its symbol); everything else branches on the enumerator
    static Mode parse_mode(const std::string& t) {
        if (t == ">") return Mode::Gt;
        if (t == ">=") return Mode::Ge;
        if (t == "<") return Mode::Lt;
        if (t == "<=") return Mode::Le;
        if (t == "=") return Mode::Eq;
        if (t == "!=") return Mode::Ne;
        throw std::invalid_argument(std::format("Modalità filtro '{}' non supportata.", t));
    }
    bool holds(double v) const {   // the scalar comparison of the filter
        switch (mode_) { case Mode::Gt: return v > constant_; case Mode::Ge: return v >= constant_; case Mode::Lt: return v < constant_; case Mode::Le: return v <= constant_; case Mode::Eq: return v == constant_; default: return v != constant_; }
    }
    // an absent cell is 0: the filter is zero-preserving when 0 does NOT satisfy it; the dense formula (and its surrogate gradient) drive the sparse paths
    bool zero_preserving() const override { return !holds(0.0) && std::isfinite(constant_); }
    A map_values(const A& v) const override { return forward_dense(v); }
    A map_grad(const A& x, const A& up) const override { return surrogate_grad(x, up); }

    FilterOp(std::string name, std::vector<TensorPtr> inputs, BackendPtr backend, const OpParams& p = {})
        : Base(std::move(name), std::move(inputs), std::move(backend), p),
          mode_(parse_mode(this->params_.get_string("mode", ">"))),
          constant_(this->params_.get_double("constant", 0.0)),
          temperature_(this->params_.get_double("temperature", 0.1)) {
    }

    static Shape static_shape_inference([[maybe_unused]] const std::vector<Shape>& s, [[maybe_unused]] const OpParams& P) {
        return detail::unary_shape(s, kName);
    }

    A forward_dense(const A& xv) const {
        auto& b = this->b();
        A c = b.full_like(xv, constant_);
        switch (mode_) { case Mode::Gt: return b.gt(xv, c); case Mode::Ge: return b.ge(xv, c); case Mode::Lt: return b.lt(xv, c); case Mode::Le: return b.le(xv, c); case Mode::Eq: return b.eq(xv, c); default: return b.ne(xv, c); }
    }
    A surrogate_grad(const A& xv, const A& up) const {
        auto& b = this->b();
        A centered = b.divs(b.subs(xv, constant_), temperature_);
        A s = this->safe_sigmoid(centered);                          // clipped to [-15, 15] like Python
        A surrogate = b.divs(b.mul(s, b.rsubs(1.0, s)), temperature_);
        if (mode_ == Mode::Lt || mode_ == Mode::Le) surrogate = b.neg(surrogate);   // inverted direction -> inverted sign
        return b.mul(up, surrogate);
    }

    const TensorPtr& forward() override {
        [[maybe_unused]] auto& out_t = *this->output_;
        [[maybe_unused]] auto x = [this](std::size_t i) -> const A& { return this->data_of(i); };
        if (this->sparse_map_forward()) return this->output_;
        out_t.set_data(forward_dense(x(0)));
        return this->output_;
    }

    void backward([[maybe_unused]] const A& up) override {
        [[maybe_unused]] auto& b = this->b();
        [[maybe_unused]] auto& in = this->inputs_;
        [[maybe_unused]] auto val = [&](std::size_t i) -> const A& { return value_of(*in[i], "input"); };
        [[maybe_unused]] auto yv = [this]() -> const A& { return value_of(*this->output_, "output"); };
        [[maybe_unused]] auto acc = [this](Tensor<A>& t, const A& g) { this->accumulate_grad(t, g); };
        [[maybe_unused]] auto sig = [this](const A& v) { return this->safe_sigmoid(v); };
        [[maybe_unused]] auto spd = [this](const A& v) { return this->safe_softplus_derivative(v); };
        auto& X = *in[0];
        if (X.requires_grad) acc(X, surrogate_grad(val(0), up));
    }

private:
    Mode mode_;
    double constant_;
    double temperature_;
};

inline const AutoRegisterOp<FilterOp> auto_register_filter{};

}  // namespace logds::AGREE
