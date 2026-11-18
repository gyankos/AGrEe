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
    static inline const OpParams kDefaults{
        {"mode", ">"},
        {"constant", 0.0},
        {"temperature", 0.1},
    };
    using Base = OpCRTP<FilterOp<A>, A>;
    using typename Base::BackendPtr;
    using typename Base::TensorPtr;

    FilterOp(std::string name, std::vector<TensorPtr> inputs, BackendPtr backend, const OpParams& p = {})
        : Base(std::move(name), std::move(inputs), std::move(backend), p),
          mode_(this->params_.get_string("mode", ">")),
          constant_(this->params_.get_double("constant", 0.0)),
          temperature_(this->params_.get_double("temperature", 0.1)) {
        if (mode_ != ">" && mode_ != ">=" && mode_ != "<" && mode_ != "<=" && mode_ != "=" && mode_ != "!=")
            throw std::invalid_argument(std::format("Modalità filtro '{}' non supportata.", mode_));
    }

    static Shape static_shape_inference([[maybe_unused]] const std::vector<Shape>& s, [[maybe_unused]] const OpParams& P) {
        return detail::unary_shape(s, kName);
    }

    const TensorPtr& forward() override {
        [[maybe_unused]] auto& b = this->b();
        [[maybe_unused]] auto x = [this](std::size_t i) -> const A& { return this->data_of(i); };
        [[maybe_unused]] auto sig = [this](const A& v) { return this->safe_sigmoid(v); };
        [[maybe_unused]] auto sp = [this](const A& v) { return this->safe_softplus(v); };
        [[maybe_unused]] auto& out_t = *this->output_;
        const A& xv = x(0);
        A c = b.full_like(xv, constant_);
        if (mode_ == ">") out_t.set_data(b.gt(xv, c));
        else if (mode_ == ">=") out_t.set_data(b.ge(xv, c));
        else if (mode_ == "<") out_t.set_data(b.lt(xv, c));
        else if (mode_ == "<=") out_t.set_data(b.le(xv, c));
        else if (mode_ == "=") out_t.set_data(b.eq(xv, c));
        else out_t.set_data(b.ne(xv, c));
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
        if (X.requires_grad) {
            A centered = b.divs(b.subs(val(0), constant_), temperature_);
            A s = sig(centered);                                         // clipped to [-15, 15] like Python
            A surrogate = b.divs(b.mul(s, b.rsubs(1.0, s)), temperature_);
            if (mode_ == "<" || mode_ == "<=") surrogate = b.neg(surrogate);  // inverted direction -> inverted sign
            acc(X, b.mul(up, surrogate));
        }
    }

private:
    std::string mode_;
    double constant_;
    double temperature_;
};

inline const AutoRegisterOp<FilterOp> auto_register_filter{};

}  // namespace logds::AGREE
