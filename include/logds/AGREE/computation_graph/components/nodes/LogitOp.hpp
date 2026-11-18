// LogitOp.hpp - Logit: Unary element-wise cell operator (Python UnaryCellOp family). Safe logit (inverse sigmoid): log(p/(1-p)) with p clipped to [1e-5, 1-1e-5];
#pragma once
#include "logds/AGREE/computation_graph/components/nodes/op_node.hpp"

namespace logds::AGREE {

/**
 * Unary element-wise cell operator (Python UnaryCellOp family). Safe logit (inverse sigmoid): log(p/(1-p)) with p clipped to [1e-5, 1-1e-5];
 * the derivative denominator x(1-x) is floored at 1e-5 (KEPT: avoids infinities).
 */
template <class A>
class LogitOp final : public OpCRTP<LogitOp<A>, A> {
public:
    static constexpr std::string_view kName = "Logit";
    static inline const OpParams kDefaults{};
    using Base = OpCRTP<LogitOp<A>, A>;
    using typename Base::BackendPtr;
    using typename Base::TensorPtr;

    LogitOp(std::string name, std::vector<TensorPtr> inputs, BackendPtr backend, const OpParams& p = {})
        : Base(std::move(name), std::move(inputs), std::move(backend), p) {
    }

    static Shape static_shape_inference([[maybe_unused]] const std::vector<Shape>& s, [[maybe_unused]] const OpParams& P) {
        return detail::unary_shape(s, kName);
    }

    const TensorPtr& forward() override {
        [[maybe_unused]] auto& b = this->b();
        [[maybe_unused]] auto x = [this](std::size_t i) -> const A& { return this->data_of(i); };
        [[maybe_unused]] auto sig = [this](const A& v) { return this->safe_sigmoid(v); };
        [[maybe_unused]] auto sp = [this](const A& v) { return this->safe_softplus(v); };
        [[maybe_unused]] auto& out = this->output_->data;
        A p_safe = b.clip(x(0), 1e-5, 1.0 - 1e-5);
        out = b.log(b.div(p_safe, b.rsubs(1.0, p_safe)));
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
        auto& X = *in[0];
        if (X.requires_grad) {
            A denom = b.mul(val(0), b.rsubs(1.0, val(0)));
            A denom_safe = b.where(b.lts(denom, 1e-5), 1e-5, denom);
            acc(X, b.div(up, denom_safe));
        }
    }
};

inline const AutoRegisterOp<LogitOp> auto_register_logit{};

}  // namespace logds::AGREE
