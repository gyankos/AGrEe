// SqrtOp.hpp - Sqrt: Unary element-wise cell operator (Python UnaryCellOp family). sqrt(x) with the input clipped to [1e-6, 1e12] (KEPT: anti-NaN); the derivative denominator is protected from 0.
#pragma once
#include "logds/AGREE/computation_graph/components/nodes/op_node.hpp"

namespace logds::AGREE {

/**
 * Unary element-wise cell operator (Python UnaryCellOp family). sqrt(x) with the input clipped to [1e-6, 1e12] (KEPT: anti-NaN); the derivative denominator is protected from 0.
 */
template <class A>
class SqrtOp final : public OpCRTP<SqrtOp<A>, A> {
public:
    static constexpr std::string_view kName = "Sqrt";
    static inline const OpParams kDefaults{};
    using Base = OpCRTP<SqrtOp<A>, A>;
    using typename Base::BackendPtr;
    using typename Base::TensorPtr;

    SqrtOp(std::string name, std::vector<TensorPtr> inputs, BackendPtr backend, const OpParams& p = {})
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
        out = b.sqrt(b.clip(x(0), 1e-6, 1e12));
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
        if (in[0]->requires_grad) {
            A safe_sqrt = b.where(b.eq(yv(), b.zeros_like(yv())), 1e-6, yv());
            acc(*in[0], b.div(up, b.muls(safe_sqrt, 2.0)));
        }
    }
};

inline const AutoRegisterOp<SqrtOp> auto_register_sqrt{};

}  // namespace logds::AGREE
