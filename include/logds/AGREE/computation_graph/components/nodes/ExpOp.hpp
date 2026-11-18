// ExpOp.hpp - Exp: Unary element-wise cell operator (Python UnaryCellOp family). exp(x) with the input clipped to [-15, 15] (KEPT: anti-overflow). The backward uses the
#pragma once
#include "logds/AGREE/computation_graph/components/nodes/op_node.hpp"

namespace logds::AGREE {

/**
 * Unary element-wise cell operator (Python UnaryCellOp family). exp(x) with the input clipped to [-15, 15] (KEPT: anti-overflow). The backward uses the
 * output, i.e. it deliberately does not mask the clipped region, so the gradient never vanishes there.
 */
template <class A>
class ExpOp final : public OpCRTP<ExpOp<A>, A> {
public:
    static constexpr std::string_view kName = "Exp";
    static inline const OpParams kDefaults{};
    using Base = OpCRTP<ExpOp<A>, A>;
    using typename Base::BackendPtr;
    using typename Base::TensorPtr;

    ExpOp(std::string name, std::vector<TensorPtr> inputs, BackendPtr backend, const OpParams& p = {})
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
        [[maybe_unused]] auto& out_t = *this->output_;
        if (b.inplace() && b.supports_unary()) { b.unary_into(unary_kind::exp_clipped, out_t.emit(), x(0), 0.0, nullptr); return this->output_; }
        out_t.set_data(b.exp(b.clip(x(0), -15.0, 15.0)));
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
        if (in[0]->requires_grad && this->unary_backward_fast(unary_kind::exp_clipped, *in[0], up, &yv(), nullptr, 0.0)) return;
        if (in[0]->requires_grad) acc(*in[0], b.mul(up, yv()));
    }
};

inline const AutoRegisterOp<ExpOp> auto_register_exp{};

}  // namespace logds::AGREE
