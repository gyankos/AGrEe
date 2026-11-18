// SigmoidOp.hpp - Sigmoid: Element-wise sigmoid with the input clipped to [-15, 15] (anti-overflow).
#pragma once
#include "logds/AGREE/computation_graph/components/nodes/op_node.hpp"

namespace logds::AGREE {

/**
 * Element-wise sigmoid with the input clipped to [-15, 15] (anti-overflow).
 */
template <class A>
class SigmoidOp final : public OpCRTP<SigmoidOp<A>, A> {
public:
    static constexpr std::string_view kName = "Sigmoid";
    static inline const OpParams kDefaults{
        {"eps", 1e-4},
    };
    using Base = OpCRTP<SigmoidOp<A>, A>;
    using typename Base::BackendPtr;
    using typename Base::TensorPtr;

    SigmoidOp(std::string name, std::vector<TensorPtr> inputs, BackendPtr backend, const OpParams& p = {})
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
        if (b.inplace()) b.act_sigmoid_into(out_t.emit(), x(0));  // JIT: persistent output, no allocation
        else out_t.set_data(sig(x(0)));
        return this->output_;
    }

    bool forward_fused_bias(A& pre, const A& bias) override {
        auto& b = this->b();
        return b.inplace() && b.act_bias_into(0, this->output_->emit(), pre, bias, nullptr);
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
            if (b.inplace()) {  // JIT: grad += clip(up * y * (1 - y)) in one pass, no temporary
                bool ow = false;
                if (b.shape(up) == b.shape(yv()))
                    if (A* g = this->grad_buffer_like(X, yv(), ow)) {
                        b.act_sigmoid_grad_acc_(*g, yv(), up, this->clip_.contribution, ow);
                        return;
                    }
            }
            acc(X, b.act_sigmoid_grad(yv(), up));
        }
    }
};

inline const AutoRegisterOp<SigmoidOp> auto_register_sigmoid{};

}  // namespace logds::AGREE
