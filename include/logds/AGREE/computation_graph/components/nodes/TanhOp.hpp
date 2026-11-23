// TanhOp.hpp - Tanh: Unary element-wise cell operator (Python UnaryCellOp family). tanh(x) = (e^{2x}-1)/(e^{2x}+1) with 2x clipped to [-15, 15] (KEPT: anti-overflow).
#pragma once
#include "logds/AGREE/computation_graph/components/nodes/op_node.hpp"

namespace logds::AGREE {

/**
 * Unary element-wise cell operator (Python UnaryCellOp family). tanh(x) = (e^{2x}-1)/(e^{2x}+1) with 2x clipped to [-15, 15] (KEPT: anti-overflow).
 */
template <class A>
class TanhOp final : public OpCRTP<TanhOp<A>, A> {
public:
    static constexpr std::string_view kName = "Tanh";
    static inline const OpParams kDefaults{};
    using Base = OpCRTP<TanhOp<A>, A>;
    using typename Base::BackendPtr;
    using typename Base::TensorPtr;

    TanhOp(std::string name, std::vector<TensorPtr> inputs, BackendPtr backend, const OpParams& p = {})
        : Base(std::move(name), std::move(inputs), std::move(backend), p) {
    }

    static Shape static_shape_inference([[maybe_unused]] const std::vector<Shape>& s, [[maybe_unused]] const OpParams& P) {
        return detail::unary_shape(s, kName);
    }

    bool zero_preserving() const override { return true; }
    A map_values(const A& v) const override { return this->b().act_tanh(v); }
    A map_grad(const A& x, const A& up) const override { auto& b = this->b(); return b.act_tanh_grad(b.act_tanh(x), up); }

    const TensorPtr& forward() override {
        [[maybe_unused]] auto& b = this->b();
        [[maybe_unused]] auto x = [this](std::size_t i) -> const A& { return this->data_of(i); };
        [[maybe_unused]] auto sig = [this](const A& v) { return this->safe_sigmoid(v); };
        [[maybe_unused]] auto sp = [this](const A& v) { return this->safe_softplus(v); };
        [[maybe_unused]] auto& out_t = *this->output_;
        if (this->sparse_map_forward()) return this->output_;
        if (b.inplace()) b.act_tanh_into(out_t.emit(), x(0));  // JIT: persistent output, no allocation
        else out_t.set_data(b.act_tanh(x(0)));
        return this->output_;
    }

    bool forward_fused_bias(A& pre, const A& bias) override {
        auto& b = this->b();
        return b.inplace() && b.act_bias_into(1, this->output_->emit(), pre, bias, nullptr);
    }

    void backward([[maybe_unused]] const A& up) override {
        [[maybe_unused]] auto& b = this->b();
        [[maybe_unused]] auto& in = this->inputs_;
        [[maybe_unused]] auto val = [&](std::size_t i) -> const A& { return value_of(*in[i], "input"); };
        [[maybe_unused]] auto yv = [this]() -> const A& { return value_of(*this->output_, "output"); };
        [[maybe_unused]] auto acc = [this](Tensor<A>& t, const A& g) { this->accumulate_grad(t, g); };
        [[maybe_unused]] auto sig = [this](const A& v) { return this->safe_sigmoid(v); };
        [[maybe_unused]] auto spd = [this](const A& v) { return this->safe_softplus_derivative(v); };
        if (in[0]->requires_grad) {
            if (b.inplace()) {  // JIT: grad += clip(up * (1 - y^2)) in one pass, no temporary
                bool ow = false;
                if (b.shape(up) == b.shape(yv()))
                    if (A* g = this->grad_buffer_like(*in[0], yv(), ow)) {
                        b.act_tanh_grad_acc_(*g, yv(), up, this->clip_.contribution, ow);
                        return;
                    }
            }
            acc(*in[0], b.act_tanh_grad(yv(), up));
        }
    }
};

inline const AutoRegisterOp<TanhOp> auto_register_tanh{};

}  // namespace logds::AGREE
