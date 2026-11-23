// GELUOp.hpp - GELU: GELU, tanh approximation.
#pragma once
#include "logds/AGREE/computation_graph/components/nodes/op_node.hpp"

namespace logds::AGREE {

/**
 * GELU, tanh approximation.
 * DISCREPANCY[P8] (applied): Python used the 6-digit truncation 0.797884 of sqrt(2/pi) = 0.7978845608 (forward and
 * backward alike, so they were consistent with each other); the exact constant is used now, in float precision.
 * Effect: ~6e-7 relative change of the activation argument, i.e. differences around 1e-7 in the outputs.
 */
template <class A>
class GELUOp final : public OpCRTP<GELUOp<A>, A> {
public:
    static constexpr std::string_view kName = "GELU";
    static inline const OpParams kDefaults{};
    using Base = OpCRTP<GELUOp<A>, A>;
    using typename Base::BackendPtr;
    using typename Base::TensorPtr;

    GELUOp(std::string name, std::vector<TensorPtr> inputs, BackendPtr backend, const OpParams& p = {})
        : Base(std::move(name), std::move(inputs), std::move(backend), p) {
    }

    static Shape static_shape_inference([[maybe_unused]] const std::vector<Shape>& s, [[maybe_unused]] const OpParams& P) {
        return detail::unary_shape(s, kName);
    }

    bool zero_preserving() const override { return true; }
    A map_values(const A& v) const override { A t; return this->b().act_gelu(v, t); }
    A map_grad(const A& x, const A& up) const override { auto& b = this->b(); A t; (void)b.act_gelu(x, t); return b.act_gelu_grad(x, t, up); }

    const TensorPtr& forward() override {
        [[maybe_unused]] auto& b = this->b();
        [[maybe_unused]] auto x = [this](std::size_t i) -> const A& { return this->data_of(i); };
        [[maybe_unused]] auto sig = [this](const A& v) { return this->safe_sigmoid(v); };
        [[maybe_unused]] auto sp = [this](const A& v) { return this->safe_softplus(v); };
        [[maybe_unused]] auto& out_t = *this->output_;
        if (this->sparse_map_forward()) { stale_ = true; return this->output_; }
        stale_ = false;
        const A& xv = x(0);
        if (b.inplace()) {  // JIT: persistent output and tanh buffers, no allocation
            b.act_gelu_into(out_t.emit(), xv, tanh_out_);
            return this->output_;
        }
        A t;
        out_t.set_data(b.act_gelu(xv, t));
        tanh_out_ = std::move(t);
        return this->output_;
    }

    bool forward_fused_bias(A& pre, const A& bias) override {
        auto& b = this->b();
        return b.inplace() && b.act_bias_into(2, this->output_->emit(), pre, bias, &tanh_out_);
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
        const A& xv = val(0);
        if (stale_) { A t; (void)b.act_gelu(xv, t); tanh_out_ = std::move(t); stale_ = false; }   // the forward was sparse: the cached tanh was not computed
        if (b.inplace()) {  // JIT: grad += clip(up * gelu'(x)) in one pass, no temporary
            bool ow = false;
            if (b.shape(up) == b.shape(xv))
                if (A* g = this->grad_buffer_like(*in[0], xv, ow)) {
                    b.act_gelu_grad_acc_(*g, xv, tanh_out_, up, this->clip_.contribution, ow);
                    return;
                }
        }
        acc(*in[0], b.act_gelu_grad(xv, tanh_out_, up));
    }

private:
    A tanh_out_;
    bool stale_ = false;
};

inline const AutoRegisterOp<GELUOp> auto_register_gelu{};

}  // namespace logds::AGREE
