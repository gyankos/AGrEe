// SiLUOp.hpp - SiLU: SiLU / Swish: x * sigmoid(x) (input of the sigmoid clipped to [-15, 15], KEPT).
#pragma once
#include "logds/AGREE/computation_graph/components/nodes/op_node.hpp"

namespace logds::AGREE {

/**
 * SiLU / Swish: x * sigmoid(x) (input of the sigmoid clipped to [-15, 15], KEPT).
 */
template <class A>
class SiLUOp final : public OpCRTP<SiLUOp<A>, A> {
public:
    static constexpr std::string_view kName = "SiLU";
    static inline const OpParams kDefaults{};
    using Base = OpCRTP<SiLUOp<A>, A>;
    using typename Base::BackendPtr;
    using typename Base::TensorPtr;

    SiLUOp(std::string name, std::vector<TensorPtr> inputs, BackendPtr backend, const OpParams& p = {})
        : Base(std::move(name), std::move(inputs), std::move(backend), p) {
    }

    static Shape static_shape_inference([[maybe_unused]] const std::vector<Shape>& s, [[maybe_unused]] const OpParams& P) {
        return detail::unary_shape(s, kName);
    }

    bool zero_preserving() const override { return true; }
    A map_values(const A& v) const override { auto& b = this->b(); return b.mul(v, this->safe_sigmoid(v)); }
    A map_grad(const A& x, const A& up) const override { auto& b = this->b(); const A s = this->safe_sigmoid(x); return b.mul(up, b.mul(s, b.adds(b.mul(x, b.rsubs(1.0, s)), 1.0))); }

    const TensorPtr& forward() override {
        [[maybe_unused]] auto& b = this->b();
        [[maybe_unused]] auto x = [this](std::size_t i) -> const A& { return this->data_of(i); };
        [[maybe_unused]] auto sig = [this](const A& v) { return this->safe_sigmoid(v); };
        [[maybe_unused]] auto sp = [this](const A& v) { return this->safe_softplus(v); };
        [[maybe_unused]] auto& out_t = *this->output_;
        if (this->sparse_map_forward()) { stale_ = true; return this->output_; }
        stale_ = false;
        if (b.inplace() && b.supports_unary()) { b.unary_into(unary_kind::silu, out_t.emit(), x(0), 0.0, &sig_out_); return this->output_; }
        stale_ = false;
        sig_out_ = sig(x(0));
        out_t.set_data(b.mul(x(0), sig_out_));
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
        if (!in[0]->requires_grad) return;
        if (stale_) { sig_out_ = sig(val(0)); stale_ = false; }   // the forward was sparse: the cached sigmoid was not computed
        if (this->unary_backward_fast(unary_kind::silu, *in[0], up, nullptr, &sig_out_, 0.0)) return;
        // d/dx [x s(x)] = s (1 + x (1 - s))
        A local = b.mul(sig_out_, b.adds(b.mul(val(0), b.rsubs(1.0, sig_out_)), 1.0));
        acc(*in[0], b.mul(up, local));
    }

private:
    A sig_out_;
    bool stale_ = false;
};

inline const AutoRegisterOp<SiLUOp> auto_register_silu{};

}  // namespace logds::AGREE
