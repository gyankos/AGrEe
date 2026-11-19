// LeakyReLUOp.hpp - LeakyReLU: LeakyReLU with a fixed negative slope `alpha`.
#pragma once
#include "logds/AGREE/computation_graph/components/nodes/op_node.hpp"

namespace logds::AGREE {

/**
 * LeakyReLU with a fixed negative slope `alpha`.
 */
template <class A>
class LeakyReLUOp final : public OpCRTP<LeakyReLUOp<A>, A> {
public:
    static constexpr std::string_view kName = "LeakyReLU";
    static inline const OpParams kDefaults{
        {"alpha", 0.01},
    };
    using Base = OpCRTP<LeakyReLUOp<A>, A>;
    using typename Base::BackendPtr;
    using typename Base::TensorPtr;

    LeakyReLUOp(std::string name, std::vector<TensorPtr> inputs, BackendPtr backend, const OpParams& p = {})
        : Base(std::move(name), std::move(inputs), std::move(backend), p),
          alpha_(this->params_.get_double("alpha", 0.01)) {
    }

    static Shape static_shape_inference([[maybe_unused]] const std::vector<Shape>& s, [[maybe_unused]] const OpParams& P) {
        return detail::unary_shape(s, kName);
    }

    bool zero_preserving() const override { return true; }
    A map_values(const A& v) const override { auto& b = this->b(); return b.where(b.gts(v, 0.0), v, b.muls(v, alpha_)); }
    A map_grad(const A& x, const A& up) const override { auto& b = this->b(); return b.mul(up, b.where(b.gts(x, 0.0), 1.0, alpha_)); }

    const TensorPtr& forward() override {
        [[maybe_unused]] auto& b = this->b();
        [[maybe_unused]] auto x = [this](std::size_t i) -> const A& { return this->data_of(i); };
        [[maybe_unused]] auto sig = [this](const A& v) { return this->safe_sigmoid(v); };
        [[maybe_unused]] auto sp = [this](const A& v) { return this->safe_softplus(v); };
        [[maybe_unused]] auto& out_t = *this->output_;
        if (this->sparse_map_forward()) return this->output_;
        if (b.inplace() && b.supports_unary()) { b.unary_into(unary_kind::leaky, out_t.emit(), x(0), alpha_, nullptr); return this->output_; }
        out_t.set_data(b.where(b.gts(x(0), 0.0), x(0), b.muls(x(0), alpha_)));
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
        if (X.requires_grad && this->unary_backward_fast(unary_kind::leaky, X, up, nullptr, nullptr, alpha_)) return;
        if (X.requires_grad) acc(X, b.mul(up, b.where(b.gts(val(0), 0.0), 1.0, alpha_)));
    }

private:
    double alpha_;
};

inline const AutoRegisterOp<LeakyReLUOp> auto_register_leakyrelu{};

}  // namespace logds::AGREE
