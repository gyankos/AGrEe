// SoftmaxOp.hpp - Softmax: Numerically stable softmax along `axis` (max-shift + 1e-12 in the denominator, KEPT).
#pragma once
#include "logds/AGREE/computation_graph/components/nodes/op_node.hpp"

namespace logds::AGREE {

/**
 * Numerically stable softmax along `axis` (max-shift + 1e-12 in the denominator, KEPT).
 */
template <class A>
class SoftmaxOp final : public OpCRTP<SoftmaxOp<A>, A> {
public:
    static constexpr std::string_view kName = "Softmax";
    static inline const OpParams kDefaults{
        {"axis", -1},
    };
    using Base = OpCRTP<SoftmaxOp<A>, A>;
    using typename Base::BackendPtr;
    using typename Base::TensorPtr;

    SoftmaxOp(std::string name, std::vector<TensorPtr> inputs, BackendPtr backend, const OpParams& p = {})
        : Base(std::move(name), std::move(inputs), std::move(backend), p),
          axis_(this->params_.get_int("axis", -1)) {
    }

    static Shape static_shape_inference([[maybe_unused]] const std::vector<Shape>& s, [[maybe_unused]] const OpParams& P) {
        auto out = detail::unary_shape(s, kName);
        detail::axis_of(P.get_int("axis", -1), out.size(), "Softmax");
        return out;
    }

    const TensorPtr& forward() override {
        [[maybe_unused]] auto& b = this->b();
        [[maybe_unused]] auto x = [this](std::size_t i) -> const A& { return this->data_of(i); };
        [[maybe_unused]] auto sig = [this](const A& v) { return this->safe_sigmoid(v); };
        [[maybe_unused]] auto sp = [this](const A& v) { return this->safe_softplus(v); };
        [[maybe_unused]] auto& out = this->output_->data;
        const int axis = static_cast<int>(axis_);
        A exp_x = b.exp(b.sub(x(0), b.max(x(0), axis, true)));
        out = b.div(exp_x, b.adds(b.sum(exp_x, axis, true), 1e-12));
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
        if (!in[0]->requires_grad) return;
        const int axis = static_cast<int>(axis_);
        const A& s = yv();
        A sum_grad_s = b.sum(b.mul(up, s), axis, true);  // Jacobian-vector product: s * (g - sum(g * s))
        acc(*in[0], b.mul(s, b.sub(up, sum_grad_s)));
    }

private:
    std::int64_t axis_;
};

inline const AutoRegisterOp<SoftmaxOp> auto_register_softmax{};

}  // namespace logds::AGREE
