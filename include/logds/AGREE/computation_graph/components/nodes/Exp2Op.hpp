// Exp2Op.hpp - Exp2: Unary element-wise cell operator (Python UnaryCellOp family). 2^x = exp(x ln 2); derivative 2^x ln 2.
#pragma once
#include "logds/AGREE/computation_graph/components/nodes/op_node.hpp"

namespace logds::AGREE {

/**
 * Unary element-wise cell operator (Python UnaryCellOp family). 2^x = exp(x ln 2); derivative 2^x ln 2.
 */
template <class A>
class Exp2Op final : public OpCRTP<Exp2Op<A>, A> {
public:
    static constexpr std::string_view kName = "Exp2";
    static inline const OpParams kDefaults{};
    using Base = OpCRTP<Exp2Op<A>, A>;
    using typename Base::BackendPtr;
    using typename Base::TensorPtr;

    Exp2Op(std::string name, std::vector<TensorPtr> inputs, BackendPtr backend, const OpParams& p = {})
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
        out = b.exp(b.muls(x(0), std::log(2.0)));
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
        if (in[0]->requires_grad) acc(*in[0], b.muls(b.mul(up, yv()), std::log(2.0)));
    }
};

inline const AutoRegisterOp<Exp2Op> auto_register_exp2{};

}  // namespace logds::AGREE
