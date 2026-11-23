// AbsOp.hpp - Abs: Unary element-wise cell operator (Python UnaryCellOp family). |x|; derivative sign(x) with sign(0) = +1 (as in Python).
#pragma once
#include "logds/AGREE/computation_graph/components/nodes/op_node.hpp"

namespace logds::AGREE {

/**
 * Unary element-wise cell operator (Python UnaryCellOp family). |x|; derivative sign(x) with sign(0) = +1 (as in Python).
 */
template <class A>
class AbsOp final : public OpCRTP<AbsOp<A>, A> {
public:
    static constexpr std::string_view kName = "Abs";
    static inline const OpParams kDefaults{};
    using Base = OpCRTP<AbsOp<A>, A>;
    using typename Base::BackendPtr;
    using typename Base::TensorPtr;

    AbsOp(std::string name, std::vector<TensorPtr> inputs, BackendPtr backend, const OpParams& p = {})
        : Base(std::move(name), std::move(inputs), std::move(backend), p) {
    }

    static Shape static_shape_inference([[maybe_unused]] const std::vector<Shape>& s, [[maybe_unused]] const OpParams& P) {
        return detail::unary_shape(s, kName);
    }

    bool zero_preserving() const override { return true; }
    A map_values(const A& v) const override { auto& b = this->b(); return b.where(b.ges(v, 0.0), v, b.neg(v)); }
    A map_grad(const A& x, const A& up) const override { auto& b = this->b(); return b.mul(up, b.sign_pm(x)); }

    const TensorPtr& forward() override {
        [[maybe_unused]] auto& b = this->b();
        [[maybe_unused]] auto x = [this](std::size_t i) -> const A& { return this->data_of(i); };
        [[maybe_unused]] auto sig = [this](const A& v) { return this->safe_sigmoid(v); };
        [[maybe_unused]] auto sp = [this](const A& v) { return this->safe_softplus(v); };
        [[maybe_unused]] auto& out_t = *this->output_;
        if (this->sparse_map_forward()) return this->output_;
        out_t.set_data(b.where(b.ges(x(0), 0.0), x(0), b.neg(x(0))));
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
        if (in[0]->requires_grad) acc(*in[0], b.mul(up, b.sign_pm(val(0))));
    }
};

inline const AutoRegisterOp<AbsOp> auto_register_abs{};

}  // namespace logds::AGREE
