// WhereOp.hpp - Where: Conditional selection where(cond, if_true, if_false). The gradient reaches BOTH branches and, on purpose,
#pragma once
#include "logds/AGREE/computation_graph/components/nodes/op_node.hpp"

namespace logds::AGREE {

/**
 * Conditional selection where(cond, if_true, if_false). The gradient reaches BOTH branches and, on purpose,
 * the condition itself (proportional to the difference of the branches), so the layer that produced the boolean
 * decision still receives a learning signal. Kept exactly as in Python.
 */
template <class A>
class WhereOp final : public OpCRTP<WhereOp<A>, A> {
public:
    static constexpr std::string_view kName = "Where";
    static inline const OpParams kDefaults{};
    using Base = OpCRTP<WhereOp<A>, A>;
    using typename Base::BackendPtr;
    using typename Base::TensorPtr;

    WhereOp(std::string name, std::vector<TensorPtr> inputs, BackendPtr backend, const OpParams& p = {})
        : Base(std::move(name), std::move(inputs), std::move(backend), p) {
    }

    static Shape static_shape_inference([[maybe_unused]] const std::vector<Shape>& s, [[maybe_unused]] const OpParams& P) {
        detail::require_arity(s, 3, "Where");
        return s[1];  // geometry of the value branches
    }

    const TensorPtr& forward() override {
        [[maybe_unused]] auto& b = this->b();
        [[maybe_unused]] auto x = [this](std::size_t i) -> const A& { return this->data_of(i); };
        [[maybe_unused]] auto sig = [this](const A& v) { return this->safe_sigmoid(v); };
        [[maybe_unused]] auto sp = [this](const A& v) { return this->safe_softplus(v); };
        [[maybe_unused]] auto& out = this->output_->data;
        out = b.where(x(0), x(1), x(2));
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
        auto &cond = *in[0], &t_true = *in[1], &t_false = *in[2];
        A mask_true = b.where(val(0), 1.0, 0.0);
        A mask_false = b.where(val(0), 0.0, 1.0);
        if (t_true.requires_grad) acc(t_true, b.mul(up, mask_true));
        if (t_false.requires_grad) acc(t_false, b.mul(up, mask_false));
        if (cond.requires_grad) acc(cond, b.mul(up, b.sub(val(1), val(2))));
    }
};

inline const AutoRegisterOp<WhereOp> auto_register_where{};

}  // namespace logds::AGREE
