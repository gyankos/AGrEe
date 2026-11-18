// LukasiewiczAndLogitOp.hpp - LukasiewiczAnd: Lukasiewicz conjunction in logit space: softplus(sigmoid(x)+sigmoid(y)-1), mapped back through a safe logit.
#pragma once
#include "logds/AGREE/computation_graph/components/nodes/op_node.hpp"

namespace logds::AGREE {

/**
 * Lukasiewicz conjunction in logit space: softplus(sigmoid(x)+sigmoid(y)-1), mapped back through a safe logit.
 * KEPT (stabilisers, as in Python): sigmoid inputs clipped to [-15,15]; p_and clipped to [1e-4, 1-1e-4]; the
 * denominator p(1-p) is floored at 1e-4; the softplus gate keeps a non-zero slope where the hard clip would vanish.
 */
template <class A>
class LukasiewiczAndLogitOp final : public OpCRTP<LukasiewiczAndLogitOp<A>, A> {
public:
    static constexpr std::string_view kName = "LukasiewiczAnd";
    static inline const OpParams kDefaults{
        {"eps", 1e-4},
    };
    using Base = OpCRTP<LukasiewiczAndLogitOp<A>, A>;
    using typename Base::BackendPtr;
    using typename Base::TensorPtr;

    LukasiewiczAndLogitOp(std::string name, std::vector<TensorPtr> inputs, BackendPtr backend, const OpParams& p = {})
        : Base(std::move(name), std::move(inputs), std::move(backend), p) {
    }

    static Shape static_shape_inference([[maybe_unused]] const std::vector<Shape>& s, [[maybe_unused]] const OpParams& P) {
        detail::require_arity(s, 2, "LukasiewiczAnd");
        detail::require_same_shape(s, "Gli input logici AND devono avere identica forma element-wise.");
        return s[0];
    }

    const TensorPtr& forward() override {
        [[maybe_unused]] auto& b = this->b();
        [[maybe_unused]] auto x = [this](std::size_t i) -> const A& { return this->data_of(i); };
        [[maybe_unused]] auto sig = [this](const A& v) { return this->safe_sigmoid(v); };
        [[maybe_unused]] auto sp = [this](const A& v) { return this->safe_softplus(v); };
        [[maybe_unused]] auto& out_t = *this->output_;
        A p_x = sig(x(0));
        A p_y = sig(x(1));
        net_input_ = b.subs(b.add(p_x, p_y), 1.0);
        p_and_ = sp(net_input_); fwd_ = true;
        A p_safe = b.clip(p_and_, 1e-4, 1.0 - 1e-4);
        out_t.set_data(b.log(b.div(p_safe, b.rsubs(1.0, p_safe))));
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
        if (!fwd_) throw std::runtime_error("LukasiewiczAnd: backward invocato prima del forward");
        auto &X = *in[0], &Y = *in[1];
        A p_x = sig(val(0));
        A p_y = sig(val(1));
        A pq = b.mul(p_and_, b.rsubs(1.0, p_and_));
        A denom = b.where(b.lts(pq, 1e-4), 1e-4, pq);
        A gate = spd(net_input_);
        auto jac = [&](const A& p) { return b.div(b.mul(b.mul(p, b.rsubs(1.0, p)), gate), denom); };
        if (X.requires_grad) acc(X, b.mul(up, jac(p_x)));
        if (Y.requires_grad) acc(Y, b.mul(up, jac(p_y)));
    }

private:
    A net_input_, p_and_; bool fwd_ = false;
};

inline const AutoRegisterOp<LukasiewiczAndLogitOp> auto_register_lukasiewiczand{};

}  // namespace logds::AGREE
