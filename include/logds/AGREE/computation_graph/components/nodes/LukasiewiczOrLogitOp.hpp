// LukasiewiczOrLogitOp.hpp - LukasiewiczOr: N-ary soft Lukasiewicz disjunction in logit space: p_or = 1 - softplus(1 - sum_i sigmoid(x_i)).
#pragma once
#include "logds/AGREE/computation_graph/components/nodes/op_node.hpp"

namespace logds::AGREE {

/**
 * N-ary soft Lukasiewicz disjunction in logit space: p_or = 1 - softplus(1 - sum_i sigmoid(x_i)).
 * DISCREPANCY[D35]: Python only compared the first two input shapes although forward() sums any number of
 * inputs; here every input must share the shape of the first one (and at least two are required).
 */
template <class A>
class LukasiewiczOrLogitOp final : public OpCRTP<LukasiewiczOrLogitOp<A>, A> {
public:
    static constexpr std::string_view kName = "LukasiewiczOr";
    static inline const OpParams kDefaults{
        {"eps", 1e-4},
    };
    using Base = OpCRTP<LukasiewiczOrLogitOp<A>, A>;
    using typename Base::BackendPtr;
    using typename Base::TensorPtr;

    LukasiewiczOrLogitOp(std::string name, std::vector<TensorPtr> inputs, BackendPtr backend, const OpParams& p = {})
        : Base(std::move(name), std::move(inputs), std::move(backend), p),
          eps_(this->params_.get_double("eps", 1e-4)) {
    }

    static Shape static_shape_inference([[maybe_unused]] const std::vector<Shape>& s, [[maybe_unused]] const OpParams& P) {
        if (s.size() < 2) throw ShapeValidationError("LukasiewiczOr richiede almeno 2 input.");
        detail::require_same_shape(s, "Gli input logici OR devono avere identica forma element-wise.");
        return s[0];
    }

    const TensorPtr& forward() override {
        [[maybe_unused]] auto& b = this->b();
        [[maybe_unused]] auto x = [this](std::size_t i) -> const A& { return this->data_of(i); };
        [[maybe_unused]] auto sig = [this](const A& v) { return this->safe_sigmoid(v); };
        [[maybe_unused]] auto sp = [this](const A& v) { return this->safe_softplus(v); };
        [[maybe_unused]] auto& out_t = *this->output_;
        fuzzy_.clear();
        for (std::size_t i = 0; i < this->inputs_.size(); ++i) fuzzy_.push_back(sig(x(i)));
        A sum_fuzzy = fuzzy_[0];
        for (std::size_t i = 1; i < fuzzy_.size(); ++i) sum_fuzzy = b.add(sum_fuzzy, fuzzy_[i]);
        net_input_ = b.rsubs(1.0, sum_fuzzy);                // soft-OR: 1 - softplus(1 - sum)
        p_or_ = b.rsubs(1.0, sp(net_input_)); fwd_ = true;
        A p_safe = b.clip(p_or_, eps_, 1.0 - eps_);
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
        if (!fwd_) throw std::runtime_error("LukasiewiczOr: backward invocato prima del forward");
        A pq = b.mul(p_or_, b.rsubs(1.0, p_or_));
        A denom = b.where(b.lts(pq, eps_), eps_, pq);
        A gate = spd(net_input_);
        for (std::size_t i = 0; i < in.size(); ++i) {
            if (!in[i]->requires_grad) continue;
            const A& p_i = fuzzy_[i];
            A jac = b.div(b.mul(b.mul(p_i, b.rsubs(1.0, p_i)), gate), denom);
            acc(*in[i], b.mul(up, jac));
        }
    }

private:
    double eps_;
    std::vector<A> fuzzy_;
    A net_input_, p_or_; bool fwd_ = false;
};

inline const AutoRegisterOp<LukasiewiczOrLogitOp> auto_register_lukasiewiczor{};

}  // namespace logds::AGREE
