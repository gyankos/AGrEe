// GoedelOrOp.hpp - GoedelOr: Goedel t-conorm OR, f(x, y) = max(x, y): the gradient goes to the larger operand.
#pragma once
#include "logds/AGREE/computation_graph/components/nodes/op_node.hpp"

namespace logds::AGREE {

/**
 * Goedel t-conorm OR, f(x, y) = max(x, y): the gradient goes to the larger operand.
 */
template <class A>
class GoedelOrOp final : public OpCRTP<GoedelOrOp<A>, A> {
public:
    static constexpr std::string_view kName = "GoedelOr";
    static inline const OpParams kDefaults{};
    using Base = OpCRTP<GoedelOrOp<A>, A>;
    using typename Base::BackendPtr;
    using typename Base::TensorPtr;

    GoedelOrOp(std::string name, std::vector<TensorPtr> inputs, BackendPtr backend, const OpParams& p = {})
        : Base(std::move(name), std::move(inputs), std::move(backend), p) {
    }

    static Shape static_shape_inference([[maybe_unused]] const std::vector<Shape>& s, [[maybe_unused]] const OpParams& P) {
        return s.at(0);
    }

    int merge_kind() const override { return 2; }
    bool backward_accepts_coo() const override { return std::is_same_v<A, NdVec> && this->inputs_.size() == 2; }
    void backward_coo([[maybe_unused]] const coo::Coo& up) override { this->binary_backward_coo(up); }
    A map_grad2(std::size_t i, const A& x0, const A& x1, const A& up) const override { auto& b = this->b(); A m = b.ge(x0, x1); return b.mul(up, i == 0 ? m : b.rsubs(1.0, m)); }
    A combine(const A& a, const A& c) const override { auto& b = this->b(); return b.where(b.ge(a, c), a, c); }

    const TensorPtr& forward() override {
        [[maybe_unused]] auto& b = this->b();
        [[maybe_unused]] auto x = [this](std::size_t i) -> const A& { return this->data_of(i); };
        [[maybe_unused]] auto sig = [this](const A& v) { return this->safe_sigmoid(v); };
        [[maybe_unused]] auto sp = [this](const A& v) { return this->safe_softplus(v); };
        [[maybe_unused]] auto& out_t = *this->output_;
        if (this->sparse_merge_forward()) return this->output_;
        out_t.set_data(b.where(b.ge(x(0), x(1)), x(0), x(1)));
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
        A mask_x = b.ge(val(0), val(1));
        if (in[0]->requires_grad) acc(*in[0], b.mul(up, mask_x));
        if (in[1]->requires_grad) acc(*in[1], b.mul(up, b.rsubs(1.0, mask_x)));
    }
};

inline const AutoRegisterOp<GoedelOrOp> auto_register_goedelor{};

}  // namespace logds::AGREE
