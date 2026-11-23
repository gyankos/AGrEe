// SquareOp.hpp - Square: Unary element-wise cell operator (Python UnaryCellOp family). x^2; derivative 2x.
#pragma once
#include "logds/AGREE/computation_graph/components/nodes/op_node.hpp"

namespace logds::AGREE {

/**
 * Unary element-wise cell operator (Python UnaryCellOp family). x^2; derivative 2x.
 */
template <class A>
class SquareOp final : public OpCRTP<SquareOp<A>, A> {
public:
    static constexpr std::string_view kName = "Square";
    static inline const OpParams kDefaults{};
    using Base = OpCRTP<SquareOp<A>, A>;
    using typename Base::BackendPtr;
    using typename Base::TensorPtr;

    SquareOp(std::string name, std::vector<TensorPtr> inputs, BackendPtr backend, const OpParams& p = {})
        : Base(std::move(name), std::move(inputs), std::move(backend), p) {
    }

    static Shape static_shape_inference([[maybe_unused]] const std::vector<Shape>& s, [[maybe_unused]] const OpParams& P) {
        return detail::unary_shape(s, kName);
    }

    bool zero_preserving() const override { return true; }
    A map_values(const A& v) const override { return this->b().square(v); }
    A map_grad(const A& x, const A& up) const override { auto& b = this->b(); return b.mul(up, b.muls(x, 2.0)); }

    const TensorPtr& forward() override {
        [[maybe_unused]] auto& b = this->b();
        [[maybe_unused]] auto x = [this](std::size_t i) -> const A& { return this->data_of(i); };
        [[maybe_unused]] auto sig = [this](const A& v) { return this->safe_sigmoid(v); };
        [[maybe_unused]] auto sp = [this](const A& v) { return this->safe_softplus(v); };
        [[maybe_unused]] auto& out_t = *this->output_;
        if (this->sparse_map_forward()) return this->output_;
        if (b.inplace() && b.supports_unary()) { b.unary_into(unary_kind::square, out_t.emit(), x(0), 0.0, nullptr); return this->output_; }
        out_t.set_data(b.square(x(0)));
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
        if (in[0]->requires_grad && this->unary_backward_fast(unary_kind::square, *in[0], up, nullptr, nullptr, 0.0)) return;
        if (in[0]->requires_grad) acc(*in[0], b.mul(up, b.muls(val(0), 2.0)));
    }
};

inline const AutoRegisterOp<SquareOp> auto_register_square{};

}  // namespace logds::AGREE
