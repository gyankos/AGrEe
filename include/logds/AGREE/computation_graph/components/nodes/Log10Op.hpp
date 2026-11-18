// Log10Op.hpp - Log10: Unary element-wise cell operator (Python UnaryCellOp family). Base-10 logarithm. Input clipped to [1e-6, 1e12] in forward (KEPT: anti-NaN).
#pragma once
#include "logds/AGREE/computation_graph/components/nodes/op_node.hpp"

namespace logds::AGREE {

/**
 * Unary element-wise cell operator (Python UnaryCellOp family). Base-10 logarithm. Input clipped to [1e-6, 1e12] in forward (KEPT: anti-NaN).
 * DISCREPANCY[P1] (applied): Python's backward divided by X with only exact zeros replaced by 1e-6, while the
 * forward clips X to [1e-6, 1e12]. For X < 1e-6 (negative X included) the Python gradient 1/X disagreed with the
 * forward function (negative X even flipped its sign, and tiny X gave gradients up to 1e12 that only the downstream
 * clipping hid). The backward now divides by the SAME clipped value the forward used, so the gradient is bounded by
 * 1e6 and always positive. The clipping/stabilisation policy downstream is untouched.
 */
template <class A>
class Log10Op final : public OpCRTP<Log10Op<A>, A> {
public:
    static constexpr std::string_view kName = "Log10";
    static inline const OpParams kDefaults{};
    using Base = OpCRTP<Log10Op<A>, A>;
    using typename Base::BackendPtr;
    using typename Base::TensorPtr;

    Log10Op(std::string name, std::vector<TensorPtr> inputs, BackendPtr backend, const OpParams& p = {})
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
        out = b.divs(b.log(b.clip(x(0), 1e-6, 1e12)), std::log(10.0));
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
        if (in[0]->requires_grad) {
            A denom = b.muls(b.clip(val(0), 1e-6, 1e12), std::log(10.0));
            acc(*in[0], b.div(up, denom));
        }
    }
};

inline const AutoRegisterOp<Log10Op> auto_register_log10{};

}  // namespace logds::AGREE
