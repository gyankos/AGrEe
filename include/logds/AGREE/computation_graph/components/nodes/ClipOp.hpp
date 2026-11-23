// ClipOp.hpp - Clip: Hard squashing of the values into [min_val, max_val]; the gradient passes (1.0) only inside the margins.
#pragma once
#include "logds/AGREE/computation_graph/components/nodes/op_node.hpp"

namespace logds::AGREE {

/**
 * Hard squashing of the values into [min_val, max_val]; the gradient passes (1.0) only inside the margins.
 */
template <class A>
class ClipOp final : public OpCRTP<ClipOp<A>, A> {
public:
    static constexpr std::string_view kName = "Clip";
    static inline const OpParams kDefaults{
        {"min_val", -1.0},
        {"max_val", 1.0},
    };
    using Base = OpCRTP<ClipOp<A>, A>;
    using typename Base::BackendPtr;
    using typename Base::TensorPtr;

    ClipOp(std::string name, std::vector<TensorPtr> inputs, BackendPtr backend, const OpParams& p = {})
        : Base(std::move(name), std::move(inputs), std::move(backend), p),
          min_val_(this->params_.get_double("min_val", -1.0)),
          max_val_(this->params_.get_double("max_val", 1.0)) {
    }

    static Shape static_shape_inference([[maybe_unused]] const std::vector<Shape>& s, [[maybe_unused]] const OpParams& P) {
        return detail::unary_shape(s, kName);
    }

    bool zero_preserving() const override { return min_val_ <= 0.0 && max_val_ >= 0.0; }
    A map_values(const A& v) const override { return this->b().clip(v, min_val_, max_val_); }
    A map_grad(const A& x, const A& up) const override { auto& b = this->b(); return b.mul(up, b.logical_and(b.ges(x, min_val_), b.les(x, max_val_))); }

    const TensorPtr& forward() override {
        [[maybe_unused]] auto& b = this->b();
        [[maybe_unused]] auto x = [this](std::size_t i) -> const A& { return this->data_of(i); };
        [[maybe_unused]] auto sig = [this](const A& v) { return this->safe_sigmoid(v); };
        [[maybe_unused]] auto sp = [this](const A& v) { return this->safe_softplus(v); };
        [[maybe_unused]] auto& out_t = *this->output_;
        if (this->sparse_map_forward()) return this->output_;
        out_t.set_data(b.clip(x(0), min_val_, max_val_));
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
        if (X.requires_grad) {
            A mask = b.logical_and(b.ges(val(0), min_val_), b.les(val(0), max_val_));
            acc(X, b.mul(up, mask));
        }
    }

private:
    double min_val_;
    double max_val_;
};

inline const AutoRegisterOp<ClipOp> auto_register_clip{};

}  // namespace logds::AGREE
