// OneHotEncodingOp.hpp - OneHot: One-hot encoding of integer labels: output shape = input shape + [depth]. Discrete channel: no gradient.
#pragma once
#include "logds/AGREE/computation_graph/components/nodes/op_node.hpp"

namespace logds::AGREE {

/**
 * One-hot encoding of integer labels: output shape = input shape + [depth]. Discrete channel: no gradient.
 * DISCREPANCY[D10]: Python's shape rule (shape[0], depth) is only right for rank-1 labels (a [B, 1] column gives
 * [B, 1, depth] at run time); it also read `input_shapes[1]` (IndexError).
 */
template <class A>
class OneHotEncodingOp final : public OpCRTP<OneHotEncodingOp<A>, A> {
public:
    static constexpr std::string_view kName = "OneHot";
    static inline const OpParams kDefaults{
        {"depth", 1},
    };
    static constexpr std::array<std::string_view, 1> kRequired{"depth"};
    using Base = OpCRTP<OneHotEncodingOp<A>, A>;
    using typename Base::BackendPtr;
    using typename Base::TensorPtr;

    OneHotEncodingOp(std::string name, std::vector<TensorPtr> inputs, BackendPtr backend, const OpParams& p = {})
        : Base(std::move(name), std::move(inputs), std::move(backend), p),
          depth_(this->params_.get_int("depth", 1)) {
    }

    static Shape static_shape_inference([[maybe_unused]] const std::vector<Shape>& s, [[maybe_unused]] const OpParams& P) {
        detail::require_arity(s, 1, "OneHot");
        Shape out = s[0];
        out.emplace_back(P.get_int("depth", 1));
        return out;
    }

    const TensorPtr& forward() override {
        [[maybe_unused]] auto& b = this->b();
        [[maybe_unused]] auto x = [this](std::size_t i) -> const A& { return this->data_of(i); };
        [[maybe_unused]] auto sig = [this](const A& v) { return this->safe_sigmoid(v); };
        [[maybe_unused]] auto sp = [this](const A& v) { return this->safe_softplus(v); };
        [[maybe_unused]] auto& out = this->output_->data;
        out = b.one_hot(x(0), depth_);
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
        // no gradient flows through this operator
    }

private:
    std::int64_t depth_;
};

inline const AutoRegisterOp<OneHotEncodingOp> auto_register_onehot{};

}  // namespace logds::AGREE
