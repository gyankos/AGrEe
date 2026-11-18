// StackOp.hpp - Stack: Stacks N equally-shaped tensors along a NEW axis (tf.stack / torch.stack); backward unbinds the gradient.
#pragma once
#include "logds/AGREE/computation_graph/components/nodes/op_node.hpp"

namespace logds::AGREE {

/**
 * Stacks N equally-shaped tensors along a NEW axis (tf.stack / torch.stack); backward unbinds the gradient.
 * DISCREPANCY[D12]: Python's static_shape_inference always assumed axis=0, so TapeBuilder.add_operation special-cased
 * "Stack" and overwrote the prototype after construction. The dry run (check_compliance_before_forward) still calls the
 * axis-less fallback (axis=0), so for axis != 0 it propagates the wrong shape. The axis is a regular parameter here and
 * the generic parameter-aware inference handles construction and dry run alike, with no special case in the builder.
 */
template <class A>
class StackOp final : public OpCRTP<StackOp<A>, A> {
public:
    static constexpr std::string_view kName = "Stack";
    static inline const OpParams kDefaults{
        {"axis", 0},
    };
    using Base = OpCRTP<StackOp<A>, A>;
    using typename Base::BackendPtr;
    using typename Base::TensorPtr;

    StackOp(std::string name, std::vector<TensorPtr> inputs, BackendPtr backend, const OpParams& p = {})
        : Base(std::move(name), std::move(inputs), std::move(backend), p),
          axis_(this->params_.get_int("axis", 0)) {
    }

    static Shape static_shape_inference([[maybe_unused]] const std::vector<Shape>& s, [[maybe_unused]] const OpParams& P) {
        if (s.size() < 2) throw ShapeValidationError("Lo stacking richiede almeno 2 tensori di input.");
        for (std::size_t i = 1; i < s.size(); ++i)
            if (s[i] != s[0])
                throw ShapeValidationError(std::format("Incoerenza geometrica in StackOp. Tutti i tensori devono coincidere. Rilevate differenze tra {} e {}.", repr(s[0]), repr(s[i])));
        Shape out = s[0];
        const int ax = detail::axis_of(P.get_int("axis", 0), out.size() + 1, "Stack");
        out.insert(out.begin() + ax, Dim{static_cast<std::int64_t>(s.size())});
        return out;
    }

    const TensorPtr& forward() override {
        [[maybe_unused]] auto& b = this->b();
        [[maybe_unused]] auto x = [this](std::size_t i) -> const A& { return this->data_of(i); };
        [[maybe_unused]] auto sig = [this](const A& v) { return this->safe_sigmoid(v); };
        [[maybe_unused]] auto sp = [this](const A& v) { return this->safe_softplus(v); };
        [[maybe_unused]] auto& out = this->output_->data;
        std::vector<A> xs;
        for (std::size_t i = 0; i < this->inputs_.size(); ++i) xs.push_back(x(i));
        out = b.stack(xs, static_cast<int>(axis_));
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
        const int axis = normalize_axis(static_cast<int>(axis_), static_cast<int>(b.shape(up).size()));
        for (std::size_t i = 0; i < in.size(); ++i)
            if (in[i]->requires_grad) acc(*in[i], b.squeeze(b.slice(up, axis, static_cast<std::int64_t>(i), static_cast<std::int64_t>(i) + 1), axis));
    }

private:
    std::int64_t axis_;
};

inline const AutoRegisterOp<StackOp> auto_register_stack{};

}  // namespace logds::AGREE
