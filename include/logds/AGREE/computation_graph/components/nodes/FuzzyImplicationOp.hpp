// FuzzyImplicationOp.hpp - FuzzyImplication: Differentiable fuzzy implication A -> B (Lukasiewicz residuum min(1, 1-A+B), or Goedel: 1 if A<=B else B).
#pragma once
#include "logds/AGREE/computation_graph/components/nodes/op_node.hpp"

namespace logds::AGREE {

/**
 * Differentiable fuzzy implication A -> B (Lukasiewicz residuum min(1, 1-A+B), or Goedel: 1 if A<=B else B).
 * KEPT (intentional surrogate gradients, so the logic keeps learning where the exact derivative would be 0):
 * * Goedel: when the rule is violated (A > B) the gradient goes entirely to B and a straight-through push of
 * -0.1 * upstream goes to A (the exact derivative w.r.t. A is 0).
 * DISCREPANCY[P2] (applied, switchable): the Python Lukasiewicz mask `(1 - A + B) < 1` also lets gradient flow where
 * the value is clipped at the lower bound 0 (1 - A + B < 0), where the exact derivative is 0. The mask is now
 * `(0 < 1 - A + B) & (1 - A + B < 1)`. NOTE: this removes a non-vanishing slope in the lower saturated region, which you
 * asked to preserve for the fuzzy operators; set the operator parameter `exact_mask: false` to get the Python mask back.
 */
template <class A>
class FuzzyImplicationOp final : public OpCRTP<FuzzyImplicationOp<A>, A> {
public:
    static constexpr std::string_view kName = "FuzzyImplication";
    static constexpr std::array<std::pair<std::string_view, std::string_view>, 1> kChoices{std::pair<std::string_view, std::string_view>{"mode", "Lukasiewicz|Goedel"}};   // accepted spellings (catalog.hpp: the GUI's suggestions)
    static inline const OpParams kDefaults{
        {"mode", "Lukasiewicz"},
        {"exact_mask", true},
    };
    using Base = OpCRTP<FuzzyImplicationOp<A>, A>;
    using typename Base::BackendPtr;
    using typename Base::TensorPtr;

    FuzzyImplicationOp(std::string name, std::vector<TensorPtr> inputs, BackendPtr backend, const OpParams& p = {})
        : Base(std::move(name), std::move(inputs), std::move(backend), p),
          mode_(this->params_.get_string("mode", "Lukasiewicz")),
          exact_mask_(this->params_.get_bool("exact_mask", true)) {
        if (mode_ != "Lukasiewicz" && mode_ != "Goedel")
            throw std::invalid_argument(std::format("FuzzyImplication: modalità '{}' non supportata (Lukasiewicz|Goedel).", mode_));
    }

    static Shape static_shape_inference([[maybe_unused]] const std::vector<Shape>& s, [[maybe_unused]] const OpParams& P) {
        detail::require_arity(s, 2, "L'implicazione");
        if (s[0] != s[1])
            throw ShapeValidationError(std::format("Le forme di Antecedente e Conseguente devono coincidere element-wise. Ricevuto: {} e {}", repr(s[0]), repr(s[1])));
        return s[0];
    }

    const TensorPtr& forward() override {
        [[maybe_unused]] auto& b = this->b();
        [[maybe_unused]] auto x = [this](std::size_t i) -> const A& { return this->data_of(i); };
        [[maybe_unused]] auto sig = [this](const A& v) { return this->safe_sigmoid(v); };
        [[maybe_unused]] auto sp = [this](const A& v) { return this->safe_softplus(v); };
        [[maybe_unused]] auto& out_t = *this->output_;
        const A &a = x(0), &c = x(1);
        if (mode_ == "Lukasiewicz") out_t.set_data(b.clip(b.add(b.rsubs(1.0, a), c), 0.0, 1.0));   // min(1, 1 - A + B)
        else out_t.set_data(b.where(b.le(a, c), 1.0, c));                                          // 1 if A <= B else B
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
        auto &A_ = *in[0], &B_ = *in[1];
        if (mode_ == "Lukasiewicz") {
            A gap = b.add(b.rsubs(1.0, val(0)), val(1));                       // 1 - A + B (pre-clip value)
            A mask = b.where(b.lts(gap, 1.0), 1.0, 0.0);
            if (exact_mask_) mask = b.mul(mask, b.where(b.gts(gap, 0.0), 1.0, 0.0));  // P2: zero slope where clipped at 0
            if (A_.requires_grad) acc(A_, b.neg(b.mul(up, mask)));
            if (B_.requires_grad) acc(B_, b.mul(up, mask));
        } else {
            A violated = b.where(b.gt(val(0), val(1)), 1.0, 0.0);
            if (B_.requires_grad) acc(B_, b.mul(up, violated));
            if (A_.requires_grad) acc(A_, b.mul(b.muls(up, -0.1), violated));
        }
    }

private:
    std::string mode_;
    bool exact_mask_;
};

inline const AutoRegisterOp<FuzzyImplicationOp> auto_register_fuzzyimplication{};

}  // namespace logds::AGREE
