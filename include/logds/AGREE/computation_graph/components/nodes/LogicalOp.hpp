// LogicalOp.hpp - Logical: Crisp element-wise NOT / AND / OR on 0/1 masks. Backward uses the continuous product t-norm relaxation
#pragma once
#include <magic_enum/magic_enum.hpp>
#include "logds/AGREE/computation_graph/components/nodes/op_node.hpp"

namespace logds::AGREE {

/**
 * Crisp element-wise NOT / AND / OR on 0/1 masks. Backward uses the continuous product t-norm relaxation
 * (d(X and Y)/dX = Y, d(X or Y)/dX = 1 - Y, d(not X)/dX = -1) so the error flows through binary operators.
 * Kept exactly as in Python (intentional surrogate gradient).
 * DISCREPANCY[D2]: Python called `self.b.array(Y.data, dtype=float)`, but Backend.array() takes no `dtype`
 * (TypeError on every and/or backward). Masks are already float 0/1 here, so no conversion is needed.
 * DISCREPANCY[D35]: arity is validated at build time (1 input for `not`, 2 for `and`/`or`).
 */
template <class A>
class LogicalOp final : public OpCRTP<LogicalOp<A>, A> {
public:
    static constexpr std::string_view kName = "Logical";
    static constexpr std::array<std::pair<std::string_view, std::string_view>, 1> kChoices{std::pair<std::string_view, std::string_view>{"mode", "and|or|not"}};   // accepted spellings (catalog.hpp: the GUI's suggestions)
    static inline const OpParams kDefaults{
        {"mode", "and"},
    };
    using Base = OpCRTP<LogicalOp<A>, A>;
    using typename Base::BackendPtr;
    using typename Base::TensorPtr;

    enum class Mode : std::uint8_t { Not, And, Or };
    // the text is parsed ONCE here (the edge); everything else branches on the enumerator
    static Mode parse_mode(const std::string& text) {
        const auto m = magic_enum::enum_cast<Mode>(text, magic_enum::case_insensitive);
        if (!m) throw std::invalid_argument(std::format("Logical: modalità '{}' non supportata (not|and|or).", text));
        return *m;
    }

    LogicalOp(std::string name, std::vector<TensorPtr> inputs, BackendPtr backend, const OpParams& p = {})
        : Base(std::move(name), std::move(inputs), std::move(backend), p),
          mode_(parse_mode(this->params_.get_string("mode", "and"))) {}

    static Shape static_shape_inference([[maybe_unused]] const std::vector<Shape>& s, [[maybe_unused]] const OpParams& P) {
        const Mode mode = parse_mode(P.get_string("mode", "and"));
        detail::require_arity(s, mode == Mode::Not ? 1 : 2, "Logical");
        return s[0];
    }

    // crisp AND is a product-like intersection (absent -> 0), OR a union (f(0, 0) = 0); NOT is 1 on absent cells: dense
    int merge_kind() const override { return mode_ == Mode::And ? 1 : mode_ == Mode::Or ? 2 : 0; }
    A combine(const A& a, const A& c) const override { auto& b = this->b(); return mode_ == Mode::And ? b.logical_and(a, c) : b.logical_or(a, c); }
    bool backward_accepts_coo() const override { return std::is_same_v<A, NdVec> && mode_ != Mode::Not && this->inputs_.size() == 2; }
    void backward_coo([[maybe_unused]] const coo::Coo& up) override { if (mode_ == Mode::And) this->product2_backward_coo(up); else this->binary_backward_coo(up); }
    A map_grad2(std::size_t i, const A& x0, const A& x1, const A& up) const override { auto& b = this->b(); return b.mul(up, b.rsubs(1.0, i == 0 ? x1 : x0)); }

    const TensorPtr& forward() override {
        [[maybe_unused]] auto& b = this->b();
        [[maybe_unused]] auto x = [this](std::size_t i) -> const A& { return this->data_of(i); };
        [[maybe_unused]] auto sig = [this](const A& v) { return this->safe_sigmoid(v); };
        [[maybe_unused]] auto sp = [this](const A& v) { return this->safe_softplus(v); };
        [[maybe_unused]] auto& out_t = *this->output_;
        if (mode_ != Mode::Not && this->sparse_merge_forward()) return this->output_;
        if (mode_ == Mode::Not) out_t.set_data(b.logical_not(x(0)));
        else if (mode_ == Mode::And) out_t.set_data(b.logical_and(x(0), x(1)));
        else out_t.set_data(b.logical_or(x(0), x(1)));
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
        if (mode_ == Mode::Not) {
            if (in[0]->requires_grad) acc(*in[0], b.neg(up));
            return;
        }
        auto &X = *in[0], &Y = *in[1];
        if (mode_ == Mode::And) {
            if (X.requires_grad) acc(X, b.mul(up, val(1)));
            if (Y.requires_grad) acc(Y, b.mul(up, val(0)));
        } else {
            if (X.requires_grad) acc(X, b.mul(up, b.rsubs(1.0, val(1))));
            if (Y.requires_grad) acc(Y, b.mul(up, b.rsubs(1.0, val(0))));
        }
    }

private:
    Mode mode_;
};

inline const AutoRegisterOp<LogicalOp> auto_register_logical{};

}  // namespace logds::AGREE
