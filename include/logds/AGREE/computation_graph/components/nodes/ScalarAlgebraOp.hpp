// ScalarAlgebraOp.hpp - ScalarAlgebra: Element-wise algebra against a fixed scalar: ADD, MUL, SUB (lhs=true: x - s, lhs=false: s - x).
#pragma once
#include <magic_enum/magic_enum.hpp>
#include <cmath>
#include "logds/AGREE/computation_graph/components/nodes/op_node.hpp"

namespace logds::AGREE {

/**
 * Element-wise algebra against a fixed scalar: ADD, MUL, SUB (lhs=true: x - s, lhs=false: s - x).
 * DISCREPANCY[D33]: an unknown `mode` silently left the output as None in Python (crash later); it is rejected at build time.
 */
// at namespace scope, not nested in the class template: magic_enum cannot reflect enums of a class template with clang-based compilers (icx/icpx)
enum class ScalarAlgebraMode : std::uint8_t { Add, Sub, Mul };
template <class A>
class ScalarAlgebraOp final : public OpCRTP<ScalarAlgebraOp<A>, A> {
public:
    static constexpr std::string_view kName = "ScalarAlgebra";
    static constexpr std::array<std::pair<std::string_view, std::string_view>, 1> kChoices{std::pair<std::string_view, std::string_view>{"mode", "ADD|SUB|MUL"}};   // accepted spellings (catalog.hpp: the GUI's suggestions)
    static inline const OpParams kDefaults{
        {"mode", "MUL"},
        {"scalar", 1.0},
        {"lhs", true},
    };
    using Base = OpCRTP<ScalarAlgebraOp<A>, A>;
    using typename Base::BackendPtr;
    using typename Base::TensorPtr;

    using Mode = ScalarAlgebraMode;
    // the text is parsed ONCE here (the edge); everything else branches on the enumerator
    static Mode parse_mode(const std::string& text) {
        const auto m = magic_enum::enum_cast<Mode>(text, magic_enum::case_insensitive);
        if (!m) throw std::invalid_argument(std::format("ScalarAlgebra: modalità '{}' non supportata (ADD|SUB|MUL).", text));
        return *m;
    }
    ScalarAlgebraOp(std::string name, std::vector<TensorPtr> inputs, BackendPtr backend, const OpParams& p = {})
        : Base(std::move(name), std::move(inputs), std::move(backend), p),
          mode_(parse_mode(this->params_.get_string("mode", "MUL"))),
          scalar_(this->params_.get_double("scalar", 1.0)),
          lhs_(this->params_.get_bool("lhs", true)) {
    }

    static Shape static_shape_inference([[maybe_unused]] const std::vector<Shape>& s, [[maybe_unused]] const OpParams& P) {
        return detail::unary_shape(s, kName);
    }

    bool zero_preserving() const override {
        if (mode_ == Mode::Mul) return std::isfinite(scalar_);   // 0 * inf / 0 * NaN is NaN in the dense product
        return scalar_ == 0.0 && (mode_ == Mode::Add || lhs_);   // x + 0, x - 0 (0 - x is -x: zero too, but the sign of NaN is not worth a special case)
    }
    A map_values(const A& v) const override {
        auto& b = this->b();
        if (mode_ == Mode::Add) return b.adds(v, scalar_);
        if (mode_ == Mode::Mul) return b.muls(v, scalar_);
        return lhs_ ? b.subs(v, scalar_) : b.rsubs(scalar_, v);
    }
    bool map_grad_reads_x() const override { return false; }
    A map_grad(const A&, const A& up) const override { auto& b = this->b(); if (mode_ == Mode::Add) return up; if (mode_ == Mode::Mul) return b.muls(up, scalar_); return b.muls(up, lhs_ ? 1.0 : -1.0); }

    const TensorPtr& forward() override {
        [[maybe_unused]] auto& b = this->b();
        [[maybe_unused]] auto x = [this](std::size_t i) -> const A& { return this->data_of(i); };
        [[maybe_unused]] auto sig = [this](const A& v) { return this->safe_sigmoid(v); };
        [[maybe_unused]] auto sp = [this](const A& v) { return this->safe_softplus(v); };
        [[maybe_unused]] auto& out_t = *this->output_;
        if (this->sparse_map_forward()) return this->output_;
        if (mode_ == Mode::Add) out_t.set_data(b.adds(x(0), scalar_));
        else if (mode_ == Mode::Mul) out_t.set_data(b.muls(x(0), scalar_));
        else out_t.set_data(lhs_ ? b.subs(x(0), scalar_) : b.rsubs(scalar_, x(0)));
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
        if (!in[0]->requires_grad) return;
        if (mode_ == Mode::Add) acc(*in[0], up);
        else if (mode_ == Mode::Mul) acc(*in[0], b.muls(up, scalar_));
        else acc(*in[0], b.muls(up, lhs_ ? 1.0 : -1.0));
    }

private:
    Mode mode_;
    double scalar_;
    bool lhs_;
};

inline const AutoRegisterOp<ScalarAlgebraOp> auto_register_scalaralgebra{};

}  // namespace logds::AGREE
