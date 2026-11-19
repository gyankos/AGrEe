// ScalarAlgebraOp.hpp - ScalarAlgebra: Element-wise algebra against a fixed scalar: ADD, MUL, SUB (lhs=true: x - s, lhs=false: s - x).
#pragma once
#include <cmath>
#include "logds/AGREE/computation_graph/components/nodes/op_node.hpp"

namespace logds::AGREE {

/**
 * Element-wise algebra against a fixed scalar: ADD, MUL, SUB (lhs=true: x - s, lhs=false: s - x).
 * DISCREPANCY[D33]: an unknown `mode` silently left the output as None in Python (crash later); it is rejected at build time.
 */
template <class A>
class ScalarAlgebraOp final : public OpCRTP<ScalarAlgebraOp<A>, A> {
public:
    static constexpr std::string_view kName = "ScalarAlgebra";
    static inline const OpParams kDefaults{
        {"mode", "MUL"},
        {"scalar", 1.0},
        {"lhs", true},
    };
    using Base = OpCRTP<ScalarAlgebraOp<A>, A>;
    using typename Base::BackendPtr;
    using typename Base::TensorPtr;

    ScalarAlgebraOp(std::string name, std::vector<TensorPtr> inputs, BackendPtr backend, const OpParams& p = {})
        : Base(std::move(name), std::move(inputs), std::move(backend), p),
          mode_(this->params_.get_string("mode", "MUL")),
          scalar_(this->params_.get_double("scalar", 1.0)),
          lhs_(this->params_.get_bool("lhs", true)) {
        if (mode_ != "ADD" && mode_ != "SUB" && mode_ != "MUL")
            throw std::invalid_argument(std::format("ScalarAlgebra: modalità '{}' non supportata (ADD|SUB|MUL).", mode_));
    }

    static Shape static_shape_inference([[maybe_unused]] const std::vector<Shape>& s, [[maybe_unused]] const OpParams& P) {
        return detail::unary_shape(s, kName);
    }

    bool zero_preserving() const override {
        if (mode_ == "MUL") return std::isfinite(scalar_);   // 0 * inf / 0 * NaN is NaN in the dense product
        return scalar_ == 0.0 && (mode_ == "ADD" || lhs_);   // x + 0, x - 0 (0 - x is -x: zero too, but the sign of NaN is not worth a special case)
    }
    A map_values(const A& v) const override {
        auto& b = this->b();
        if (mode_ == "ADD") return b.adds(v, scalar_);
        if (mode_ == "MUL") return b.muls(v, scalar_);
        return lhs_ ? b.subs(v, scalar_) : b.rsubs(scalar_, v);
    }
    bool map_grad_reads_x() const override { return false; }
    A map_grad(const A&, const A& up) const override { auto& b = this->b(); if (mode_ == "ADD") return up; if (mode_ == "MUL") return b.muls(up, scalar_); return b.muls(up, lhs_ ? 1.0 : -1.0); }

    const TensorPtr& forward() override {
        [[maybe_unused]] auto& b = this->b();
        [[maybe_unused]] auto x = [this](std::size_t i) -> const A& { return this->data_of(i); };
        [[maybe_unused]] auto sig = [this](const A& v) { return this->safe_sigmoid(v); };
        [[maybe_unused]] auto sp = [this](const A& v) { return this->safe_softplus(v); };
        [[maybe_unused]] auto& out_t = *this->output_;
        if (this->sparse_map_forward()) return this->output_;
        if (mode_ == "ADD") out_t.set_data(b.adds(x(0), scalar_));
        else if (mode_ == "MUL") out_t.set_data(b.muls(x(0), scalar_));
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
        if (mode_ == "ADD") acc(*in[0], up);
        else if (mode_ == "MUL") acc(*in[0], b.muls(up, scalar_));
        else acc(*in[0], b.muls(up, lhs_ ? 1.0 : -1.0));
    }

private:
    std::string mode_;
    double scalar_;
    bool lhs_;
};

inline const AutoRegisterOp<ScalarAlgebraOp> auto_register_scalaralgebra{};

}  // namespace logds::AGREE
