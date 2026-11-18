// AlternativeFuzzyLogicOp.hpp - AlternativeFuzzy: Alternative fuzzy AND / OR on the Product or Goedel (min/max) t-norm family. Goedel routes the gradient only to
#pragma once
#include "logds/AGREE/computation_graph/components/nodes/op_node.hpp"

namespace logds::AGREE {

/**
 * Alternative fuzzy AND / OR on the Product or Goedel (min/max) t-norm family. Goedel routes the gradient only to
 * the weakest (AND) / strongest (OR) operand, as in Python.
 * DISCREPANCY[D34]: unknown t_norm / op_type silently produced a None output in Python; rejected at build time now.
 */
template <class A>
class AlternativeFuzzyLogicOp final : public OpCRTP<AlternativeFuzzyLogicOp<A>, A> {
public:
    static constexpr std::string_view kName = "AlternativeFuzzy";
    static inline const OpParams kDefaults{
        {"t_norm", "Product"},
        {"op_type", "AND"},
    };
    using Base = OpCRTP<AlternativeFuzzyLogicOp<A>, A>;
    using typename Base::BackendPtr;
    using typename Base::TensorPtr;

    AlternativeFuzzyLogicOp(std::string name, std::vector<TensorPtr> inputs, BackendPtr backend, const OpParams& p = {})
        : Base(std::move(name), std::move(inputs), std::move(backend), p),
          t_norm_(this->params_.get_string("t_norm", "Product")),
          op_type_(this->params_.get_string("op_type", "AND")) {
        if (t_norm_ != "Product" && t_norm_ != "Goedel")
            throw std::invalid_argument(std::format("AlternativeFuzzy: t_norm '{}' non supportata (Product|Goedel).", t_norm_));
        if (op_type_ != "AND" && op_type_ != "OR")
            throw std::invalid_argument(std::format("AlternativeFuzzy: op_type '{}' non supportato (AND|OR).", op_type_));
    }

    static Shape static_shape_inference([[maybe_unused]] const std::vector<Shape>& s, [[maybe_unused]] const OpParams& P) {
        detail::require_arity(s, 2, "AlternativeFuzzy");
        return s[0];
    }

    int merge_kind() const override { return (t_norm_ == "Product" && op_type_ == "AND") ? 1 : 2; }
    A combine(const A& p, const A& q) const override {
        auto& b = this->b();
        if (t_norm_ == "Product") return op_type_ == "AND" ? b.mul(p, q) : b.sub(b.add(p, q), b.mul(p, q));
        return op_type_ == "AND" ? b.where(b.le(p, q), p, q) : b.where(b.ge(p, q), p, q);
    }

    const TensorPtr& forward() override {
        [[maybe_unused]] auto& b = this->b();
        [[maybe_unused]] auto x = [this](std::size_t i) -> const A& { return this->data_of(i); };
        [[maybe_unused]] auto sig = [this](const A& v) { return this->safe_sigmoid(v); };
        [[maybe_unused]] auto sp = [this](const A& v) { return this->safe_softplus(v); };
        [[maybe_unused]] auto& out_t = *this->output_;
        if (this->sparse_merge_forward()) return this->output_;
        const A &p = x(0), &q = x(1);
        if (t_norm_ == "Product") out_t.set_data(op_type_ == "AND" ? b.mul(p, q) : b.sub(b.add(p, q), b.mul(p, q)));
        else out_t.set_data(op_type_ == "AND" ? b.where(b.le(p, q), p, q) : b.where(b.ge(p, q), p, q));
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
        auto &X = *in[0], &Y = *in[1];
        if (t_norm_ == "Product") {
            if (op_type_ == "AND") {
                if (X.requires_grad) acc(X, b.mul(up, val(1)));
                if (Y.requires_grad) acc(Y, b.mul(up, val(0)));
            } else {
                if (X.requires_grad) acc(X, b.mul(up, b.rsubs(1.0, val(1))));
                if (Y.requires_grad) acc(Y, b.mul(up, b.rsubs(1.0, val(0))));
            }
        } else {
            A mask_x = op_type_ == "AND" ? b.le(val(0), val(1)) : b.ge(val(0), val(1));  // weak link (AND) / strong link (OR)
            if (X.requires_grad) acc(X, b.mul(up, mask_x));
            if (Y.requires_grad) acc(Y, b.mul(up, b.rsubs(1.0, mask_x)));
        }
    }

private:
    std::string t_norm_;
    std::string op_type_;
};

inline const AutoRegisterOp<AlternativeFuzzyLogicOp> auto_register_alternativefuzzy{};

}  // namespace logds::AGREE
