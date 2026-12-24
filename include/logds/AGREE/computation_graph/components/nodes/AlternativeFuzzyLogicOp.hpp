// AlternativeFuzzyLogicOp.hpp - AlternativeFuzzy: Alternative fuzzy AND / OR on the Product or Goedel (min/max) t-norm family. Goedel routes the gradient only to
#pragma once
#include "logds/AGREE/computation_graph/components/nodes/op_node.hpp"

namespace logds::AGREE {

/**
 * Alternative fuzzy AND / OR on the Product or Goedel (min/max) t-norm family. Goedel routes the gradient only to
 * the weakest (AND) / strongest (OR) operand, as in Python.
 * DISCREPANCY[D34]: unknown t_norm / op_type silently produced a None output in Python; rejected at build time now.
 */
// at namespace scope, not nested in the class template: magic_enum cannot reflect enums of a class template with clang-based compilers (icx/icpx)
enum class AlternativeFuzzyTNorm : std::uint8_t { Product, Goedel };
enum class AlternativeFuzzyOpType : std::uint8_t { And, Or };
template <class A>
class AlternativeFuzzyLogicOp final : public OpCRTP<AlternativeFuzzyLogicOp<A>, A> {
public:
    static constexpr std::string_view kName = "AlternativeFuzzy";
    static constexpr std::array<std::pair<std::string_view, std::string_view>, 2> kChoices{std::pair<std::string_view, std::string_view>{"t_norm", "Product|Goedel"}, std::pair<std::string_view, std::string_view>{"op_type", "AND|OR"}};   // accepted spellings (catalog.hpp: the GUI's suggestions)
    static inline const OpParams kDefaults{
        {"t_norm", "Product"},
        {"op_type", "AND"},
    };
    using Base = OpCRTP<AlternativeFuzzyLogicOp<A>, A>;
    using typename Base::BackendPtr;
    using typename Base::TensorPtr;

    using TNorm = AlternativeFuzzyTNorm;
    using OpType = AlternativeFuzzyOpType;
    // the text is parsed ONCE here (the edge, case-insensitive); everything else branches on the enumerators
    template <class E> static E parse(const std::string& text, const char* what, const char* allowed) {
        const auto e = magic_enum::enum_cast<E>(text, magic_enum::case_insensitive);
        if (!e) throw std::invalid_argument(std::format("AlternativeFuzzy: {} '{}' non supportato ({}).", what, text, allowed));
        return *e;
    }

    AlternativeFuzzyLogicOp(std::string name, std::vector<TensorPtr> inputs, BackendPtr backend, const OpParams& p = {})
        : Base(std::move(name), std::move(inputs), std::move(backend), p),
          t_norm_(parse<TNorm>(this->params_.get_string("t_norm", "Product"), "t_norm", "Product|Goedel")),
          op_type_(parse<OpType>(this->params_.get_string("op_type", "AND"), "op_type", "AND|OR")) {}

    static Shape static_shape_inference([[maybe_unused]] const std::vector<Shape>& s, [[maybe_unused]] const OpParams& P) {
        detail::require_arity(s, 2, "AlternativeFuzzy");
        return s[0];
    }

    int merge_kind() const override { return (t_norm_ == TNorm::Product && op_type_ == OpType::And) ? 1 : 2; }
    bool backward_accepts_coo() const override { return std::is_same_v<A, NdVec> && this->inputs_.size() == 2; }
    void backward_coo([[maybe_unused]] const coo::Coo& up) override {
        if (t_norm_ == TNorm::Product && op_type_ == OpType::And) this->product2_backward_coo(up); else this->binary_backward_coo(up);
    }
    A map_grad2(std::size_t i, const A& x0, const A& x1, const A& up) const override {
        auto& b = this->b();
        if (t_norm_ == TNorm::Product) return op_type_ == OpType::And ? b.mul(up, i == 0 ? x1 : x0) : b.mul(up, b.rsubs(1.0, i == 0 ? x1 : x0));
        const A m = op_type_ == OpType::And ? b.le(x0, x1) : b.ge(x0, x1);
        return b.mul(up, i == 0 ? m : b.rsubs(1.0, m));
    }
    A combine(const A& p, const A& q) const override {
        auto& b = this->b();
        if (t_norm_ == TNorm::Product) return op_type_ == OpType::And ? b.mul(p, q) : b.sub(b.add(p, q), b.mul(p, q));
        return op_type_ == OpType::And ? b.where(b.le(p, q), p, q) : b.where(b.ge(p, q), p, q);
    }

    const TensorPtr& forward() override {
        [[maybe_unused]] auto& b = this->b();
        [[maybe_unused]] auto x = [this](std::size_t i) -> const A& { return this->data_of(i); };
        [[maybe_unused]] auto sig = [this](const A& v) { return this->safe_sigmoid(v); };
        [[maybe_unused]] auto sp = [this](const A& v) { return this->safe_softplus(v); };
        [[maybe_unused]] auto& out_t = *this->output_;
        if (this->sparse_merge_forward()) return this->output_;
        const A &p = x(0), &q = x(1);
        if (t_norm_ == TNorm::Product) out_t.set_data(op_type_ == OpType::And ? b.mul(p, q) : b.sub(b.add(p, q), b.mul(p, q)));
        else out_t.set_data(op_type_ == OpType::And ? b.where(b.le(p, q), p, q) : b.where(b.ge(p, q), p, q));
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
        if (t_norm_ == TNorm::Product) {
            if (op_type_ == OpType::And) {
                if (X.requires_grad) acc(X, b.mul(up, val(1)));
                if (Y.requires_grad) acc(Y, b.mul(up, val(0)));
            } else {
                if (X.requires_grad) acc(X, b.mul(up, b.rsubs(1.0, val(1))));
                if (Y.requires_grad) acc(Y, b.mul(up, b.rsubs(1.0, val(0))));
            }
        } else {
            A mask_x = op_type_ == OpType::And ? b.le(val(0), val(1)) : b.ge(val(0), val(1));  // weak link (AND) / strong link (OR)
            if (X.requires_grad) acc(X, b.mul(up, mask_x));
            if (Y.requires_grad) acc(Y, b.mul(up, b.rsubs(1.0, mask_x)));
        }
    }

private:
    TNorm t_norm_;
    OpType op_type_;
};

inline const AutoRegisterOp<AlternativeFuzzyLogicOp> auto_register_alternativefuzzy{};

}  // namespace logds::AGREE
