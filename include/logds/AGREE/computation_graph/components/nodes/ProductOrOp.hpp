// ProductOrOp.hpp - ProductOr: Product t-conorm OR, f(x, y) = x + y - x*y.
#pragma once
#include "logds/AGREE/computation_graph/components/nodes/op_node.hpp"

namespace logds::AGREE {

/**
 * Product t-conorm OR, f(x, y) = x + y - x*y.
 */
template <class A>
class ProductOrOp final : public OpCRTP<ProductOrOp<A>, A> {
public:
    static constexpr std::string_view kName = "ProductOr";
    static inline const OpParams kDefaults{};
    using Base = OpCRTP<ProductOrOp<A>, A>;
    using typename Base::BackendPtr;
    using typename Base::TensorPtr;

    ProductOrOp(std::string name, std::vector<TensorPtr> inputs, BackendPtr backend, const OpParams& p = {})
        : Base(std::move(name), std::move(inputs), std::move(backend), p) {
    }

    static Shape static_shape_inference([[maybe_unused]] const std::vector<Shape>& s, [[maybe_unused]] const OpParams& P) {
        detail::require_arity(s, 2, kName);
        return s[0];
    }

    int merge_kind() const override { return 2; }
    bool backward_accepts_coo() const override { return std::is_same_v<A, NdVec> && this->inputs_.size() == 2; }
    void backward_coo([[maybe_unused]] const coo::Coo& up) override { this->binary_backward_coo(up); }
    A map_grad2(std::size_t i, const A& x0, const A& x1, const A& up) const override { auto& b = this->b(); return b.mul(up, b.rsubs(1.0, i == 0 ? x1 : x0)); }
    A combine(const A& a, const A& c) const override { auto& b = this->b(); return b.sub(b.add(a, c), b.mul(a, c)); }

    const TensorPtr& forward() override {
        [[maybe_unused]] auto& b = this->b();
        [[maybe_unused]] auto x = [this](std::size_t i) -> const A& { return this->data_of(i); };
        [[maybe_unused]] auto sig = [this](const A& v) { return this->safe_sigmoid(v); };
        [[maybe_unused]] auto sp = [this](const A& v) { return this->safe_softplus(v); };
        [[maybe_unused]] auto& out_t = *this->output_;
        if (this->sparse_merge_forward()) return this->output_;
        out_t.set_data(b.sub(b.add(x(0), x(1)), b.mul(x(0), x(1))));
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
        if (in[0]->requires_grad) acc(*in[0], b.mul(up, b.rsubs(1.0, val(1))));
        if (in[1]->requires_grad) acc(*in[1], b.mul(up, b.rsubs(1.0, val(0))));
    }
};

inline const AutoRegisterOp<ProductOrOp> auto_register_productor{};

}  // namespace logds::AGREE
