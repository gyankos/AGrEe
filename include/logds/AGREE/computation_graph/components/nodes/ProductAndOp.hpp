// ProductAndOp.hpp - ProductAnd: Product t-norm AND, f(x, y) = x*y: smooth, non-saturating gradients (y for x, x for y).
#pragma once
#include "logds/AGREE/computation_graph/components/nodes/ew_fused.hpp"
#include "logds/AGREE/computation_graph/components/nodes/op_node.hpp"

namespace logds::AGREE {

/**
 * Product t-norm AND, f(x, y) = x*y: smooth, non-saturating gradients (y for x, x for y).
 */
template <class A>
class ProductAndOp final : public OpCRTP<ProductAndOp<A>, A> {
public:
    static constexpr std::string_view kName = "ProductAnd";
    static inline const OpParams kDefaults{};
    using Base = OpCRTP<ProductAndOp<A>, A>;
    using typename Base::BackendPtr;
    using typename Base::TensorPtr;

    ProductAndOp(std::string name, std::vector<TensorPtr> inputs, BackendPtr backend, const OpParams& p = {})
        : Base(std::move(name), std::move(inputs), std::move(backend), p) {
    }

    static Shape static_shape_inference([[maybe_unused]] const std::vector<Shape>& s, [[maybe_unused]] const OpParams& P) {
        detail::require_arity(s, 2, kName);
        return s[0];
    }

    int merge_kind() const override { return 1; }
    bool backward_accepts_coo() const override { return std::is_same_v<A, NdVec>; }
    void backward_coo([[maybe_unused]] const coo::Coo& up) override { this->product2_backward_coo(up); }
    A combine(const A& a, const A& c) const override { return this->b().mul(a, c); }

    const TensorPtr& forward() override {
        [[maybe_unused]] auto& b = this->b();
        [[maybe_unused]] auto x = [this](std::size_t i) -> const A& { return this->data_of(i); };
        [[maybe_unused]] auto sig = [this](const A& v) { return this->safe_sigmoid(v); };
        [[maybe_unused]] auto sp = [this](const A& v) { return this->safe_softplus(v); };
        [[maybe_unused]] auto& out_t = *this->output_;
        if (this->sparse_merge_forward()) return this->output_;
        if (b.inplace()) {
            std::vector<const A*> ins{&x(0), &x(1)};
            if (ew::same_shape_raw(b, ins)) {
                ew::nary_forward(b, out_t.emit(), ins, /*product=*/true);
                return this->output_;
            }
        }
        out_t.set_data(b.mul(x(0), x(1)));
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
        if (b.inplace() && ew::prod_backward(b, in, up, this->clip_.contribution)) return;
        if (in[0]->requires_grad) acc(*in[0], b.mul(up, val(1)));
        if (in[1]->requires_grad) acc(*in[1], b.mul(up, val(0)));
    }
};

inline const AutoRegisterOp<ProductAndOp> auto_register_productand{};

}  // namespace logds::AGREE
