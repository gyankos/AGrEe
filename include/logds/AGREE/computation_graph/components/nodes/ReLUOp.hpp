// ReLUOp.hpp - ReLU: Standard ReLU: the derivative is exactly 0 for non-positive inputs.
#pragma once
#include "logds/AGREE/computation_graph/components/nodes/op_node.hpp"
#include "logds/AGREE/computation_graph/components/nodes/sparse_ew.hpp"

namespace logds::AGREE {

/**
 * Standard ReLU: the derivative is exactly 0 for non-positive inputs.
 */
template <class A>
class ReLUOp final : public OpCRTP<ReLUOp<A>, A> {
public:
    static constexpr std::string_view kName = "ReLU";
    static inline const OpParams kDefaults{
        {"eps", 1e-4},
    };
    using Base = OpCRTP<ReLUOp<A>, A>;
    using typename Base::BackendPtr;
    using typename Base::TensorPtr;

    ReLUOp(std::string name, std::vector<TensorPtr> inputs, BackendPtr backend, const OpParams& p = {})
        : Base(std::move(name), std::move(inputs), std::move(backend), p) {
    }

    static Shape static_shape_inference([[maybe_unused]] const std::vector<Shape>& s, [[maybe_unused]] const OpParams& P) {
        return detail::unary_shape(s, kName);
    }

    bool accepts_coo() const override { return true; }
    bool can_emit_coo() const override { return true; }

    bool zero_preserving() const override { return true; }
    A map_values(const A& v) const override { auto& b = this->b(); return b.where(b.gts(v, 0.0), v, 0.0); }

    const TensorPtr& forward() override {
        [[maybe_unused]] auto& b = this->b();
        [[maybe_unused]] auto x = [this](std::size_t i) -> const A& { return this->data_of(i); };
        [[maybe_unused]] auto sig = [this](const A& v) { return this->safe_sigmoid(v); };
        [[maybe_unused]] auto sp = [this](const A& v) { return this->safe_softplus(v); };
        [[maybe_unused]] auto& out_t = *this->output_;
        if constexpr (std::is_same_v<A, NdVec>) {
            if (this->emit_coo_) if (const coo::Coo* c = this->coo_in(0)) {   // Coo in, Coo out: f(0) = 0, the pattern is kept, nothing is densified
                LayoutOps<A>::set_coo(out_t, sparse_ew::relu_forward(*c));
                layout_stats().sparse_fwd.fetch_add(1, std::memory_order_relaxed);
                return this->output_;
            }
        }
        if (this->sparse_map_forward()) return this->output_;   // RowSparse / Stream / Csf inputs (the Coo case above is the specialised kernel)
        if (b.inplace() && b.supports_unary()) { b.unary_into(unary_kind::relu, out_t.emit(), x(0), 0.0, nullptr); return this->output_; }  // JIT: one pass, persistent output
        out_t.set_data(b.where(b.gts(x(0), 0.0), x(0), 0.0));
        return this->output_;
    }

    bool backward_accepts_coo() const override { return std::is_same_v<A, NdVec>; }
    void backward_coo([[maybe_unused]] const coo::Coo& up) override {
        if constexpr (std::is_same_v<A, NdVec>) {
            auto& X = *this->inputs_[0];
            if (!X.requires_grad) return;
            // f'(x) is 0 or 1 (always finite): the gradient is up where x > 0, nothing elsewhere, for any values of up
            if (auto gc = sparse_ew::relu_grad_from_coo(up, X)) { this->accumulate_grad_coo(X, std::move(gc)); layout_stats().sparse_bwd.fetch_add(1, std::memory_order_relaxed); return; }
            A d(IntShape(up.dims.begin(), up.dims.end()), 0.f); sparse_ew::scatter_add(d, up); backward(d);   // fallback: the dense backward
        }
    }

    void backward([[maybe_unused]] const A& up) override {
        [[maybe_unused]] auto& b = this->b();
        [[maybe_unused]] auto& in = this->inputs_;
        [[maybe_unused]] auto val = [&](std::size_t i) -> const A& { return value_of(*in[i], "input"); };
        [[maybe_unused]] auto yv = [this]() -> const A& { return value_of(*this->output_, "output"); };
        [[maybe_unused]] auto acc = [this](Tensor<A>& t, const A& g) { this->accumulate_grad(t, g); };
        [[maybe_unused]] auto sig = [this](const A& v) { return this->safe_sigmoid(v); };
        [[maybe_unused]] auto spd = [this](const A& v) { return this->safe_softplus_derivative(v); };
        auto& X = *in[0];
        if constexpr (std::is_same_v<A, NdVec>) {
            // f'(0) = 0: the gradient is confined to the pattern of X (exact when the upstream gradient is finite: 0 * inf would be NaN in the dense product)
            if (const coo::Coo* c = this->coo_bwd(0)) {
                if (!X.requires_grad) return;
                if (sparse_ew::finite(up)) {
                    if (auto gc = sparse_ew::relu_grad_from_dense(*c, up)) { this->accumulate_grad_coo(X, std::move(gc)); layout_stats().sparse_bwd.fetch_add(1, std::memory_order_relaxed); return; }   // a Coo gradient: no dense buffer
                    A g = b.zeros_like(up); sparse_ew::relu_backward(*c, up, g); acc(X, g);
                    layout_stats().sparse_bwd.fetch_add(1, std::memory_order_relaxed);
                    return;
                }
            }
        }
        if (X.requires_grad && this->unary_backward_fast(unary_kind::relu, X, up, nullptr, nullptr, 0.0)) return;
        if (X.requires_grad) acc(X, b.mul(up, b.where(b.gts(val(0), 0.0), 1.0, 0.0)));
    }
};

inline const AutoRegisterOp<ReLUOp> auto_register_relu{};

}  // namespace logds::AGREE
