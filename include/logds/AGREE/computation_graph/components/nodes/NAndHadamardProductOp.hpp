// NAndHadamardProductOp.hpp - HadamardProduct: N-ary Hadamard (element-wise) product Y = X_1 * ... * X_N; the gradient of X_i is upstream times the product of all the others.
#pragma once
#include "logds/AGREE/computation_graph/components/nodes/ew_fused.hpp"
#include "logds/AGREE/computation_graph/components/nodes/op_node.hpp"
#include "logds/AGREE/computation_graph/components/nodes/sparse_ew.hpp"

namespace logds::AGREE {

/**
 * N-ary Hadamard (element-wise) product Y = X_1 * ... * X_N; the gradient of X_i is upstream times the product of all the others.
 */
template <class A>
class NAndHadamardProductOp final : public OpCRTP<NAndHadamardProductOp<A>, A> {
public:
    static constexpr std::string_view kName = "HadamardProduct";
    static inline const OpParams kDefaults{};
    using Base = OpCRTP<NAndHadamardProductOp<A>, A>;
    using typename Base::BackendPtr;
    using typename Base::TensorPtr;

    NAndHadamardProductOp(std::string name, std::vector<TensorPtr> inputs, BackendPtr backend, const OpParams& p = {})
        : Base(std::move(name), std::move(inputs), std::move(backend), p) {
    }

    static Shape static_shape_inference([[maybe_unused]] const std::vector<Shape>& s, [[maybe_unused]] const OpParams& P) {
        if (s.empty()) return Shape{};    // empty product: the scalar 1
        for (std::size_t i = 1; i < s.size(); ++i)
            if (s[i] != s[0])
                throw ShapeValidationError(std::format("Incoerenza geometrica nel prodotto di Hadamard. Tutte le forme devono coincidere. Rilevate differenze tra {} e {}.", repr(s[0]), repr(s[i])));
        return s[0];
    }

    // two inputs, one with a Coo (the sparse factor S) and the other with a dense buffer (D): Y = S * D keeps S's pattern (0 * d = 0 for finite d)
    bool accepts_coo() const override { return this->inputs_.size() >= 2; }
    bool can_emit_coo() const override { return this->inputs_.size() >= 2; }
    int sparse_factor() const {
        if constexpr (std::is_same_v<A, NdVec>) {
            if (this->inputs_.size() != 2) return -1;
            for (int k = 0; k < 2; ++k) if (this->coo_in(static_cast<std::size_t>(k)) && this->inputs_[static_cast<std::size_t>(1 - k)]->has_data()) return k;
        }
        return -1;
    }

    int merge_kind() const override { return 1; }
    A combine(const A& a, const A& c) const override { return this->b().mul(a, c); }

    const TensorPtr& forward() override {
        [[maybe_unused]] auto& b = this->b();
        [[maybe_unused]] auto x = [this](std::size_t i) -> const A& { return this->data_of(i); };
        [[maybe_unused]] auto sig = [this](const A& v) { return this->safe_sigmoid(v); };
        [[maybe_unused]] auto sp = [this](const A& v) { return this->safe_softplus(v); };
        [[maybe_unused]] auto& out_t = *this->output_;
        if constexpr (std::is_same_v<A, NdVec>) {
            if (this->emit_coo_) if (const int k = sparse_factor(); k >= 0) {
                auto& D = *this->inputs_[static_cast<std::size_t>(1 - k)];
                if (sparse_ew::dense_finite(D)) {
                    LayoutOps<A>::set_coo(out_t, sparse_ew::mul_dense_forward(*this->coo_in(static_cast<std::size_t>(k)), D.data));
                    layout_stats().sparse_fwd.fetch_add(1, std::memory_order_relaxed);
                    return this->output_;
                }
            }
        }
        if (this->inputs_.empty()) { out_t.set_data(b.adds(b.zeros(IntShape{}), 1.0)); return this->output_; }   // empty product: a scalar 1 (the JIT replaces the node by a constant)
        if (this->inputs_.size() == 1) { out_t.set_data(x(0)); return this->output_; }                          // one factor: the value itself (the JIT elides the node)
        if (this->sparse_merge_forward()) return this->output_;
        if (b.inplace()) {  // JIT mode: one block-wise pass into the persistent output (see ops/ew_fused.hpp)
            std::vector<const A*> ins;
            for (std::size_t i = 0; i < this->inputs_.size(); ++i) ins.push_back(&x(i));
            if (ew::same_shape_raw(b, ins)) {
                ew::nary_forward(b, out_t.emit(), ins, /*product=*/true);
                return this->output_;
            }
        }
        A result = x(0);
        for (std::size_t i = 1; i < this->inputs_.size(); ++i) result = b.mul(result, x(i));
        out_t.set_data(result);
        return this->output_;
    }

    bool backward_accepts_coo() const override { return std::is_same_v<A, NdVec> && this->inputs_.size() == 2; }
    void backward_coo([[maybe_unused]] const coo::Coo& up) override { this->product2_backward_coo(up); }

    void backward([[maybe_unused]] const A& up) override {
        [[maybe_unused]] auto& b = this->b();
        [[maybe_unused]] auto& in = this->inputs_;
        [[maybe_unused]] auto val = [&](std::size_t i) -> const A& { return value_of(*in[i], "input"); };
        [[maybe_unused]] auto yv = [this]() -> const A& { return value_of(*this->output_, "output"); };
        [[maybe_unused]] auto acc = [this](Tensor<A>& t, const A& g) { this->accumulate_grad(t, g); };
        [[maybe_unused]] auto sig = [this](const A& v) { return this->safe_sigmoid(v); };
        [[maybe_unused]] auto spd = [this](const A& v) { return this->safe_softplus_derivative(v); };
        if (in.size() == 1) { if (in[0]->requires_grad) acc(*in[0], up); return; }   // the product of the other (no) factors is 1
        if constexpr (std::is_same_v<A, NdVec>) {
            if (const int k = sparse_factor(); k >= 0) {   // 2 inputs: the gradient of each is upstream times the other one
                const std::size_t ks = static_cast<std::size_t>(k), ds = 1 - ks;
                if (in[ks]->requires_grad) acc(*in[ks], b.mul(up, val(ds)));   // dense in general (the sparse factor's producer decides whether it can be confined)
                if (in[ds]->requires_grad) {
                    if (sparse_ew::finite(up)) {   // up * S is zero outside S's pattern (exact for finite up)
                        A g = b.zeros_like(up); sparse_ew::mul_dense_backward(*this->coo_bwd(ks), up, g); acc(*in[ds], g);
                        layout_stats().sparse_bwd.fetch_add(1, std::memory_order_relaxed);
                    } else acc(*in[ds], b.mul(up, val(ks)));
                }
                return;
            }
        }
        if (b.inplace() && ew::prod_backward(b, in, up, this->clip_.contribution)) return;  // one pass per input, no temporaries
        for (std::size_t idx = 0; idx < in.size(); ++idx) {
            if (!in[idx]->requires_grad) continue;
            A prod_others; bool have = false;
            for (std::size_t j = 0; j < in.size(); ++j) {
                if (j == idx) continue;
                prod_others = have ? b.mul(prod_others, val(j)) : val(j); have = true;
            }
            acc(*in[idx], b.mul(up, prod_others));
        }
    }
};

inline const AutoRegisterOp<NAndHadamardProductOp> auto_register_hadamardproduct{};

}  // namespace logds::AGREE
