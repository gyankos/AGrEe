// StackOp.hpp - Stack: Stacks N equally-shaped tensors along a NEW axis (tf.stack / torch.stack); backward unbinds the gradient.
#pragma once
#include "logds/AGREE/computation_graph/components/nodes/op_node.hpp"

namespace logds::AGREE {

/**
 * Stacks N equally-shaped tensors along a NEW axis (tf.stack / torch.stack); backward unbinds the gradient.
 * DISCREPANCY[D12]: Python's static_shape_inference always assumed axis=0, so TapeBuilder.add_operation special-cased
 * "Stack" and overwrote the prototype after construction. The dry run (check_compliance_before_forward) still calls the
 * axis-less fallback (axis=0), so for axis != 0 it propagates the wrong shape. The axis is a regular parameter here and
 * the generic parameter-aware inference handles construction and dry run alike, with no special case in the builder.
 */
template <class A>
class StackOp final : public OpCRTP<StackOp<A>, A> {
public:
    static constexpr std::string_view kName = "Stack";
    static inline const OpParams kDefaults{
        {"axis", 0},
    };
    using Base = OpCRTP<StackOp<A>, A>;
    using typename Base::BackendPtr;
    using typename Base::TensorPtr;

    StackOp(std::string name, std::vector<TensorPtr> inputs, BackendPtr backend, const OpParams& p = {})
        : Base(std::move(name), std::move(inputs), std::move(backend), p),
          axis_(this->params_.get_int("axis", 0)) {
    }

    static Shape static_shape_inference([[maybe_unused]] const std::vector<Shape>& s, [[maybe_unused]] const OpParams& P) {
        if (s.size() < 2) throw ShapeValidationError("Lo stacking richiede almeno 2 tensori di input.");
        for (std::size_t i = 1; i < s.size(); ++i)
            if (s[i] != s[0])
                throw ShapeValidationError(std::format("Incoerenza geometrica in StackOp. Tutti i tensori devono coincidere. Rilevate differenze tra {} e {}.", repr(s[0]), repr(s[i])));
        Shape out = s[0];
        const int ax = detail::axis_of(P.get_int("axis", 0), out.size() + 1, "Stack");
        out.insert(out.begin() + ax, Dim{static_cast<std::int64_t>(s.size())});
        return out;
    }

    // Coo inputs stack into a Coo (a key remapping, exact for any values); the gradient of input i is the slice i of the upstream Coo
    bool accepts_coo() const override { return true; }
    bool can_emit_coo() const override { return true; }
    std::uint32_t accepts_mask() const override { return layout_bit(Layout::Coo); }
    std::uint32_t deliver_mask() const override { return layout_bit(Layout::Coo); }
    bool backward_accepts_coo() const override { return std::is_same_v<A, NdVec>; }
    void backward_coo([[maybe_unused]] const coo::Coo& up) override {
        if constexpr (LayoutOps<A>::kSparse) {
            const int axis = normalize_axis(static_cast<int>(axis_), static_cast<int>(up.dims.size()));
            std::vector<std::shared_ptr<coo::Coo>> gs;
            for (std::size_t i = 0; i < this->inputs_.size(); ++i) {
                auto& X = *this->inputs_[i];
                if (!X.requires_grad) { gs.push_back(nullptr); continue; }
                auto sl = sparse_ew::slice_coo(up, axis, static_cast<std::int64_t>(i), static_cast<std::int64_t>(i) + 1);
                coo::Dims nd = up.dims; nd.erase(nd.begin() + axis);
                auto g = sl ? sparse_ew::reshape_coo(*sl, nd) : nullptr;
                if (!g) { A d(IntShape(up.dims.begin(), up.dims.end()), 0.f); sparse_ew::scatter_add(d, up); backward(d); return; }
                gs.push_back(std::move(g));
            }
            for (std::size_t i = 0; i < gs.size(); ++i) if (gs[i]) this->accumulate_grad_coo(*this->inputs_[i], std::move(gs[i]));
            layout_stats().sparse_bwd.fetch_add(1, std::memory_order_relaxed);
        }
    }
    bool sparse_forward() {
        if constexpr (LayoutOps<A>::kSparse) {
            if (!this->emit_coo() || this->b().inplace() || !this->emit_allows(Layout::Coo)) return false;
            std::vector<const coo::Coo*> cs;
            for (auto& t : this->inputs_) { const coo::Coo* c = LayoutOps<A>::facet(*t); if (!c) return false; cs.push_back(c); }
            const int axis = normalize_axis(static_cast<int>(axis_), static_cast<int>(cs[0]->dims.size()) + 1);
            auto y = sparse_ew::stack_coo(cs, axis);
            if (!y) return false;
            LayoutOps<A>::set_coo(*this->output_, std::move(y), Layout::Coo);
            layout_stats().sparse_fwd.fetch_add(1, std::memory_order_relaxed);
            return true;
        }
        return false;
    }

    const TensorPtr& forward() override {
        [[maybe_unused]] auto& b = this->b();
        [[maybe_unused]] auto x = [this](std::size_t i) -> const A& { return this->data_of(i); };
        [[maybe_unused]] auto sig = [this](const A& v) { return this->safe_sigmoid(v); };
        [[maybe_unused]] auto sp = [this](const A& v) { return this->safe_softplus(v); };
        [[maybe_unused]] auto& out_t = *this->output_;
        if (sparse_forward()) return this->output_;
        std::vector<A> xs;
        for (std::size_t i = 0; i < this->inputs_.size(); ++i) xs.push_back(x(i));
        out_t.set_data(b.stack(xs, static_cast<int>(axis_)));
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
        const int axis = normalize_axis(static_cast<int>(axis_), static_cast<int>(b.shape(up).size()));
        for (std::size_t i = 0; i < in.size(); ++i)
            if (in[i]->requires_grad) acc(*in[i], b.squeeze(b.slice(up, axis, static_cast<std::int64_t>(i), static_cast<std::int64_t>(i) + 1), axis));
    }

private:
    std::int64_t axis_;
};

inline const AutoRegisterOp<StackOp> auto_register_stack{};

}  // namespace logds::AGREE
