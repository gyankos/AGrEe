// GatherNdOp.hpp - GatherNd: tf.gather_nd / advanced indexing: inputs (source, indices); indices [..., k] address the first k axes of the source.
#pragma once
#include "logds/AGREE/computation_graph/components/nodes/op_node.hpp"

namespace logds::AGREE {

/**
 * tf.gather_nd / advanced indexing: inputs (source, indices); indices [..., k] address the first k axes of the source.
 * Result shape: indices.shape[:-1] + source.shape[k:]. Indices receive no gradient.
 * DISCREPANCY[D9]: Python's shape rule (idx[0], src[-1]) only holds for 2-D sources with 2-column indices; and
 * backward did `grad_src[idx] += upstream`, which silently DROPS repeated indices (fancy-indexed += is not
 * accumulating). A scatter-add (np.add.at semantics) is used instead.
 */
template <class A>
class GatherNdOp final : public OpCRTP<GatherNdOp<A>, A> {
public:
    static constexpr std::string_view kName = "GatherNd";
    static inline const OpParams kDefaults{};
    using Base = OpCRTP<GatherNdOp<A>, A>;
    using typename Base::BackendPtr;
    using typename Base::TensorPtr;

    GatherNdOp(std::string name, std::vector<TensorPtr> inputs, BackendPtr backend, const OpParams& p = {})
        : Base(std::move(name), std::move(inputs), std::move(backend), p) {
    }

    static Shape static_shape_inference([[maybe_unused]] const std::vector<Shape>& s, [[maybe_unused]] const OpParams& P) {
        detail::require_arity(s, 2, "GatherNd");
        const Shape &src = s[0], &idx = s[1];
        if (idx.empty() || !is_int(idx.back())) throw ShapeValidationError("GatherNd: l'ultima dimensione degli indici deve essere concreta.");
        const auto k = static_cast<std::size_t>(std::get<std::int64_t>(idx.back()));
        if (k > src.size()) throw ShapeValidationError(std::format("GatherNd: {} coordinate per un tensore di rango {}.", k, src.size()));
        Shape out(idx.begin(), idx.end() - 1);
        out.insert(out.end(), src.begin() + k, src.end());
        return out;
    }

    // a Coo source is gathered without densifying it (the indices are data: a binary search per tuple); the result is dense (it has the shape of the indices)
    bool accepts_coo() const override { return true; }
    std::uint32_t accepts_mask() const override { return layout_bit(Layout::Coo); }
    bool sparse_forward() {
        if constexpr (LayoutOps<A>::kSparse) {
            if (this->b().inplace()) return false;
            const coo::Coo* c = LayoutOps<A>::facet(*this->inputs_[0]);
            if (!c) return false;
            auto r = sparse_ew::gather_nd_coo(*c, this->data_of(1));
            if (!r) return false;
            this->output_->set_data(*r);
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
        out_t.set_data(b.gather_nd(x(0), x(1)));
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
        if (in[0]->requires_grad) {
            if constexpr (LayoutOps<A>::kSparse) {   // a sparse source: scatter_add_nd reads only its shape, so no dense copy of the source is made
                if (in[0]->layout != Layout::Dense) { acc(*in[0], b.scatter_add_nd(b.zeros(LayoutOps<A>::shape_of(*in[0])), val(1), up)); return; }
            }
            acc(*in[0], b.scatter_add_nd(val(0), val(1), up));
        }
    }
};

inline const AutoRegisterOp<GatherNdOp> auto_register_gathernd{};

}  // namespace logds::AGREE
