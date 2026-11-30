// NAndCellWiseSumOp.hpp - CellWiseSum: N-ary element-wise sum; the upstream gradient is distributed unchanged to every input.
#pragma once
#include "logds/AGREE/computation_graph/components/nodes/ew_fused.hpp"
#include "logds/AGREE/computation_graph/components/nodes/op_node.hpp"

namespace logds::AGREE {

/**
 * N-ary element-wise sum; the upstream gradient is distributed unchanged to every input.
 * Also registered as "NAndCellWiseSumOp" (the name the newest Python revision registers it under).
 * NOT ported from the newest Python revision: the "JIT-safe" variants of this operator and of the Hadamard product silently
 * skip inputs whose data is None and the Hadamard shape-coherence check was dropped. They only masked a wrong execution
 * order (see DISCREPANCIES.md, D41); here a missing input still raises and the shape checks are kept.
 */
template <class A>
class NAndCellWiseSumOp final : public OpCRTP<NAndCellWiseSumOp<A>, A> {
public:
    static constexpr std::string_view kName = "CellWiseSum";
    static inline const OpParams kDefaults{};
    using Base = OpCRTP<NAndCellWiseSumOp<A>, A>;
    using typename Base::BackendPtr;
    using typename Base::TensorPtr;

    NAndCellWiseSumOp(std::string name, std::vector<TensorPtr> inputs, BackendPtr backend, const OpParams& p = {})
        : Base(std::move(name), std::move(inputs), std::move(backend), p) {
    }

    static Shape static_shape_inference([[maybe_unused]] const std::vector<Shape>& s, [[maybe_unused]] const OpParams& P) {
        if (s.empty()) return Shape{};    // empty sum: the scalar 0
        for (std::size_t i = 1; i < s.size(); ++i)
            if (!shapes_compatible(s[i], s[0]))
                throw ShapeValidationError(std::format("Incoerenza geometrica nella somma cellulare. Tutte le forme devono coincidere. Rilevate differenze tra {} e {}.", repr(s[0]), repr(s[i])));
        return s[0];
    }

    int merge_kind() const override { return 2; }
    bool backward_accepts_coo() const override { return std::is_same_v<A, NdVec>; }
    void backward_coo([[maybe_unused]] const coo::Coo& up) override { this->sum_backward_coo(up); }
    A combine(const A& a, const A& c) const override { return this->b().add(a, c); }

    const TensorPtr& forward() override {
        [[maybe_unused]] auto& b = this->b();
        [[maybe_unused]] auto x = [this](std::size_t i) -> const A& { return this->data_of(i); };
        [[maybe_unused]] auto sig = [this](const A& v) { return this->safe_sigmoid(v); };
        [[maybe_unused]] auto sp = [this](const A& v) { return this->safe_softplus(v); };
        [[maybe_unused]] auto& out_t = *this->output_;
        if (this->inputs_.empty()) { out_t.set_data(b.zeros(IntShape{})); return this->output_; }   // empty sum: a scalar 0 (the JIT replaces the node by a constant)
        if (this->inputs_.size() == 1) { out_t.set_data(x(0)); return this->output_; }              // one term: the value itself (the JIT elides the node)
        if (this->sparse_merge_forward()) return this->output_;
        if (b.inplace()) {  // JIT mode: one block-wise pass into the persistent output (see ops/ew_fused.hpp)
            std::vector<const A*> ins;
            for (std::size_t i = 0; i < this->inputs_.size(); ++i) ins.push_back(&x(i));
            if (ew::same_shape_raw(b, ins)) {
                ew::nary_forward(b, out_t.emit(), ins, /*product=*/false);
                return this->output_;
            }
        }
        A result = x(0);
        for (std::size_t i = 1; i < this->inputs_.size(); ++i) result = b.add(result, x(i));
        out_t.set_data(result);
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
        for (auto& t : in) if (t->requires_grad) acc(*t, up);
    }
};

inline const AutoRegisterOp<NAndCellWiseSumOp> auto_register_cellwisesum{};
inline const AutoRegisterOpAlias<NAndCellWiseSumOp> auto_register_cellwisesum_alias0{"NAndCellWiseSumOp"};

}  // namespace logds::AGREE
