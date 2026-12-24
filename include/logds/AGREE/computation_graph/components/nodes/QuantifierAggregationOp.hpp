// QuantifierAggregationOp.hpp - LogicalQuantifier: Quantified logical aggregation over `reduce_axes`: AllCount = number of true cells (x > 0.5), AllExist = 1 if any cell is true.
#pragma once
#include <magic_enum/magic_enum.hpp>
#include "logds/AGREE/computation_graph/components/nodes/op_node.hpp"

namespace logds::AGREE {

/**
 * Quantified logical aggregation over `reduce_axes`: AllCount = number of true cells (x > 0.5), AllExist = 1 if any cell is true.
 * Backward: INTENTIONAL straight-through estimator (the upstream gradient is passed through to every input
 * cell), the standard relaxation of a discrete quantifier. Kept as in Python.
 * DISCREPANCY[D5]:
 * * static_shape_inference read `input_shapes[1]` (IndexError, the reduce axes are not an input); parameter-aware now.
 * * forward() did not return the output, and for AllCount over several axes it re-binarised the running
 * COUNT (`where(res, 1, 0)`) before the next axis, so counts were lost. The binary mask is built once and the
 * following axes simply keep summing (AllCount) or taking the max (AllExist).
 * * the STE passed the reduced-shape gradient to a full-shape buffer, which only broadcasts correctly for
 * leading-axis reductions; the reduced axes are re-inserted first.
 */
// at namespace scope, not nested in the class template: magic_enum cannot reflect enums of a class template with clang-based compilers (icx/icpx)
enum class QuantifierAggregationMode : std::uint8_t { AllCount, AllExist };
template <class A>
class QuantifierAggregationOp final : public OpCRTP<QuantifierAggregationOp<A>, A> {
public:
    static constexpr std::string_view kName = "LogicalQuantifier";
    static constexpr std::array<std::pair<std::string_view, std::string_view>, 1> kChoices{std::pair<std::string_view, std::string_view>{"mode", "AllCount|AllExist"}};   // accepted spellings (catalog.hpp: the GUI's suggestions)
    static inline const OpParams kDefaults{
        {"mode", "AllCount"},
        {"reduce_axes", std::vector<std::int64_t>{0}},
    };
    using Base = OpCRTP<QuantifierAggregationOp<A>, A>;
    using typename Base::BackendPtr;
    using typename Base::TensorPtr;

    using Mode = QuantifierAggregationMode;
    // the text is parsed ONCE here (the edge); everything else branches on the enumerator
    static Mode parse_mode(const std::string& text) {
        const auto m = magic_enum::enum_cast<Mode>(text, magic_enum::case_insensitive);
        if (!m) throw std::invalid_argument(std::format("LogicalQuantifier: modalità '{}' non supportata (AllCount|AllExist).", text));
        return *m;
    }

    QuantifierAggregationOp(std::string name, std::vector<TensorPtr> inputs, BackendPtr backend, const OpParams& p = {})
        : Base(std::move(name), std::move(inputs), std::move(backend), p),
          mode_(parse_mode(this->params_.get_string("mode", "AllCount"))),
          reduce_(this->params_.get_ints("reduce_axes", {0})) {}

    static Shape static_shape_inference([[maybe_unused]] const std::vector<Shape>& s, [[maybe_unused]] const OpParams& P) {
        detail::require_arity(s, 1, "LogicalQuantifier");
        const Shape& sh = s[0];
        std::vector<bool> drop(sh.size(), false);
        for (auto a : P.get_ints("reduce_axes", {0})) drop[detail::axis_of(a, sh.size(), "LogicalQuantifier")] = true;
        Shape out;
        for (std::size_t i = 0; i < sh.size(); ++i)
            if (!drop[i]) out.push_back(sh[i]);
        return out;
    }

    // a Coo input: the count / existence of the stored cells > 0.5 per output cell, straight into the dense result (absent cells are zeros, never > 0.5; a NaN is not > 0.5 either: exact for any values)
    bool sparse_forward() {
        if constexpr (LayoutOps<A>::kSparse) {
            if (this->b().inplace()) return false;
            const coo::Coo* c = LayoutOps<A>::facet(*this->inputs_[0]);
            if (!c) return false;
            const int rank = static_cast<int>(c->dims.size());
            std::vector<bool> drop(rank, false);
            for (auto a : reduce_) drop[normalize_axis(static_cast<int>(a), rank)] = true;
            auto r = sparse_ew::reduce_coo(*c, drop, mode_ == Mode::AllCount ? sparse_ew::ReduceKind::CountGt : sparse_ew::ReduceKind::AnyGt);
            if (!r) return false;
            this->output_->set_data(*r);
            layout_stats().sparse_fwd.fetch_add(1, std::memory_order_relaxed);
            return true;
        }
        return false;
    }
    bool accepts_coo() const override { return true; }
    std::uint32_t accepts_mask() const override { return layout_bit(Layout::Coo); }

    const TensorPtr& forward() override {
        [[maybe_unused]] auto& b = this->b();
        [[maybe_unused]] auto x = [this](std::size_t i) -> const A& { return this->data_of(i); };
        [[maybe_unused]] auto sig = [this](const A& v) { return this->safe_sigmoid(v); };
        [[maybe_unused]] auto sp = [this](const A& v) { return this->safe_softplus(v); };
        [[maybe_unused]] auto& out_t = *this->output_;
        if (sparse_forward()) return this->output_;
        A res = b.gts(x(0), 0.5);  // implicit cell predicate: "active / true" values
        const int rank = static_cast<int>(b.shape(res).size());
        std::vector<int> axes;
        for (auto a : reduce_) axes.push_back(normalize_axis(static_cast<int>(a), rank));
        std::sort(axes.begin(), axes.end(), std::greater<>());
        for (int axis : axes) res = mode_ == Mode::AllCount ? b.sum(res, axis, false) : b.max(res, axis, false);
        out_t.set_data(res);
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
        int rank;
        if constexpr (LayoutOps<A>::kSparse) rank = static_cast<int>(LayoutOps<A>::shape_of(*in[0]).size());   // the shape alone: a Coo input is not densified
        else rank = static_cast<int>(b.shape(val(0)).size());
        std::vector<int> axes;
        for (auto a : reduce_) axes.push_back(normalize_axis(static_cast<int>(a), rank));
        std::sort(axes.begin(), axes.end());  // ascending: each re-inserted axis lands at its original index
        A g = up;
        for (int axis : axes) g = b.expand_dims(g, axis);
        acc(*in[0], g);
    }

private:
    Mode mode_;
    std::vector<std::int64_t> reduce_;
};

inline const AutoRegisterOp<QuantifierAggregationOp> auto_register_logicalquantifier{};

}  // namespace logds::AGREE
