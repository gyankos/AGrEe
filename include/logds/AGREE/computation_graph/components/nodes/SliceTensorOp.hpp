// SliceTensorOp.hpp - Slice: Slice [start, end) along `dim`. Backward re-embeds the upstream gradient into a zero tensor.
#pragma once
#include "logds/AGREE/computation_graph/components/nodes/op_node.hpp"

namespace logds::AGREE {

/**
 * Slice [start, end) along `dim`. Backward re-embeds the upstream gradient into a zero tensor.
 * DISCREPANCY[D1/D7]: the current Python fixes the construction-time shape through a "Slice" special case in
 * TapeBuilder.add_operation (static_shape_inference_with_kwargs), but check_compliance_before_forward still calls the
 * parameter-less fallback static_shape_inference, i.e. dim=0, start=0, end=1, so the dry run propagates a WRONG
 * geometry for every other slice (e.g. dim=1, start=1, end=2 is checked as a slice of axis 0). Here the shape inference
 * is parameter-aware everywhere (construction AND dry run), with no special case in the builder; negative bounds are
 * accepted when the dimension is concrete. The class default is end=1 (what the builder used; the class itself said
 * end=0). Backward is implemented with concat(zeros, up, zeros), since value-semantic backends have no slice-assignment.
 */
template <class A>
class SliceTensorOp final : public OpCRTP<SliceTensorOp<A>, A> {
public:
    static constexpr std::string_view kName = "Slice";
    static inline const OpParams kDefaults{
        {"dim", 0},
        {"start", 0},
        {"end", 1},
    };
    using Base = OpCRTP<SliceTensorOp<A>, A>;
    using typename Base::BackendPtr;
    using typename Base::TensorPtr;

    SliceTensorOp(std::string name, std::vector<TensorPtr> inputs, BackendPtr backend, const OpParams& p = {})
        : Base(std::move(name), std::move(inputs), std::move(backend), p),
          dim_(this->params_.get_int("dim", 0)),
          start_(this->params_.get_int("start", 0)),
          end_(this->params_.get_int("end", 1)) {
    }

    static Shape static_shape_inference([[maybe_unused]] const std::vector<Shape>& s, [[maybe_unused]] const OpParams& P) {
        detail::require_arity(s, 1, "Slice");
        Shape out = s[0];
        const int dim = detail::axis_of(P.get_int("dim", 0), s[0].size(), "Slice");
        std::int64_t start = P.get_int("start", 0), end = P.get_int("end", 1), len = 0;
        if (is_int(s[0][dim])) {
            const std::int64_t n = std::get<std::int64_t>(s[0][dim]);
            if (start < 0) start += n;
            if (end < 0) end += n;
            start = std::clamp<std::int64_t>(start, 0, n);
            end = std::clamp<std::int64_t>(end, start, n);
            len = end - start;
        } else {
            if (start < 0 || end < 0 || end < start) throw ShapeValidationError("Slice: su una dimensione simbolica servono limiti non negativi con end >= start.");
            len = end - start;
        }
        out[dim] = len;
        return out;
    }

    bool index_map() const override { return true; }
    // normalised [start, end) of the sliced axis for an input with extent n (the same clamping as the dense backward)
    void bounds(std::int64_t n, std::int64_t& start, std::int64_t& end) const {
        start = start_; end = end_; if (start < 0) start += n; if (end < 0) end += n;
        start = std::clamp<std::int64_t>(start, 0, n); end = std::clamp<std::int64_t>(end, start, n);
    }
    std::shared_ptr<coo::Coo> map_coo(const coo::Coo& c) const override {
        const int d = normalize_axis(static_cast<int>(dim_), static_cast<int>(c.dims.size())); std::int64_t s, e; bounds(c.dims[static_cast<std::size_t>(d)], s, e);
        return sparse_ew::slice_coo(c, d, s, e);
    }
    std::shared_ptr<coo::Coo> unmap_coo(const coo::Coo& up, const coo::Dims& in_dims) const override {
        const int d = normalize_axis(static_cast<int>(dim_), static_cast<int>(in_dims.size())); std::int64_t s, e; bounds(in_dims[static_cast<std::size_t>(d)], s, e);
        return sparse_ew::unslice_coo(up, in_dims, d, s);
    }
    const TensorPtr& forward() override {
        [[maybe_unused]] auto& b = this->b();
        [[maybe_unused]] auto x = [this](std::size_t i) -> const A& { return this->data_of(i); };
        [[maybe_unused]] auto sig = [this](const A& v) { return this->safe_sigmoid(v); };
        [[maybe_unused]] auto sp = [this](const A& v) { return this->safe_softplus(v); };
        [[maybe_unused]] auto& out_t = *this->output_;
        if (this->sparse_index_forward()) return this->output_;
        out_t.set_data(b.slice(x(0), static_cast<int>(dim_), start_, end_));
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
        const IntShape full = b.shape(val(0));
        const int dim = normalize_axis(static_cast<int>(dim_), static_cast<int>(full.size()));
        std::int64_t start = start_, end = end_;
        if (start < 0) start += full[dim];
        if (end < 0) end += full[dim];
        start = std::clamp<std::int64_t>(start, 0, full[dim]);
        end = std::clamp<std::int64_t>(end, start, full[dim]);
        std::vector<A> parts;
        if (start > 0) { IntShape sh = full; sh[dim] = start; parts.push_back(b.zeros(sh)); }
        parts.push_back(up);
        if (end < full[dim]) { IntShape sh = full; sh[dim] = full[dim] - end; parts.push_back(b.zeros(sh)); }
        acc(*in[0], parts.size() == 1 ? parts[0] : b.concat(parts, dim));
    }

private:
    std::int64_t dim_;
    std::int64_t start_;
    std::int64_t end_;
};

inline const AutoRegisterOp<SliceTensorOp> auto_register_slice{};

}  // namespace logds::AGREE
