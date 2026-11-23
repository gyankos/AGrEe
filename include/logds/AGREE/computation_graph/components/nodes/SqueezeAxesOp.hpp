// SqueezeAxesOp.hpp - Squeeze: Removes a unit axis. Backward re-inserts it.
#pragma once
#include "logds/AGREE/computation_graph/components/nodes/op_node.hpp"

namespace logds::AGREE {

/**
 * Removes a unit axis. Backward re-inserts it.
 * DISCREPANCY[D1/D8]: static_shape_inference read `input_shapes[1]` (IndexError); backward called
 * `backend.expand_dims`, which the Python backends do not define.
 */
template <class A>
class SqueezeAxesOp final : public OpCRTP<SqueezeAxesOp<A>, A> {
public:
    static constexpr std::string_view kName = "Squeeze";
    static inline const OpParams kDefaults{
        {"axis", 0},
    };
    static constexpr std::array<std::string_view, 1> kRequired{"axis"};
    using Base = OpCRTP<SqueezeAxesOp<A>, A>;
    using typename Base::BackendPtr;
    using typename Base::TensorPtr;

    SqueezeAxesOp(std::string name, std::vector<TensorPtr> inputs, BackendPtr backend, const OpParams& p = {})
        : Base(std::move(name), std::move(inputs), std::move(backend), p),
          axis_(this->params_.get_int("axis", 0)) {
    }

    static Shape static_shape_inference([[maybe_unused]] const std::vector<Shape>& s, [[maybe_unused]] const OpParams& P) {
        detail::require_arity(s, 1, "Squeeze");
        Shape out = s[0];
        const int ax = detail::axis_of(P.get_int("axis", 0), out.size(), "Squeeze");
        if (is_int(out[ax]) && std::get<std::int64_t>(out[ax]) != 1)
            throw ShapeValidationError(std::format("Squeeze: l'asse {} ha dimensione {} (!= 1).", ax, plain(out[ax])));
        out.erase(out.begin() + ax);
        return out;
    }

    bool index_map() const override { return true; }
    std::shared_ptr<coo::Coo> map_coo(const coo::Coo& c) const override {
        const int rank = static_cast<int>(c.dims.size()); const int ax = normalize_axis(static_cast<int>(axis_), rank);
        coo::Dims nd = c.dims; if (nd[static_cast<std::size_t>(ax)] != 1) return nullptr; nd.erase(nd.begin() + ax);
        return sparse_ew::reshape_coo(c, nd);
    }
    std::shared_ptr<coo::Coo> unmap_coo(const coo::Coo& up, const coo::Dims& in_dims) const override { return sparse_ew::reshape_coo(up, in_dims); }
    const TensorPtr& forward() override {
        [[maybe_unused]] auto& b = this->b();
        [[maybe_unused]] auto x = [this](std::size_t i) -> const A& { return this->data_of(i); };
        [[maybe_unused]] auto sig = [this](const A& v) { return this->safe_sigmoid(v); };
        [[maybe_unused]] auto sp = [this](const A& v) { return this->safe_softplus(v); };
        [[maybe_unused]] auto& out_t = *this->output_;
        if (this->sparse_index_forward()) return this->output_;
        out_t.set_data(b.squeeze(x(0), static_cast<int>(axis_)));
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
        if (in[0]->requires_grad) acc(*in[0], b.expand_dims(up, static_cast<int>(axis_)));
    }

private:
    std::int64_t axis_;
};

inline const AutoRegisterOp<SqueezeAxesOp> auto_register_squeeze{};

}  // namespace logds::AGREE
