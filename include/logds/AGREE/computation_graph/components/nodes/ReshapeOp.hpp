// ReshapeOp.hpp - Reshape: Reshape to `new_shape` (one entry may be -1). Backward reshapes the gradient back.
#pragma once
#include "logds/AGREE/computation_graph/components/nodes/op_node.hpp"

namespace logds::AGREE {

/**
 * Reshape to `new_shape` (one entry may be -1). Backward reshapes the gradient back.
 * DISCREPANCY[D1/D11]: static_shape_inference read `input_shapes[1]` (IndexError). The element count is now
 * validated at build time when the input shape is concrete; with a symbolic input a -1 stays as "?".
 */
template <class A>
class ReshapeOp final : public OpCRTP<ReshapeOp<A>, A> {
public:
    static constexpr std::string_view kName = "Reshape";
    static inline const OpParams kDefaults{
        {"new_shape", std::vector<std::int64_t>{}},
    };
    static constexpr std::array<std::string_view, 1> kRequired{"new_shape"};
    using Base = OpCRTP<ReshapeOp<A>, A>;
    using typename Base::BackendPtr;
    using typename Base::TensorPtr;

    ReshapeOp(std::string name, std::vector<TensorPtr> inputs, BackendPtr backend, const OpParams& p = {})
        : Base(std::move(name), std::move(inputs), std::move(backend), p),
          new_shape_(this->params_.get_ints("new_shape", {})) {
    }

    static Shape static_shape_inference([[maybe_unused]] const std::vector<Shape>& s, [[maybe_unused]] const OpParams& P) {
        detail::require_arity(s, 1, "Reshape");
        const auto ns = P.get_ints("new_shape", {});
        std::int64_t total = 1, known = 1;
        bool concrete = true, has_unknown = false;
        for (auto& d : s[0]) {
            if (is_int(d)) total *= std::get<std::int64_t>(d);
            else concrete = false;
        }
        for (auto v : ns) {
            if (v == -1) {
                if (has_unknown) throw ShapeValidationError("Reshape: al piu' un -1 nella nuova forma.");
                has_unknown = true;
            } else known *= v;
        }
        if (concrete && ((!has_unknown && known != total) || (has_unknown && (known == 0 || total % known != 0))))
            throw ShapeValidationError(std::format("Reshape: impossibile rimodellare {} in {}.", repr(s[0]), repr(ns)));
        Shape out;
        for (auto v : ns) {
            if (v != -1) out.emplace_back(v);
            else if (concrete) out.emplace_back(total / known);
            else out.emplace_back(std::string("?"));
        }
        return out;
    }

    bool index_map() const override { return true; }
    std::shared_ptr<coo::Coo> map_coo(const coo::Coo& c) const override {
        coo::Dims nd(new_shape_.begin(), new_shape_.end()); std::int64_t known = 1; int unk = -1;
        for (std::size_t i = 0; i < nd.size(); ++i) { if (nd[i] == -1) unk = static_cast<int>(i); else known *= nd[i]; }
        if (unk >= 0) { if (known == 0) return nullptr; nd[static_cast<std::size_t>(unk)] = static_cast<std::int64_t>(c.numel()) / known; }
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
        out_t.set_data(b.reshape(x(0), IntShape(new_shape_.begin(), new_shape_.end())));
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
        if (in[0]->requires_grad) acc(*in[0], b.reshape(up, b.shape(val(0))));
    }

private:
    std::vector<std::int64_t> new_shape_;
};

inline const AutoRegisterOp<ReshapeOp> auto_register_reshape{};

}  // namespace logds::AGREE
