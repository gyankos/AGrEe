// PermuteAxesOp.hpp - Permute: Axis permutation (generalised transpose). Backward applies the inverse permutation.
#pragma once
#include "logds/AGREE/computation_graph/components/nodes/op_node.hpp"

namespace logds::AGREE {

/**
 * Axis permutation (generalised transpose). Backward applies the inverse permutation.
 * DISCREPANCY[D6/D1]: Python read `input_shapes[1]` for the permutation (IndexError, both at construction and in the
 * dry run) and forward() did not return the output. (The previous NameError on `np.argsort` is gone: the current
 * ops.py now imports numpy.)
 */
template <class A>
class PermuteAxesOp final : public OpCRTP<PermuteAxesOp<A>, A> {
public:
    static constexpr std::string_view kName = "Permute";
    static inline const OpParams kDefaults{
        {"permutation", std::vector<std::int64_t>{}},
    };
    static constexpr std::array<std::string_view, 1> kRequired{"permutation"};
    using Base = OpCRTP<PermuteAxesOp<A>, A>;
    using typename Base::BackendPtr;
    using typename Base::TensorPtr;

    PermuteAxesOp(std::string name, std::vector<TensorPtr> inputs, BackendPtr backend, const OpParams& p = {})
        : Base(std::move(name), std::move(inputs), std::move(backend), p),
          perm_(this->params_.get_ints("permutation", {})) {
    }

    static Shape static_shape_inference([[maybe_unused]] const std::vector<Shape>& s, [[maybe_unused]] const OpParams& P) {
        detail::require_arity(s, 1, "Permute");
        const auto perm = P.get_ints("permutation", {});
        if (perm.size() != s[0].size())
            throw ShapeValidationError(std::format("Permute: {} assi nella permutazione ma il tensore ha rango {}.", perm.size(), s[0].size()));
        std::vector<bool> seen(perm.size(), false);
        Shape out;
        for (auto a : perm) {
            const int ax = detail::axis_of(a, s[0].size(), "Permute");
            if (seen[ax]) throw ShapeValidationError("Permute: asse ripetuto nella permutazione.");
            seen[ax] = true;
            out.push_back(s[0][ax]);
        }
        return out;
    }

    bool index_map() const override { return true; }
    std::shared_ptr<coo::Coo> map_coo(const coo::Coo& c) const override {
        const int rank = static_cast<int>(perm_.size()); std::vector<int> p(rank);
        for (int i = 0; i < rank; ++i) p[i] = normalize_axis(static_cast<int>(perm_[i]), rank);
        return sparse_ew::permute_coo(c, p);
    }
    std::shared_ptr<coo::Coo> unmap_coo(const coo::Coo& up, [[maybe_unused]] const coo::Dims& in_dims) const override {
        const int rank = static_cast<int>(perm_.size()); std::vector<int> inverse(rank);
        for (int i = 0; i < rank; ++i) inverse[normalize_axis(static_cast<int>(perm_[i]), rank)] = i;
        return sparse_ew::permute_coo(up, inverse);
    }
    const TensorPtr& forward() override {
        [[maybe_unused]] auto& b = this->b();
        [[maybe_unused]] auto x = [this](std::size_t i) -> const A& { return this->data_of(i); };
        [[maybe_unused]] auto sig = [this](const A& v) { return this->safe_sigmoid(v); };
        [[maybe_unused]] auto sp = [this](const A& v) { return this->safe_softplus(v); };
        [[maybe_unused]] auto& out_t = *this->output_;
        std::vector<int> axes(perm_.begin(), perm_.end());
        if (this->sparse_index_forward()) return this->output_;
        out_t.set_data(b.permute(x(0), axes));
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
        const int rank = static_cast<int>(perm_.size());
        std::vector<int> inverse(rank);
        for (int i = 0; i < rank; ++i) inverse[normalize_axis(static_cast<int>(perm_[i]), rank)] = i;
        acc(*in[0], b.permute(up, inverse));
    }

private:
    std::vector<std::int64_t> perm_;
};

inline const AutoRegisterOp<PermuteAxesOp> auto_register_permute{};

}  // namespace logds::AGREE
