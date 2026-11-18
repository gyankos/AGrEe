// LinearOp.hpp - Linear: Affine map Y = X . W + B (X [B, In], W [In, Out], B [1, Out]).
#pragma once
#include "logds/AGREE/computation_graph/components/nodes/op_node.hpp"

namespace logds::AGREE {

/**
 * Affine map Y = X . W + B (X [B, In], W [In, Out], B [1, Out]).
 */
template <class A>
class LinearOp final : public OpCRTP<LinearOp<A>, A> {
public:
    static constexpr std::string_view kName = "Linear";
    static inline const OpParams kDefaults{
        {"eps", 1e-4},
    };
    using Base = OpCRTP<LinearOp<A>, A>;
    using typename Base::BackendPtr;
    using typename Base::TensorPtr;

    LinearOp(std::string name, std::vector<TensorPtr> inputs, BackendPtr backend, const OpParams& p = {})
        : Base(std::move(name), std::move(inputs), std::move(backend), p) {
    }

    static Shape static_shape_inference([[maybe_unused]] const std::vector<Shape>& s, [[maybe_unused]] const OpParams& P) {
        detail::require_arity(s, 3, "Un livello lineare");
        const Shape &sh_x = s[0], &sh_w = s[1], &sh_b = s[2];
        if (is_int(detail::dim(sh_x, 1)) && is_int(detail::dim(sh_w, 0)))
            if (sh_x[1] != sh_w[0])
                throw ShapeValidationError(std::format("Incompatibilità Prodotto: colonne di X ({}) != righe di W ({}).", plain(sh_x[1]), plain(sh_w[0])));
        if (is_int(detail::dim(sh_b, 1)) && is_int(detail::dim(sh_w, 1)))
            if (sh_b[1] != sh_w[1])
                throw ShapeValidationError(std::format("Incompatibilità Bias: colonne del Bias ({}) != colonne di W ({}).", plain(sh_b[1]), plain(sh_w[1])));
        return Shape{sh_x[0], detail::dim(sh_w, 1)};
    }

    const TensorPtr& forward() override {
        [[maybe_unused]] auto& b = this->b();
        [[maybe_unused]] auto x = [this](std::size_t i) -> const A& { return this->data_of(i); };
        [[maybe_unused]] auto sig = [this](const A& v) { return this->safe_sigmoid(v); };
        [[maybe_unused]] auto sp = [this](const A& v) { return this->safe_softplus(v); };
        [[maybe_unused]] auto& out = this->output_->data;
        if (b.inplace()) {  // JIT mode: GEMM straight into the persistent output buffer, bias added in place
            if (!out) out.emplace();
            b.gemm(*out, x(0), x(1), false, false, 0.0);
            b.add_(*out, x(2));
        } else {
            out = b.add(b.dot(x(0), x(1)), x(2));
        }
        return this->output_;
    }

    // JIT epilogue fusion (FusedChainOp): the GEMM alone (no bias), and the bias separately for the fallback. forward() == gemm_only() + add_bias().
    A& gemm_only() { return gemm_into(this->output_->data); }
    // the same GEMM into any buffer (a shared scratch when nothing reads the pre-activation afterwards)
    A& gemm_into(std::optional<A>& out) {
        auto& b = this->b();
        if (!out) out.emplace();
        b.gemm(*out, this->data_of(0), this->data_of(1), false, false, 0.0);
        return *out;
    }
    const A& input_value(std::size_t i) const { return this->data_of(i); }
    const A& bias() const { return this->data_of(2); }
    void add_bias() { this->b().add_(*this->output_->data, this->data_of(2)); }

    void backward([[maybe_unused]] const A& up) override {
        [[maybe_unused]] auto& b = this->b();
        [[maybe_unused]] auto& in = this->inputs_;
        [[maybe_unused]] auto val = [&](std::size_t i) -> const A& { return value_of(in[i]->data, "input"); };
        [[maybe_unused]] auto yv = [this]() -> const A& { return value_of(this->output_->data, "output"); };
        [[maybe_unused]] auto acc = [this](Tensor<A>& t, const A& g) { this->accumulate_grad(t, g); };
        [[maybe_unused]] auto sig = [this](const A& v) { return this->safe_sigmoid(v); };
        [[maybe_unused]] auto spd = [this](const A& v) { return this->safe_softplus_derivative(v); };
        auto &X = *in[0], &W = *in[1], &B = *in[2];
        // JIT mode with an infinite contribution clip: dW += Xt.up and dX += up.Wt accumulate inside the GEMM (beta = 1), no temporaries.
        const bool direct = b.inplace() && std::isinf(this->clip_.contribution);
        // a stale gradient buffer (logically zero) is overwritten by the first GEMM (beta = 0) instead of being cleared and added to
        auto grad_buffer = [&b](Tensor<A>& t, double& beta) -> A& {
            if (!t.grad) {
                t.grad = b.zeros_like(value_of(t.data, "input"));
                t.grad_stale = false;
            }
            beta = t.grad_stale ? 0.0 : 1.0;
            t.grad_stale = false;
            return *t.grad;
        };
        double beta = 1.0;
        if (W.requires_grad) {
            if (direct) { A& gw = grad_buffer(W, beta); b.gemm(gw, val(0), up, true, false, beta); }
            else acc(W, b.matmul_t(val(0), up, true, false));
        }
        if (B.requires_grad) acc(B, b.sum(up, 0, true));
        if (X.requires_grad) {
            if (direct) { A& gx = grad_buffer(X, beta); b.gemm(gx, up, val(1), false, true, beta); }
            else acc(X, b.matmul_t(up, val(1), false, true));
        }
    }
};

inline const AutoRegisterOp<LinearOp> auto_register_linear{};

}  // namespace logds::AGREE
