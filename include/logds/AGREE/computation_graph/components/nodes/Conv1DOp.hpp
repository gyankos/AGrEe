// Conv1DOp.hpp - Conv1D: Valid 1-D convolution reduced to a matrix product over channels: Y = X . K, X [B, Cin], K [Cin, Cout].
#pragma once
#include "logds/AGREE/computation_graph/components/nodes/op_node.hpp"

namespace logds::AGREE {

/**
 * Valid 1-D convolution reduced to a matrix product over channels: Y = X . K, X [B, Cin], K [Cin, Cout].
 * `eps` is accepted for signature parity with Python and is unused there too.
 */
template <class A>
class Conv1DOp final : public OpCRTP<Conv1DOp<A>, A> {
public:
    static constexpr std::string_view kName = "Conv1D";
    static inline const OpParams kDefaults{
        {"eps", 1e-4},
    };
    using Base = OpCRTP<Conv1DOp<A>, A>;
    using typename Base::BackendPtr;
    using typename Base::TensorPtr;

    Conv1DOp(std::string name, std::vector<TensorPtr> inputs, BackendPtr backend, const OpParams& p = {})
        : Base(std::move(name), std::move(inputs), std::move(backend), p) {
    }

    static Shape static_shape_inference([[maybe_unused]] const std::vector<Shape>& s, [[maybe_unused]] const OpParams& P) {
        detail::require_arity(s, 2, "Conv1D");
        const Shape &sh_x = s[0], &sh_k = s[1];
        if (is_int(detail::dim(sh_x, 1)) && is_int(detail::dim(sh_k, 0)))
            if (sh_x[1] != sh_k[0])
                throw ShapeValidationError(std::format("Incompatibilità Convoluzione: canali di X ({}) != canali Kernel ({}).", plain(sh_x[1]), plain(sh_k[0])));
        return Shape{sh_x[0], detail::dim(sh_k, 1)};
    }

    const TensorPtr& forward() override {
        [[maybe_unused]] auto& b = this->b();
        [[maybe_unused]] auto x = [this](std::size_t i) -> const A& { return this->data_of(i); };
        [[maybe_unused]] auto sig = [this](const A& v) { return this->safe_sigmoid(v); };
        [[maybe_unused]] auto sp = [this](const A& v) { return this->safe_softplus(v); };
        [[maybe_unused]] auto& out = this->output_->data;
        if (b.inplace()) {  // JIT mode: GEMM straight into the persistent output buffer
            if (!out) out.emplace();
            b.gemm(*out, x(0), x(1), false, false, 0.0);
        } else {
            out = b.dot(x(0), x(1));
        }
        return this->output_;
    }

    void backward([[maybe_unused]] const A& up) override {
        [[maybe_unused]] auto& b = this->b();
        [[maybe_unused]] auto& in = this->inputs_;
        [[maybe_unused]] auto val = [&](std::size_t i) -> const A& { return value_of(in[i]->data, "input"); };
        [[maybe_unused]] auto yv = [this]() -> const A& { return value_of(this->output_->data, "output"); };
        [[maybe_unused]] auto acc = [this](Tensor<A>& t, const A& g) { this->accumulate_grad(t, g); };
        [[maybe_unused]] auto sig = [this](const A& v) { return this->safe_sigmoid(v); };
        [[maybe_unused]] auto spd = [this](const A& v) { return this->safe_softplus_derivative(v); };
        auto &X = *in[0], &K = *in[1];
        if (b.inplace()) {  // JIT mode: GEMM-accumulate into the gradient buffers when the contribution clip is off, else transposed GEMM without copies
            const bool direct = std::isinf(this->clip_.contribution);
            auto grad_buffer = [&b](Tensor<A>& t, double& beta) -> A& {  // stale (logically zero) buffer: first GEMM overwrites it (beta = 0)
                if (!t.grad) {
                    t.grad = b.zeros_like(value_of(t.data, "input"));
                    t.grad_stale = false;
                }
                beta = t.grad_stale ? 0.0 : 1.0;
                t.grad_stale = false;
                return *t.grad;
            };
            double beta = 1.0;
            if (K.requires_grad) {
                if (direct) { A& gk = grad_buffer(K, beta); b.gemm(gk, val(0), up, true, false, beta); }
                else acc(K, b.matmul_t(val(0), up, true, false));
            }
            if (X.requires_grad) {
                if (direct) { A& gx = grad_buffer(X, beta); b.gemm(gx, up, val(1), false, true, beta); }
                else acc(X, b.matmul_t(up, val(1), false, true));
            }
            return;
        }
        if (K.requires_grad) acc(K, b.dot(b.transpose(val(0)), up));
        if (X.requires_grad) acc(X, b.dot(up, b.transpose(val(1))));
    }
};

inline const AutoRegisterOp<Conv1DOp> auto_register_conv1d{};

}  // namespace logds::AGREE
