// FusedPointwiseOp.hpp - single-loop kernel for  [Linear] -> unary element-wise op -> ... -> unary element-wise op.
//
// This is the "pointwise + GEMM-epilogue" fusion of PyTorch/NNC, for the std backend (NdVec):
//   * forward: ONE loop. Every stage is a scalar function of float, so no intermediate tensor is ever allocated; with a
//     Linear head the bias add and the whole activation chain run in the epilogue of the matmul loop (one write of the
//     output instead of 2 + k temporaries);
//   * backward: ONE loop. Only the entry value (the pre-activation z of the Linear, or the external input) is kept;
//     the intermediate values of the chain are recomputed per element (cheap, and it saves the memory traffic), and
//     the gradient goes through the stages with exactly the same clipping as the un-fused tape (contribution clipped
//     to +-2 by accumulate_grad, node gradient clipped to +-5 by run_backward). Linear's dW, db, dX are then computed
//     from that gradient with the SAME matmul / sum used by LinearOp.
//
// Every scalar expression reproduces, operation for operation, the float arithmetic of the NdVec implementation of the
// original operators (same order, same float constants, same std:: functions), so the result is bit-identical to the
// un-fused graph; test_jit checks it with tolerance 0.
//
// Eligible stages: Sigmoid, Tanh, ReLU, LeakyReLU, SiLU, GELU, Square, Exp, Exp2, Sqrt, Log, Log2, Log10, Abs, Clip,
// ScalarAlgebra (ADD / SUB / MUL).
// Reductions and normalisations are deliberately NOT fused (their backward couples elements).
#pragma once
#include "logds/AGREE/utilities/simd_pragma.hpp"
#include <array>
#include <cmath>
#include <optional>
#include <unordered_map>
#include <unordered_set>

#include "logds/AGREE/computation_graph/components/nodes/maths/activations.hpp"
#include "logds/AGREE/computation_graph/components/nodes/maths/dense_kernels.hpp"
#include "logds/AGREE/computation_graph/components/nodes/op_node.hpp"

namespace logds::AGREE {

template <class A>
class FusedPointwiseOp final : public OpNode<A> {
public:
    using Base = OpNode<A>;
    using typename Base::BackendPtr;
    using typename Base::TensorPtr;
    using OpPtr = std::shared_ptr<OpNode<A>>;

    enum class Kind { Sigmoid, Tanh, ReLU, Leaky, SiLU, GELU, Square, AddS, MulS, SubS, RSubS, Exp, Exp2, Sqrt, Log, Log2, Log10, Abs, Clip };
    struct Stage {
        Kind kind;
        float p = 0.f;  // scalar / slope / lower bound, already rounded to float like the backend does
        float q = 0.f;  // upper bound (Clip)
    };
    static constexpr std::size_t kMaxStages = 12;

    // nullopt if the operator is not a supported element-wise stage.
    static std::optional<Stage> stage_of(const OpNode<A>& op) {
        const std::string t(op.type_name());
        if (t == "Sigmoid") return Stage{Kind::Sigmoid};
        if (t == "Tanh") return Stage{Kind::Tanh};
        if (t == "ReLU") return Stage{Kind::ReLU};
        if (t == "SiLU") return Stage{Kind::SiLU};
        if (t == "GELU") return Stage{Kind::GELU};
        if (t == "Square") return Stage{Kind::Square};
        if (t == "Exp") return Stage{Kind::Exp};
        if (t == "Exp2") return Stage{Kind::Exp2};
        if (t == "Sqrt") return Stage{Kind::Sqrt};
        if (t == "Log") return Stage{Kind::Log};
        if (t == "Log2") return Stage{Kind::Log2};
        if (t == "Log10") return Stage{Kind::Log10};
        if (t == "Abs") return Stage{Kind::Abs};
        if (t == "Clip")
            return Stage{Kind::Clip, static_cast<float>(op.effective_params().get_double("min_val", -1.0)),
                         static_cast<float>(op.effective_params().get_double("max_val", 1.0))};
        if (t == "LeakyReLU") return Stage{Kind::Leaky, static_cast<float>(op.effective_params().get_double("alpha", 0.01))};
        if (t == "ScalarAlgebra") {
            const auto& P = op.effective_params();
            const std::string mode = P.get_string("mode", "MUL");
            const double s = P.get_double("scalar", 1.0);
            if (mode == "ADD") return Stage{Kind::AddS, static_cast<float>(s)};
            if (mode == "MUL") return Stage{Kind::MulS, static_cast<float>(s)};
            if (mode == "SUB") return P.get_bool("lhs", true) ? Stage{Kind::SubS, static_cast<float>(-s)} : Stage{Kind::RSubS, static_cast<float>(s)};
        }
        return std::nullopt;
    }

    // Heads other than Linear run as the original operator (its own forward/backward) and only the stages
    // behind them are fused: the epilogue of EinsteinSum / Conv1D.
    static bool is_generic_head(const std::string& type) { return type == "EinsteinSum" || type == "Conv1D"; }
    static bool is_head(const std::string& type) { return type == "Linear" || is_generic_head(type); }

    // `ops`: [Linear | EinsteinSum | Conv1D]? then >= 1 element-wise stages, execution order; the last one is the exit.
    FusedPointwiseOp(std::string name, std::vector<OpPtr> ops, BackendPtr backend)
        : Base(std::move(name), external_inputs(ops), std::move(backend), ops.back()->output_shape(), OpParams{{"components", describe(ops)}}),
          ops_(std::move(ops)),
          type_("FusedPointwise[" + describe(ops_) + "]") {
        const std::string head = std::string(ops_.front()->type_name());
        linear_ = head == "Linear";
        generic_ = is_generic_head(head);
        for (std::size_t k = (linear_ || generic_) ? 1 : 0; k < ops_.size(); ++k) {
            auto s = stage_of(*ops_[k]);
            if (!s) throw std::invalid_argument("FusedPointwiseOp: operatore non fondibile " + std::string(ops_[k]->type_name()));
            stages_.push_back(*s);
        }
        if (stages_.empty() || stages_.size() > kMaxStages) throw std::invalid_argument("FusedPointwiseOp: numero di stadi non valido");
        this->output_ = ops_.back()->output();
    }

    std::string_view type_name() const override { return type_; }

    Shape infer_output_shape(const std::vector<Shape>& input_shapes) const override {
        std::unordered_map<const Tensor<A>*, Shape> known;
        for (std::size_t i = 0; i < this->inputs_.size(); ++i) known[this->inputs_[i].get()] = input_shapes.at(i);
        Shape last;
        for (auto& op : ops_) {
            std::vector<Shape> in;
            for (auto& t : op->inputs()) {
                auto it = known.find(t.get());
                in.push_back(it != known.end() ? it->second : t->shape_prototype);
            }
            last = op->infer_output_shape(in);
            known[op->output().get()] = last;
        }
        return last;
    }

    const TensorPtr& forward() override {
        std::vector<float> out;
        IntShape shape;
        if (linear_) {
            const A& x = this->data_of(0);
            const A& w = this->data_of(1);
            const A& bias = this->data_of(2);
            const std::int64_t M = x.shape()[0], K = x.shape()[1], N = w.shape()[1];
            const float *px = x.values().data(), *pw = w.values().data(), *pb = bias.values().data();
            const std::int64_t bs0 = bias.shape()[0] == 1 ? 0 : N;  // bias is (1,N) (broadcast) or (M,N)
            // z = x.w through the SAME sgemm the un-fused LinearOp uses (bitwise equal pre-activation); then the bias is added in place
            // (z_ is a persistent buffer: the backward needs it) and the whole activation chain runs block-wise from z_ into `out`.
            z_.resize(static_cast<std::size_t>(M * N));
            out.resize(static_cast<std::size_t>(M * N));
            kernels::sgemm(false, false, static_cast<std::size_t>(M), static_cast<std::size_t>(N), static_cast<std::size_t>(K), px, pw, z_.data(), 0.f);
            float* pz = z_.data();
            kernels::for_each_row(static_cast<std::size_t>(M), static_cast<std::size_t>(N), [&](std::size_t i) {
                float* zr = pz + i * static_cast<std::size_t>(N);
                const float* br = pb + static_cast<std::int64_t>(i) * bs0;
LOGDS_OMP_SIMD()
                for (std::int64_t j = 0; j < N; ++j) zr[j] = zr[j] + br[j];
            });
            forward_all(pz, out.data(), static_cast<std::size_t>(M * N));
            shape = {M, N};
        } else if (generic_) {
            ops_.front()->forward();  // the head keeps its own kernel; its output is the pre-activation
            const A& z = value_of(ops_.front()->output()->data, "output della testa");
            const auto& v = z.values();
            out.resize(v.size());
            forward_all(v.data(), out.data(), v.size());
            shape = z.shape();
        } else {
            const A& x = this->data_of(0);
            const auto& v = x.values();
            out.resize(v.size());
            forward_all(v.data(), out.data(), v.size());
            shape = x.shape();
        }
        this->output_->data = A(std::move(shape), std::move(out));
        return this->output_;
    }

    void backward(const A& up) override {
        if (!this->output_->requires_grad) return;
        auto& b = this->b();
        const auto& u = up.values();
        const std::size_t n = u.size();
        const float* entry = nullptr;
        if (linear_) entry = z_.data();
        else if (generic_) entry = value_of(ops_.front()->output()->data, "output della testa").values().data();
        else entry = this->data_of(0).values().data();

        std::vector<float> g_entry(n);
        const bool head = linear_ || generic_;
        backward_all(entry, u.data(), g_entry.data(), n, head);
        const IntShape shape = up.shape();
        if (generic_) {  // gradient of the head's output == the `up` the un-fused head receives
            ops_.front()->backward(A(shape, std::move(g_entry)));
            return;
        }
        if (!linear_) {
            auto& X = *this->inputs_[0];
            if (X.requires_grad) this->accumulate_grad(X, A(shape, std::move(g_entry)));  // accumulate_grad clips to +-2
            return;
        }
        const A gz(shape, std::move(g_entry));  // == the `up` the un-fused LinearOp receives
        auto &X = *this->inputs_[0], &W = *this->inputs_[1], &B = *this->inputs_[2];
        if (W.requires_grad) this->accumulate_grad(W, b.matmul_t(value_of(X.data, "input"), gz, true, false));
        if (B.requires_grad) this->accumulate_grad(B, b.sum(gz, 0, true));
        if (X.requires_grad) this->accumulate_grad(X, b.matmul_t(gz, value_of(W.data, "input"), false, true));
    }

    void set_grad_clip(const GradClip& c) override {
        this->clip_ = c;
        c2f_ = static_cast<float>(c.contribution);
        c5f_ = static_cast<float>(c.node);
        for (auto& op : ops_) op->set_grad_clip(c);
    }
    std::vector<const OpNode<A>*> expanded() const override {
        std::vector<const OpNode<A>*> r;
        for (auto& op : ops_) r.push_back(op.get());
        return r;
    }
    const std::vector<OpPtr>& members() const { return ops_; }

private:
    static float clipf(float a, float lo, float hi) { return std::min(std::max(a, lo), hi); }
    static float sigm(float x) { return act::sigmoid(x); }  // safe_sigmoid (shared with the backends, see backends/activations.hpp)
    static float gelu_tanh(float x) { return act::gelu_tanh(x); }
    static constexpr float kSqrt2OverPiF = static_cast<float>(detail::kSqrt2OverPi);
    static constexpr float kLn2F = static_cast<float>(0.6931471805599453);   // std::log(2.0) rounded like muls/divs do
    static constexpr float kLn10F = static_cast<float>(2.302585092994046);   // std::log(10.0)

    [[gnu::always_inline]] static inline float stage_forward(const Stage& s, float x) {
        switch (s.kind) {
            case Kind::Sigmoid: return sigm(x);
            case Kind::Tanh: return act::tanh_safe(x);
            case Kind::ReLU: return x > 0.f ? x : 0.f;
            case Kind::Leaky: return x > 0.f ? x : x * s.p;
            case Kind::SiLU: return x * sigm(x);
            case Kind::GELU: return (x * (gelu_tanh(x) + 1.f)) * 0.5f;
            case Kind::Square: return x * x;
            case Kind::AddS: return x + s.p;
            case Kind::MulS: return x * s.p;
            case Kind::SubS: return x + s.p;  // p = -scalar
            case Kind::RSubS: return s.p - x;
            case Kind::Exp: return act::fast_exp(clipf(x, -15.f, 15.f));
            case Kind::Exp2: return act::fast_exp(x * kLn2F);
            case Kind::Sqrt: return std::sqrt(clipf(x, 1e-6f, 1e12f));
            case Kind::Log: return act::fast_log(clipf(x, 1e-6f, 1e12f));
            case Kind::Log2: return act::fast_log(clipf(x, 1e-6f, 1e12f)) / kLn2F;
            case Kind::Log10: return act::fast_log(clipf(x, 1e-6f, 1e12f)) / kLn10F;
            case Kind::Abs: return !(x < 0.f) ? x : x * -1.f;
            case Kind::Clip: return clipf(x, s.p, s.q);
        }
        return x;
    }
    // local contribution  up * f'(x)  (y = f(x) is given because several derivatives are expressed through it)
    [[gnu::always_inline]] static inline float stage_backward(const Stage& s, float x, float y, float up) {
        switch (s.kind) {
            case Kind::Sigmoid: return up * (y * (1.f - y));
            case Kind::Tanh: return up * (1.f - y * y);
            case Kind::ReLU: return up * (x > 0.f ? 1.f : 0.f);
            case Kind::Leaky: return up * (x > 0.f ? 1.f : s.p);
            case Kind::SiLU: {
                const float sg = sigm(x);
                return up * (sg * ((x * (1.f - sg)) + 1.f));
            }
            case Kind::GELU: {
                const float t = gelu_tanh(x);
                const float sech2 = 1.f - t * t;
                const float d_tanh = (sech2 * (((x * x) * static_cast<float>(3.0 * 0.044715)) + 1.f)) * kSqrt2OverPiF;
                const float local = ((t + 1.f) * 0.5f) + ((x * d_tanh) * 0.5f);
                return up * local;
            }
            case Kind::Square: return up * (x * 2.f);
            case Kind::AddS: return up;
            case Kind::MulS: return up * s.p;
            case Kind::SubS: return up * 1.f;
            case Kind::RSubS: return up * -1.f;
            case Kind::Exp: return up * y;
            case Kind::Exp2: return (up * y) * kLn2F;
            case Kind::Sqrt: {
                const float safe = (y == 0.f) ? 1e-6f : y;
                return up / (safe * 2.f);
            }
            case Kind::Log: return up / clipf(x, 1e-6f, 1e12f);
            case Kind::Log2: return up / (clipf(x, 1e-6f, 1e12f) * kLn2F);
            case Kind::Log10: return up / (clipf(x, 1e-6f, 1e12f) * kLn10F);
            case Kind::Abs: return up * (!(x < 0.f) ? 1.f : -1.f);
            case Kind::Clip: return up * ((1.f - (x < s.p ? 1.f : 0.f)) * (1.f - (x > s.q ? 1.f : 0.f)));
        }
        return up;
    }

    // ---- block-wise execution -------------------------------------------------------------------------------------
    // The chain used to run per element (all stages for one value, a `switch` per stage per element), which the compiler cannot vectorise.
    // Now it runs per BLOCK of kBlock values that stays in L1: stage after stage over the whole block, the `switch` outside the loop and
    // the stage formula known at compile time (dispatch_kind), so every stage loop is a plain vectorised loop. Per element the arithmetic
    // is exactly the scalar stage_forward / stage_backward (bitwise equal results), and nothing but the L1-sized block is written back.
    static constexpr std::size_t kBlock = 1024;

    template <class Fn>
    static void dispatch_kind(Kind k, Fn&& fn) {
        switch (k) {
#define LOGDS_KIND(K) case Kind::K: fn(std::integral_constant<Kind, Kind::K>{}); return;
            LOGDS_KIND(Sigmoid) LOGDS_KIND(Tanh) LOGDS_KIND(ReLU) LOGDS_KIND(Leaky) LOGDS_KIND(SiLU) LOGDS_KIND(GELU) LOGDS_KIND(Square)
            LOGDS_KIND(AddS) LOGDS_KIND(MulS) LOGDS_KIND(SubS) LOGDS_KIND(RSubS) LOGDS_KIND(Exp) LOGDS_KIND(Exp2) LOGDS_KIND(Sqrt)
            LOGDS_KIND(Log) LOGDS_KIND(Log2) LOGDS_KIND(Log10) LOGDS_KIND(Abs) LOGDS_KIND(Clip)
#undef LOGDS_KIND
        }
    }
    static void stage_forward_block(const Stage& s, const float* in, float* out, std::size_t m) {
        dispatch_kind(s.kind, [&](auto K) {
            const Stage st{decltype(K)::value, s.p, s.q};
LOGDS_OMP_SIMD()
            for (std::size_t i = 0; i < m; ++i) out[i] = stage_forward(st, in[i]);
        });
    }
    void forward_block(const float* in, float* out, std::size_t m) const {
        float a[kBlock], bb[kBlock];
        const float* cur = in;
        for (std::size_t k = 0; k < stages_.size(); ++k) {
            float* next = (k + 1 == stages_.size()) ? out : (k % 2 == 0 ? a : bb);
            stage_forward_block(stages_[k], cur, next, m);
            cur = next;
        }
    }
    void forward_all(const float* in, float* out, std::size_t n) const {
        const std::size_t blocks = (n + kBlock - 1) / kBlock;
        kernels::for_each_row(blocks, kBlock, [&](std::size_t blk) {
            const std::size_t lo = blk * kBlock;
            forward_block(in + lo, out + lo, std::min(kBlock, n - lo));
        });
    }
    // g_entry = d(loss)/d(entry) given up = d(loss)/d(exit). Between two stages the un-fused tape applies accumulate_grad
    // (zeros + clip(contribution, +-c2)) and run_backward (clip(zeros + grad, +-c5)); the same is done here per block.
    // `entry_is_node`: the entry is the output of the head node, whose own gradient goes through the same treatment.
    void backward_block(const float* entry, const float* up, float* g_entry, std::size_t m, bool entry_is_node) const {
        const std::size_t S = stages_.size();
        float v[kMaxStages][kBlock];  // v[k] = value entering stage k+1 (v[-1] is `entry`)
        float g[kBlock], c[kBlock];
        const float* x0 = entry;
        for (std::size_t k = 0; k < S; ++k) stage_forward_block(stages_[k], k == 0 ? x0 : v[k - 1], v[k], m);
        std::copy(up, up + m, g);
        const float c2 = c2f_, c5 = c5f_;
        for (std::size_t k = S; k-- > 0;) {
            const float* xin = k == 0 ? x0 : v[k - 1];
            const float* yout = v[k];
            const Stage& s = stages_[k];
            dispatch_kind(s.kind, [&](auto K) {
                const Stage st{decltype(K)::value, s.p, s.q};
LOGDS_OMP_SIMD()
                for (std::size_t i = 0; i < m; ++i) c[i] = stage_backward(st, xin[i], yout[i], g[i]);
            });
            if (k == 0 && !entry_is_node) {  // external tensor: accumulate_grad clips it
                std::copy(c, c + m, g_entry);
                return;
            }
LOGDS_OMP_SIMD()
            for (std::size_t i = 0; i < m; ++i) g[i] = clipf(0.f + (0.f + clipf(c[i], -c2, c2)), -c5, c5);
        }
        std::copy(g, g + m, g_entry);
    }
    void backward_all(const float* entry, const float* up, float* g_entry, std::size_t n, bool entry_is_node) const {
        const std::size_t blocks = (n + kBlock - 1) / kBlock;
        kernels::for_each_row(blocks, kBlock, [&](std::size_t blk) {
            const std::size_t lo = blk * kBlock;
            backward_block(entry + lo, up + lo, g_entry + lo, std::min(kBlock, n - lo), entry_is_node);
        });
    }

    static std::vector<TensorPtr> external_inputs(const std::vector<OpPtr>& ops) {
        std::unordered_set<const Tensor<A>*> internal;
        for (auto& op : ops) internal.insert(op->output().get());
        std::vector<TensorPtr> ext;
        std::unordered_set<const Tensor<A>*> seen;
        for (auto& op : ops)
            for (auto& t : op->inputs())
                if (!internal.contains(t.get()) && seen.insert(t.get()).second) ext.push_back(t);
        return ext;
    }
    static std::string describe(const std::vector<OpPtr>& ops) {
        std::string s;
        for (auto& op : ops) s += (s.empty() ? "" : "+") + std::string(op->type_name());
        return s;
    }

    std::vector<OpPtr> ops_;
    float c2f_ = 2.f, c5f_ = 5.f;  // GradClip as floats for the kernel loops
    std::vector<Stage> stages_;
    bool linear_ = false;
    bool generic_ = false;
    std::string type_;
    std::vector<float> z_;  // pre-activation of the Linear head (the only value kept for the backward)
};

}  // namespace logds::AGREE
