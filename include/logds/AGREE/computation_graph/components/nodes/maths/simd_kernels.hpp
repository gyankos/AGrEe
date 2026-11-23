// simd_kernels.hpp - whole-buffer float kernels with RUN-TIME instruction-set dispatch (AVX-512 / AVX2 / baseline).
//
// A distributable binary is built for the baseline ISA (SSE2 on x86-64), where the vectorised exp / sigmoid / GELU loops run ~6x slower
// than with AVX-512. The kernels below are compiled in simd_kernels.cpp with GCC's `target_clones`, so the loader picks the best clone
// for the CPU it actually runs on, with no need for -march=native. They call the SAME scalar formulas as activations.hpp (act::*), hence
// the results equal the generic path up to the ordinary ISA differences (no FMA contraction: -ffp-contract=off).
//
// The ranges are split among the OpenMP threads by the inline wrappers (only above a size threshold and only if more than one thread).
#pragma once
#include "logds/AGREE/sync.hpp"
#include <algorithm>
#include <cstddef>

#include "logds/AGREE/computation_graph/components/nodes/maths/dense_kernels.hpp"

namespace logds::AGREE::simd {

// ---- range kernels (simd_kernels.cpp, one run-time dispatched clone per ISA) ----
void sigmoid_range(const float* x, float* y, std::size_t n);
void sigmoid_grad_range(const float* y, const float* up, float* o, std::size_t n);
void tanh_range(const float* x, float* y, std::size_t n);
void tanh_grad_range(const float* y, const float* up, float* o, std::size_t n);
void gelu_range(const float* x, float* out, float* t, std::size_t n);
void gelu_grad_range(const float* x, const float* t, const float* up, float* o, std::size_t n);
// grad[i] += clip(contribution_i, -c, c) with the contribution computed on the fly (no temporary tensor); clip skipped if !clip
void sigmoid_grad_acc_range(const float* y, const float* up, float* grad, std::size_t n, float c, bool clip, bool ow);
void tanh_grad_acc_range(const float* y, const float* up, float* grad, std::size_t n, float c, bool clip, bool ow);
void gelu_grad_acc_range(const float* x, const float* t, const float* up, float* grad, std::size_t n, float c, bool clip, bool ow);
// dst[i] = 0 + clip(src[i]) (the first contribution into a stale gradient buffer)
void copy_clipped_range(const float* src, float* dst, std::size_t n, float c, bool clip);
// unary operators without a dedicated kernel family: kind = UnaryKind. y = f(x) (aux = sigmoid(x) for SiLU); the gradient kernel does
// grad (+)= clip(up * f'(...)) in one pass. Same float formulas as the composite backend calls (bit-identical).
enum UnaryKind : int { kRelu = 0, kLeakyRelu = 1, kSquare = 2, kExpClipped = 3, kSilu = 4, kScale = 5 };  // kScale: contribution = up * alpha (folded scalar-affine backward)
void unary_range(int kind, const float* x, float* y, float* aux, std::size_t n, float alpha);
void unary_grad_acc_range(int kind, const float* x, const float* y, const float* aux, const float* up, float* grad, std::size_t n, float alpha, float c, bool clip, bool ow);
// y = (x * m) + c  (either step skipped when its flag is false): the folded ScalarAlgebra chain, same two roundings as muls then adds
void affine_range(const float* x, float* y, std::size_t n, float m, float c, bool use_m, bool use_c);
// epilogue kernels: y = act(pre + bias) row by row ([rows, cols] row-major, bias [cols]); gelu also stores z = pre + bias (back into pre) and t
void sigmoid_bias_range(const float* pre, const float* bias, float* y, std::size_t rows, std::size_t cols);
void tanh_bias_range(const float* pre, const float* bias, float* y, std::size_t rows, std::size_t cols);
void gelu_bias_range(float* pre, const float* bias, float* y, float* t, std::size_t rows, std::size_t cols);
void exp_range(const float* x, float* y, std::size_t n);
void log_range(const float* x, float* y, std::size_t n);
// n-ary element-wise sum / product in ONE pass over memory, block by block (the partial result stays in L1): out = ((x0 op x1) op x2) ...
// (the same order of float operations as k-1 successive binary operations). k >= 2.
void nary_sum_range(const float* const* in, int k, float* out, std::size_t n);
void nary_prod_range(const float* const* in, int k, float* out, std::size_t n);
// out = x + (in0 * in1 * ... * in_{k-1}) in ONE pass, block by block (the product stays in L1): Sum(x, Prod(...)) of the JIT. k >= 2.
void sum_prod_range(const float* x, const float* const* in, int k, float* out, std::size_t n);
// grad[i] += clip(up[i] * (product of all in[j][i], j != idx, left to right), -c, c); clip skipped if !clip (the contribution clip is off)
void prod_grad_acc_range(const float* up, const float* const* in, int k, int idx, float* grad, std::size_t n, float c, bool clip);
// the same for ALL inputs at once, block by block: up and every operand are read once (grads[idx] == nullptr: that input needs no gradient)
void prod_grad_acc_all_range(const float* up, const float* const* in, int k, float* const* grads, const bool* ow, std::size_t n, float c, bool clip);
// out[j] = sum_i x[i][j] for rows x cols (row-major): rows added in order i = 0..rows-1 from 0.f, i.e. the same float result as the textbook loop
void col_sum_range(const float* x, float* out, std::size_t rows, std::size_t cols, std::size_t c0, std::size_t c1);

// ---- wrappers: chunk over threads ----
template <class F>
inline void chunked(std::size_t n, std::size_t threshold, F&& f) {
#if defined(_OPENMP) && LOGDS_CONCURRENCY
    if (n > threshold && omp_get_max_threads() > 1 && !omp_in_parallel()) {
        constexpr std::int64_t K = 8192;
        const std::int64_t chunks = (static_cast<std::int64_t>(n) + K - 1) / K;
#pragma omp parallel for schedule(static)
        for (std::int64_t c = 0; c < chunks; ++c) {
            const std::size_t lo = static_cast<std::size_t>(c * K);
            f(lo, std::min(n, lo + static_cast<std::size_t>(K)) - lo);
        }
        return;
    }
#endif
    f(std::size_t{0}, n);
}
// row-blocked split for the epilogue kernels: f(first_row, row_count)
template <class F>
inline void rows_parallel(std::size_t rows, std::size_t cols, F&& f) {
#if defined(_OPENMP) && LOGDS_CONCURRENCY
    if (rows * cols > kernels::kParallelMinTranscendental && omp_get_max_threads() > 1 && !omp_in_parallel()) {
        const std::int64_t R = static_cast<std::int64_t>(rows), blk = 64;
#pragma omp parallel for schedule(static)
        for (std::int64_t r0 = 0; r0 < R; r0 += blk) f(static_cast<std::size_t>(r0), static_cast<std::size_t>(std::min<std::int64_t>(blk, R - r0)));
        return;
    }
#endif
    f(std::size_t{0}, rows);
}
inline void unary(int kind, const float* x, float* y, float* aux, std::size_t n, float alpha) {
    chunked(n, kernels::kParallelMinTranscendental, [&](std::size_t o, std::size_t m) { unary_range(kind, x + o, y + o, aux ? aux + o : nullptr, m, alpha); });
}
inline void unary_grad_acc(int kind, const float* x, const float* y, const float* aux, const float* up, float* grad, std::size_t n, float alpha, float c, bool clip, bool ow) {
    chunked(n, kernels::kParallelMin, [&](std::size_t o, std::size_t m) {
        unary_grad_acc_range(kind, x + o, y ? y + o : nullptr, aux ? aux + o : nullptr, up + o, grad + o, m, alpha, c, clip, ow);
    });
}
inline void affine(const float* x, float* y, std::size_t n, float m, float c, bool use_m, bool use_c) { chunked(n, kernels::kParallelMin, [&](std::size_t o, std::size_t k) { affine_range(x + o, y + o, k, m, c, use_m, use_c); }); }
inline void sigmoid(const float* x, float* y, std::size_t n) { chunked(n, kernels::kParallelMinTranscendental, [&](std::size_t o, std::size_t m) { sigmoid_range(x + o, y + o, m); }); }
inline void sigmoid_grad(const float* y, const float* up, float* r, std::size_t n) { chunked(n, kernels::kParallelMinTranscendental, [&](std::size_t o, std::size_t m) { sigmoid_grad_range(y + o, up + o, r + o, m); }); }
inline void tanh(const float* x, float* y, std::size_t n) { chunked(n, kernels::kParallelMinTranscendental, [&](std::size_t o, std::size_t m) { tanh_range(x + o, y + o, m); }); }
inline void tanh_grad(const float* y, const float* up, float* r, std::size_t n) { chunked(n, kernels::kParallelMin, [&](std::size_t o, std::size_t m) { tanh_grad_range(y + o, up + o, r + o, m); }); }
inline void gelu(const float* x, float* out, float* t, std::size_t n) { chunked(n, kernels::kParallelMinTranscendental, [&](std::size_t o, std::size_t m) { gelu_range(x + o, out + o, t + o, m); }); }
inline void gelu_grad(const float* x, const float* t, const float* up, float* r, std::size_t n) { chunked(n, kernels::kParallelMin, [&](std::size_t o, std::size_t m) { gelu_grad_range(x + o, t + o, up + o, r + o, m); }); }
inline void sigmoid_grad_acc(const float* y, const float* up, float* g, std::size_t n, float c, bool clip, bool ow) { chunked(n, kernels::kParallelMin, [&](std::size_t o, std::size_t m) { sigmoid_grad_acc_range(y + o, up + o, g + o, m, c, clip, ow); }); }
inline void tanh_grad_acc(const float* y, const float* up, float* g, std::size_t n, float c, bool clip, bool ow) { chunked(n, kernels::kParallelMin, [&](std::size_t o, std::size_t m) { tanh_grad_acc_range(y + o, up + o, g + o, m, c, clip, ow); }); }
inline void gelu_grad_acc(const float* x, const float* t, const float* up, float* g, std::size_t n, float c, bool clip, bool ow) { chunked(n, kernels::kParallelMin, [&](std::size_t o, std::size_t m) { gelu_grad_acc_range(x + o, t + o, up + o, g + o, m, c, clip, ow); }); }
inline void copy_clipped(const float* src, float* dst, std::size_t n, float c, bool clip) { chunked(n, kernels::kParallelMin, [&](std::size_t o, std::size_t m) { copy_clipped_range(src + o, dst + o, m, c, clip); }); }
inline void exp(const float* x, float* y, std::size_t n) { chunked(n, kernels::kParallelMinTranscendental, [&](std::size_t o, std::size_t m) { exp_range(x + o, y + o, m); }); }
inline void log(const float* x, float* y, std::size_t n) { chunked(n, kernels::kParallelMinTranscendental, [&](std::size_t o, std::size_t m) { log_range(x + o, y + o, m); }); }
inline void nary_sum(const float* const* in, int k, float* out, std::size_t n) { chunked(n, kernels::kParallelMin, [&](std::size_t o, std::size_t m) { const float* p[16]; for (int t = 0; t < k; ++t) p[t] = in[t] + o; nary_sum_range(p, k, out + o, m); }); }
inline void nary_prod(const float* const* in, int k, float* out, std::size_t n) { chunked(n, kernels::kParallelMin, [&](std::size_t o, std::size_t m) { const float* p[16]; for (int t = 0; t < k; ++t) p[t] = in[t] + o; nary_prod_range(p, k, out + o, m); }); }
inline void sum_prod(const float* x, const float* const* in, int k, float* out, std::size_t n) { chunked(n, kernels::kParallelMin, [&](std::size_t o, std::size_t m) { const float* p[16]; for (int t = 0; t < k; ++t) p[t] = in[t] + o; sum_prod_range(x + o, p, k, out + o, m); }); }
inline void prod_grad_acc(const float* up, const float* const* in, int k, int idx, float* grad, std::size_t n, float c, bool clip) {
    chunked(n, kernels::kParallelMin, [&](std::size_t o, std::size_t m) { const float* p[16]; for (int t = 0; t < k; ++t) p[t] = in[t] + o; prod_grad_acc_range(up + o, p, k, idx, grad + o, m, c, clip); });
}
inline void prod_grad_acc_all(const float* up, const float* const* in, int k, float* const* grads, const bool* ow, std::size_t n, float c, bool clip) {
    chunked(n, kernels::kParallelMin, [&](std::size_t o, std::size_t m) {
        const float* p[16]; float* g[16];
        for (int t = 0; t < k; ++t) { p[t] = in[t] + o; g[t] = grads[t] ? grads[t] + o : nullptr; }
        prod_grad_acc_all_range(up + o, p, k, g, ow, m, c, clip);
    });
}
inline constexpr int kMaxNary = 16;
inline void col_sum(const float* x, float* out, std::size_t rows, std::size_t cols) {
    // no parallel split: the output is only `cols` floats and the pass is memory-bound
    col_sum_range(x, out, rows, cols, 0, cols);
}

}  // namespace logds::AGREE::simd
