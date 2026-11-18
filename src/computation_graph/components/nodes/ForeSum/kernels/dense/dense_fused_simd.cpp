// dense_fused_simd.cpp - Highway kernels of dense_fused.hpp, compiled once per SIMD target and dispatched at run time.
#include "logds/AGREE/computation_graph/components/nodes/ForeSum/kernels/dense/dense_fused_simd.hpp"

#include <algorithm>
#include <cstring>

#undef HWY_TARGET_INCLUDE
#define HWY_TARGET_INCLUDE "computation_graph/components/nodes/ForeSum/kernels/dense/dense_fused_simd.cpp"
#include "hwy/foreach_target.h"  // must precede highway.h
#include "hwy/highway.h"

HWY_BEFORE_NAMESPACE();
namespace logds::AGREE::dense_fused::simd {
namespace HWY_NAMESPACE {
namespace hn = hwy::HWY_NAMESPACE;

// sum of v[0..n): two accumulators, masked tail
inline float RowSum(const float* v, std::size_t n) {
    const hn::ScalableTag<float> d; const std::size_t L = hn::Lanes(d);
    auto a0 = hn::Zero(d), a1 = hn::Zero(d);
    std::size_t i = 0;
    for (; i + 2 * L <= n; i += 2 * L) { a0 = hn::Add(a0, hn::LoadU(d, v + i)); a1 = hn::Add(a1, hn::LoadU(d, v + i + L)); }
    for (; i + L <= n; i += L) a0 = hn::Add(a0, hn::LoadU(d, v + i));
    if (i < n) a0 = hn::Add(a0, hn::LoadN(d, v + i, n - i));
    return hn::ReduceSum(d, hn::Add(a0, a1));
}

// star_fused: per (s,b) the k row sums and their product, b-sum in double
void StarFused(int k, std::size_t S, std::size_t B, const std::size_t* n, const float* const* op, float* out) {
    for (std::size_t s = 0; s < S; ++s) {
        double acc = 0;
        for (std::size_t b = 0; b < B; ++b) {
            float p = RowSum(op[0] + (s * B + b) * n[0], n[0]);
            for (int j = 1; j < k; ++j) p *= RowSum(op[j] + (s * B + b) * n[j], n[j]);
            acc += static_cast<double>(p);
        }
        out[s] = static_cast<float>(acc);
    }
}

// four rows in flight: the four ReduceSums are independent, the compiler/CPU overlaps them
void RowSums(const float* v, std::size_t rows, std::size_t n, float* r) {
    std::size_t g = 0;
    for (; g + 4 <= rows; g += 4) {
        r[g] = RowSum(v + g * n, n); r[g + 1] = RowSum(v + (g + 1) * n, n); r[g + 2] = RowSum(v + (g + 2) * n, n); r[g + 3] = RowSum(v + (g + 3) * n, n);
    }
    for (; g < rows; ++g) r[g] = RowSum(v + g * n, n);
}
// out[s] = sum_b r0[s*B+b] * r1[..] * ... (vector products, float lane partials per 64K block, blocks added in double)
void DotRows(int k, std::size_t S, std::size_t B, const float* const* r, float* out) {
    const hn::ScalableTag<float> d; const std::size_t L = hn::Lanes(d);
    for (std::size_t s = 0; s < S; ++s) {
        const std::size_t base = s * B; double acc = 0; std::size_t b = 0;
        while (b < B) {
            const std::size_t e = std::min(B, b + 65536);
            auto a0 = hn::Zero(d); std::size_t i = b;
            for (; i + L <= e; i += L) {
                auto p = hn::LoadU(d, r[0] + base + i);
                for (int j = 1; j < k; ++j) p = hn::Mul(p, hn::LoadU(d, r[j] + base + i));
                a0 = hn::Add(a0, p);
            }
            float t = hn::ReduceSum(d, a0);
            for (; i < e; ++i) { float p = r[0][base + i]; for (int j = 1; j < k; ++j) p *= r[j][base + i]; t += p; }
            acc += static_cast<double>(t); b = e;
        }
        out[s] = static_cast<float>(acc);
    }
}
void StarPresum(int k, std::size_t S, std::size_t B, const std::size_t* n, const float* const* op, float* out, float* work) {
    const std::size_t rows = S * B; const float* r[4];
    for (int j = 0; j < k; ++j) { RowSums(op[j], rows, n[j], work + j * rows); r[j] = work + j * rows; }
    DotRows(k, S, B, r, out);
}

// gradient of a star input: out[s,b,y] = g[s] * prod_j r_j[s,b] * v[y]   (r_j = row sums of the m other star operands; v = the ones-vector operand of the gradient einsum, used as given)
void StarBwdRS(int m, std::size_t S, std::size_t B, std::size_t ny, const float* const* r, const float* g, const float* v, float* out) {
    const hn::ScalableTag<float> d; const std::size_t L = hn::Lanes(d);
    for (std::size_t s = 0; s < S; ++s) for (std::size_t b = 0; b < B; ++b) {
        float c = g[s]; for (int j = 0; j < m; ++j) c *= r[j][s * B + b];
        float* o = out + (s * B + b) * ny; const auto cv = hn::Set(d, c); std::size_t y = 0;
        for (; y + L <= ny; y += L) hn::StoreU(hn::Mul(cv, hn::LoadU(d, v + y)), d, o + y);
        for (; y < ny; ++y) o[y] = c * v[y];
    }
}
void StarBwd(int m, std::size_t S, std::size_t B, std::size_t ny, const std::size_t* n, const float* const* op, const float* g, const float* v, float* out, float* work) {
    const std::size_t rows = S * B; const float* r[4];
    for (int j = 0; j < m; ++j) { RowSums(op[j], rows, n[j], work + j * rows); r[j] = work + j * rows; }
    StarBwdRS(m, S, B, ny, r, g, v, out);
}

// ---- chain3 register tile ----------------------------------------------------------------------------------------------------------------------
// Y[r,:] (r < R <= 4 rows) = sum_c ( sum_b X[r,b] W1[b,c] ) W2[c,:]. The intermediate is produced NV vectors of C at a time (R x NV accumulators), folded into Y (in memory, L1) with W2's rows.
constexpr int NV = 2;
template <int R>
void ChainRows(const float* X, std::size_t ldx, std::size_t B, const float* W1, std::size_t C, const float* W2, std::size_t D, float* Y) {
    const hn::ScalableTag<float> d; const std::size_t L = hn::Lanes(d);
    using V = hn::Vec<decltype(d)>;
    for (int r = 0; r < R; ++r) std::memset(Y + static_cast<std::size_t>(r) * D, 0, D * sizeof(float));
    alignas(64) float t[R][NV * 64];   // NV * L <= NV * 64 (SVE-2048 would need more; ScalableTag is at most 16 lanes on x86)
    for (std::size_t c0 = 0; c0 < C; c0 += NV * L) {
        const std::size_t cw = std::min<std::size_t>(NV * L, C - c0);
        if (cw == NV * L) {
            V acc[R][NV];
            for (int r = 0; r < R; ++r) for (int v = 0; v < NV; ++v) acc[r][v] = hn::Zero(d);
            for (std::size_t b = 0; b < B; ++b) {
                float x[R]; bool any = false;
                for (int r = 0; r < R; ++r) { x[r] = X[static_cast<std::size_t>(r) * ldx + b]; any |= x[r] != 0.f; }
                if (!any) continue;   // an all-zero group of x contributes nothing (a zero-skip that costs one compare per group)
                V w[NV]; for (int v = 0; v < NV; ++v) w[v] = hn::LoadU(d, W1 + b * C + c0 + static_cast<std::size_t>(v) * L);
                for (int r = 0; r < R; ++r) { const V xb = hn::Set(d, x[r]); for (int v = 0; v < NV; ++v) acc[r][v] = hn::MulAdd(xb, w[v], acc[r][v]); }
            }
            for (int r = 0; r < R; ++r) for (int v = 0; v < NV; ++v) hn::StoreU(acc[r][v], d, &t[r][v * L]);
        } else {   // ragged last chunk of C: scalar-width accumulation through masked vectors
            for (int r = 0; r < R; ++r) for (std::size_t j = 0; j < cw; ++j) t[r][j] = 0.f;
            for (std::size_t b = 0; b < B; ++b)
                for (int r = 0; r < R; ++r) { const float x = X[static_cast<std::size_t>(r) * ldx + b]; if (x != 0.f) for (std::size_t j = 0; j < cw; ++j) t[r][j] += x * W1[b * C + c0 + j]; }
        }
        for (std::size_t j = 0; j < cw; ++j) {
            const float* w2 = W2 + (c0 + j) * D;
            V tv[R]; for (int r = 0; r < R; ++r) tv[r] = hn::Set(d, t[r][j]);
            std::size_t q = 0;
            for (; q + L <= D; q += L) {
                const V w = hn::LoadU(d, w2 + q);
                for (int r = 0; r < R; ++r) { float* y = Y + static_cast<std::size_t>(r) * D + q; hn::StoreU(hn::MulAdd(tv[r], w, hn::LoadU(d, y)), d, y); }
            }
            for (; q < D; ++q) for (int r = 0; r < R; ++r) Y[static_cast<std::size_t>(r) * D + q] += t[r][j] * w2[q];
        }
    }
}
void ChainTile(std::size_t A, std::size_t B, std::size_t C, std::size_t D, const float* X, const float* W1, const float* W2, float* Y) {
    std::size_t a = 0;
    for (; a + 4 <= A; a += 4) ChainRows<4>(X + a * B, B, B, W1, C, W2, D, Y + a * D);
    for (; a < A; ++a) ChainRows<1>(X + a * B, B, B, W1, C, W2, D, Y + a * D);
}

std::int64_t TargetId() { return HWY_TARGET; }

}  // namespace HWY_NAMESPACE
}  // namespace logds::AGREE::dense_fused::simd
HWY_AFTER_NAMESPACE();

#if HWY_ONCE
namespace logds::AGREE::dense_fused::simd {
HWY_EXPORT(StarFused);
HWY_EXPORT(StarPresum);
HWY_EXPORT(ChainTile);
HWY_EXPORT(StarBwd);
HWY_EXPORT(StarBwdRS);
HWY_EXPORT(RowSums);
HWY_EXPORT(DotRows);
HWY_EXPORT(TargetId);
void star_fused(int k, std::size_t S, std::size_t B, const std::size_t* n, const float* const* op, float* out) { HWY_DYNAMIC_DISPATCH(StarFused)(k, S, B, n, op, out); }
void star_presum(int k, std::size_t S, std::size_t B, const std::size_t* n, const float* const* op, float* out, float* work) { HWY_DYNAMIC_DISPATCH(StarPresum)(k, S, B, n, op, out, work); }
void star_bwd(int m, std::size_t S, std::size_t B, std::size_t ny, const std::size_t* n, const float* const* op, const float* g, const float* v, float* out, float* work) { HWY_DYNAMIC_DISPATCH(StarBwd)(m, S, B, ny, n, op, g, v, out, work); }
void star_bwd_rs(int m, std::size_t S, std::size_t B, std::size_t ny, const float* const* r, const float* g, const float* v, float* out) { HWY_DYNAMIC_DISPATCH(StarBwdRS)(m, S, B, ny, r, g, v, out); }
void row_sums(const float* v, std::size_t rows, std::size_t n, float* r) { HWY_DYNAMIC_DISPATCH(RowSums)(v, rows, n, r); }
void dot_rows(int k, std::size_t S, std::size_t B, const float* const* r, float* out) { HWY_DYNAMIC_DISPATCH(DotRows)(k, S, B, r, out); }
void chain_tile(std::size_t A, std::size_t B, std::size_t C, std::size_t D, const float* X, const float* W1, const float* W2, float* Y) { HWY_DYNAMIC_DISPATCH(ChainTile)(A, B, C, D, X, W1, W2, Y); }
}  // namespace logds::AGREE::dense_fused::simd
#endif
