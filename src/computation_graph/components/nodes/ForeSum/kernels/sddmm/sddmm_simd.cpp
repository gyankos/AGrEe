// sddmm_simd.cpp - Highway dot products over the stored cells of a pattern; compiled once per SIMD target (foreach_target.h) and dispatched at run time.
#include "logds/AGREE/computation_graph/components/nodes/ForeSum/kernels/sddmm/sddmm_simd.hpp"
#include <algorithm>
#undef HWY_TARGET_INCLUDE
#define HWY_TARGET_INCLUDE "computation_graph/components/nodes/ForeSum/kernels/sddmm/sddmm_simd.cpp"
#include "hwy/foreach_target.h"  // must precede highway.h
#include "hwy/cache_control.h"
#include "hwy/highway.h"
HWY_BEFORE_NAMESPACE();
namespace logds::AGREE::coo::sddmm_simd {
namespace HWY_NAMESPACE {
namespace hn = hwy::HWY_NAMESPACE;
void DotRows(const std::uint64_t* offA, const std::uint64_t* offB, std::size_t nnz, const float* A, const float* B, std::size_t n, float* out) {
    const hn::ScalableTag<float> d; const std::size_t L = hn::Lanes(d);
    for (std::size_t e = 0; e < nnz; ++e) {
        const float* HWY_RESTRICT a = A + offA[e]; const float* HWY_RESTRICT b = B + offB[e];
        auto s0 = hn::Zero(d), s1 = hn::Zero(d); std::size_t i = 0;
        for (; i + 2 * L <= n; i += 2 * L) { s0 = hn::MulAdd(hn::LoadU(d, a + i), hn::LoadU(d, b + i), s0); s1 = hn::MulAdd(hn::LoadU(d, a + i + L), hn::LoadU(d, b + i + L), s1); }
        for (; i + L <= n; i += L) s0 = hn::MulAdd(hn::LoadU(d, a + i), hn::LoadU(d, b + i), s0);
        if (i < n) { const std::size_t r = n - i; s1 = hn::MulAdd(hn::LoadN(d, a + i, r), hn::LoadN(d, b + i, r), s1); }
        out[e] = hn::ReduceSum(d, hn::Add(s0, s1));
    }
}
// NEW (DotRows above is unchanged): the blocked variant for the route sddmm.blocked.dense. Cells come sorted by output key, so runs of consecutive cells usually share the A row; four consecutive cells with the same
// A offset are done together (one A load feeds four independent FMA chains: hides the latency of the random B rows, 4x fewer A loads), and the B rows of the next cells are prefetched (the random column indices defeat
// the hardware prefetcher; the index stream is sequential). Cells that do not share the A row take the one-cell path. Equal to DotRows up to the accumulator split (rounding).
HWY_INLINE float DotOneBlk(const hn::ScalableTag<float> d, std::size_t L, const float* HWY_RESTRICT a, const float* HWY_RESTRICT b, std::size_t n) {
    auto s0 = hn::Zero(d), s1 = hn::Zero(d); std::size_t i = 0;
    for (; i + 2 * L <= n; i += 2 * L) { s0 = hn::MulAdd(hn::LoadU(d, a + i), hn::LoadU(d, b + i), s0); s1 = hn::MulAdd(hn::LoadU(d, a + i + L), hn::LoadU(d, b + i + L), s1); }
    for (; i + L <= n; i += L) s0 = hn::MulAdd(hn::LoadU(d, a + i), hn::LoadU(d, b + i), s0);
    if (i < n) { const std::size_t r = n - i; s1 = hn::MulAdd(hn::LoadN(d, a + i, r), hn::LoadN(d, b + i, r), s1); }
    return hn::ReduceSum(d, hn::Add(s0, s1));
}
void DotRowsBlocked(const std::uint64_t* offA, const std::uint64_t* offB, std::size_t nnz, const float* A, const float* B, std::size_t n, float* out) {
    const hn::ScalableTag<float> d; const std::size_t L = hn::Lanes(d);
    constexpr std::size_t kPre = 8;                                   // prefetch distance in cells
    std::size_t e = 0;
    for (; e + 4 <= nnz; e += 4) {
        for (std::size_t q = 0; q < 4 && e + kPre + q < nnz; ++q) hwy::Prefetch(B + offB[e + kPre + q]);
        const std::uint64_t oa = offA[e];
        if (offA[e + 1] != oa || offA[e + 2] != oa || offA[e + 3] != oa) { for (std::size_t q = 0; q < 4; ++q) out[e + q] = DotOneBlk(d, L, A + offA[e + q], B + offB[e + q], n); continue; }
        const float* HWY_RESTRICT a = A + oa; const float* HWY_RESTRICT b0 = B + offB[e]; const float* HWY_RESTRICT b1 = B + offB[e + 1]; const float* HWY_RESTRICT b2 = B + offB[e + 2]; const float* HWY_RESTRICT b3 = B + offB[e + 3];
        auto c0 = hn::Zero(d), c1 = hn::Zero(d), c2 = hn::Zero(d), c3 = hn::Zero(d); std::size_t i = 0;
        for (; i + L <= n; i += L) {
            const auto va = hn::LoadU(d, a + i);
            c0 = hn::MulAdd(va, hn::LoadU(d, b0 + i), c0); c1 = hn::MulAdd(va, hn::LoadU(d, b1 + i), c1);
            c2 = hn::MulAdd(va, hn::LoadU(d, b2 + i), c2); c3 = hn::MulAdd(va, hn::LoadU(d, b3 + i), c3);
        }
        if (i < n) {
            const std::size_t r = n - i; const auto va = hn::LoadN(d, a + i, r);
            c0 = hn::MulAdd(va, hn::LoadN(d, b0 + i, r), c0); c1 = hn::MulAdd(va, hn::LoadN(d, b1 + i, r), c1);
            c2 = hn::MulAdd(va, hn::LoadN(d, b2 + i, r), c2); c3 = hn::MulAdd(va, hn::LoadN(d, b3 + i, r), c3);
        }
        out[e] = hn::ReduceSum(d, c0); out[e + 1] = hn::ReduceSum(d, c1); out[e + 2] = hn::ReduceSum(d, c2); out[e + 3] = hn::ReduceSum(d, c3);
    }
    for (; e < nnz; ++e) out[e] = DotOneBlk(d, L, A + offA[e], B + offB[e], n);
}
// NEW: cell-vectorised kernel for the route sddmm.cellvec.dense: a vector of cells, a gather of A[offA+t] and B[offB+t] per contraction index t, one FMA per gather pair; no horizontal reduction and no operand transposes,
// which dominate when the contraction n is short (the dot-row kernel does n/L vector FMAs plus a ReduceSum per cell).
void DotCellsVec(const std::uint64_t* offA, const std::uint64_t* offB, std::size_t nnz, const float* A, const float* B, std::size_t n, std::uint64_t sA, std::uint64_t sB, float* out) {
    const hn::ScalableTag<float> d; const hn::RebindToSigned<decltype(d)> di; const std::size_t L = hn::Lanes(d);
    HWY_ALIGN std::int32_t ia[HWY_MAX_BYTES / 4]; HWY_ALIGN std::int32_t ib[HWY_MAX_BYTES / 4];
    const auto vsA = hn::Set(di, static_cast<std::int32_t>(sA)), vsB = hn::Set(di, static_cast<std::int32_t>(sB));
    std::size_t e = 0;
    for (; e + L <= nnz; e += L) {
        for (std::size_t q = 0; q < L; ++q) { ia[q] = static_cast<std::int32_t>(offA[e + q]); ib[q] = static_cast<std::int32_t>(offB[e + q]); }
        auto va = hn::Load(di, ia), vb = hn::Load(di, ib); auto acc = hn::Zero(d);
        for (std::size_t t = 0; t < n; ++t) { acc = hn::MulAdd(hn::GatherIndex(d, A, va), hn::GatherIndex(d, B, vb), acc); va = hn::Add(va, vsA); vb = hn::Add(vb, vsB); }
        hn::StoreU(acc, d, out + e);
    }
    for (; e < nnz; ++e) { float s = 0.f; for (std::size_t t = 0; t < n; ++t) s += A[offA[e] + t * sA] * B[offB[e] + t * sB]; out[e] = s; }
}
}  // namespace HWY_NAMESPACE
}  // namespace logds::AGREE::coo::sddmm_simd
HWY_AFTER_NAMESPACE();
#if HWY_ONCE
namespace logds::AGREE::coo::sddmm_simd {
HWY_EXPORT(DotRows);
HWY_EXPORT(DotRowsBlocked);
HWY_EXPORT(DotCellsVec);
void dot_rows(const std::uint64_t* offA, const std::uint64_t* offB, std::size_t nnz, const float* A, const float* B, std::size_t n, float* out) { HWY_DYNAMIC_DISPATCH(DotRows)(offA, offB, nnz, A, B, n, out); }
void dot_rows_blocked(const std::uint64_t* offA, const std::uint64_t* offB, std::size_t nnz, const float* A, const float* B, std::size_t n, float* out) { HWY_DYNAMIC_DISPATCH(DotRowsBlocked)(offA, offB, nnz, A, B, n, out); }
void dot_cells_vec(const std::uint64_t* offA, const std::uint64_t* offB, std::size_t nnz, const float* A, const float* B, std::size_t n, std::uint64_t sA, std::uint64_t sB, float* out) { HWY_DYNAMIC_DISPATCH(DotCellsVec)(offA, offB, nnz, A, B, n, sA, sB, out); }
}  // namespace logds::AGREE::coo::sddmm_simd
#endif
