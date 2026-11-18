// tspmm_simd.cpp - Highway kernels of the transposed sparse x dense products; compiled once per SIMD target (foreach_target.h) and dispatched at run time.
#include "logds/AGREE/computation_graph/components/nodes/ForeSum/kernels/tspmm/tspmm_simd.hpp"
#include <algorithm>
#include <cstring>
#undef HWY_TARGET_INCLUDE
#define HWY_TARGET_INCLUDE "computation_graph/components/nodes/ForeSum/kernels/tspmm/tspmm_simd.cpp"
#include "hwy/foreach_target.h"  // must precede highway.h
#include "hwy/highway.h"
HWY_BEFORE_NAMESPACE();
namespace logds::AGREE::coo::tspmm_simd {
namespace HWY_NAMESPACE {
namespace hn = hwy::HWY_NAMESPACE;
// y[0..N) += v * x[0..N)
HWY_INLINE void Axpy(float* HWY_RESTRICT y, const float* HWY_RESTRICT x, float v, std::size_t N) {
    const hn::ScalableTag<float> d; const std::size_t L = hn::Lanes(d); const auto vv = hn::Set(d, v);
    std::size_t n = 0;
    for (; n + L <= N; n += L) hn::StoreU(hn::MulAdd(vv, hn::LoadU(d, x + n), hn::LoadU(d, y + n)), d, y + n);
    if (n < N) { const std::size_t r = N - n; hn::StoreN(hn::MulAdd(vv, hn::LoadN(d, x + n, r), hn::LoadN(d, y + n, r)), d, y + n, r); }
}
void L1Workspace(const std::uint32_t* grow, const std::uint32_t* ccol, const float* val, const std::size_t* bptr, std::size_t Bt, const float* G, std::size_t N, std::size_t C, float* W, float* out) {
    for (std::size_t b = 0; b < Bt; ++b) {
        const std::size_t lo = bptr[b], hi = bptr[b + 1];
        if (lo == hi) continue;                                   // an empty batch stays zero in the (calloc'd) output
        std::memset(W, 0, C * N * sizeof(float));
        for (std::size_t i = lo; i < hi; ++i) Axpy(W + static_cast<std::size_t>(ccol[i]) * N, G + static_cast<std::size_t>(grow[i]) * N, val[i], N);
        std::memcpy(out + b * C * N, W, C * N * sizeof(float));
    }
}
void Csc(const std::uint64_t* orow, const std::uint32_t* optr, std::size_t nrows, const std::uint32_t* grow, const std::uint32_t* src, const float* val, const float* G, std::size_t N, float* out) {
    const hn::ScalableTag<float> d; const std::size_t L = hn::Lanes(d);
    for (std::size_t j = 0; j < nrows; ++j) {
        float* HWY_RESTRICT o = out + static_cast<std::size_t>(orow[j]) * N;
        const std::size_t e0 = optr[j], e1 = optr[j + 1];
        std::size_t n = 0;
        for (; n + 4 * L <= N; n += 4 * L) {                      // four vector accumulators: the output row is written once
            auto a0 = hn::Zero(d), a1 = hn::Zero(d), a2 = hn::Zero(d), a3 = hn::Zero(d);
            for (std::size_t e = e0; e < e1; ++e) {
                const auto vv = hn::Set(d, val[src[e]]); const float* x = G + static_cast<std::size_t>(grow[e]) * N + n;
                a0 = hn::MulAdd(vv, hn::LoadU(d, x), a0); a1 = hn::MulAdd(vv, hn::LoadU(d, x + L), a1);
                a2 = hn::MulAdd(vv, hn::LoadU(d, x + 2 * L), a2); a3 = hn::MulAdd(vv, hn::LoadU(d, x + 3 * L), a3);
            }
            hn::StoreU(a0, d, o + n); hn::StoreU(a1, d, o + n + L); hn::StoreU(a2, d, o + n + 2 * L); hn::StoreU(a3, d, o + n + 3 * L);
        }
        for (; n < N; n += L) {                                   // remaining vectors (masked tail)
            const std::size_t r = std::min(L, N - n); auto a = hn::Zero(d);
            for (std::size_t e = e0; e < e1; ++e) a = hn::MulAdd(hn::Set(d, val[src[e]]), hn::LoadN(d, G + static_cast<std::size_t>(grow[e]) * N + n, r), a);
            hn::StoreN(a, d, o + n, r);
        }
    }
}
}  // namespace HWY_NAMESPACE
}  // namespace logds::AGREE::coo::tspmm_simd
HWY_AFTER_NAMESPACE();
#if HWY_ONCE
namespace logds::AGREE::coo::tspmm_simd {
HWY_EXPORT(L1Workspace);
HWY_EXPORT(Csc);
void l1_workspace(const std::uint32_t* grow, const std::uint32_t* ccol, const float* val, const std::size_t* bptr, std::size_t Bt, const float* G, std::size_t N, std::size_t C, float* W, float* out) { HWY_DYNAMIC_DISPATCH(L1Workspace)(grow, ccol, val, bptr, Bt, G, N, C, W, out); }
void csc(const std::uint64_t* orow, const std::uint32_t* optr, std::size_t nrows, const std::uint32_t* grow, const std::uint32_t* src, const float* val, const float* G, std::size_t N, float* out) { HWY_DYNAMIC_DISPATCH(Csc)(orow, optr, nrows, grow, src, val, G, N, out); }
}  // namespace logds::AGREE::coo::tspmm_simd
#endif
