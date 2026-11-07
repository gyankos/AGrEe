// sddmm_simd.cpp - Highway dot products over the stored cells of a pattern; compiled once per SIMD target (foreach_target.h) and dispatched at run time.
#include "logds/AGREE/backends/sddmm_simd.hpp"
#include <algorithm>
#undef HWY_TARGET_INCLUDE
#define HWY_TARGET_INCLUDE "backends/sddmm_simd.cpp"
#include "hwy/foreach_target.h"  // must precede highway.h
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
}  // namespace HWY_NAMESPACE
}  // namespace logds::AGREE::coo::sddmm_simd
HWY_AFTER_NAMESPACE();
#if HWY_ONCE
namespace logds::AGREE::coo::sddmm_simd {
HWY_EXPORT(DotRows);
void dot_rows(const std::uint64_t* offA, const std::uint64_t* offB, std::size_t nnz, const float* A, const float* B, std::size_t n, float* out) { HWY_DYNAMIC_DISPATCH(DotRows)(offA, offB, nnz, A, B, n, out); }
}  // namespace logds::AGREE::coo::sddmm_simd
#endif
