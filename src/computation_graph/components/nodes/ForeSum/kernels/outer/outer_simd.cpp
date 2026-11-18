// outer_simd.cpp - Highway kernel of the dense outer product; compiled once per SIMD target (foreach_target.h) and dispatched at run time.
#include "logds/AGREE/computation_graph/components/nodes/ForeSum/kernels/outer/outer_simd.hpp"
#include <cstdint>
#undef HWY_TARGET_INCLUDE
#define HWY_TARGET_INCLUDE "computation_graph/components/nodes/ForeSum/kernels/outer/outer_simd.cpp"
#include "hwy/foreach_target.h"  // must precede highway.h
#include "hwy/highway.h"
HWY_BEFORE_NAMESPACE();
namespace logds::AGREE::coo::outer_simd {
namespace HWY_NAMESPACE {
namespace hn = hwy::HWY_NAMESPACE;
// out[0..n) = v * b[0..n) (every row is multiplied, also for v == 0: 0 * NaN/Inf must give NaN like the dense reference)
HWY_INLINE void Row(const hn::ScalableTag<float> d, float v, const float* HWY_RESTRICT b, std::size_t n, float* HWY_RESTRICT out) {
    const std::size_t L = hn::Lanes(d);
    const auto vv = hn::Set(d, v);
    std::size_t j = 0;
    for (; j + 2 * L <= n; j += 2 * L) {   // two independent vectors per step
        __builtin_prefetch(out + j + 512, 1, 3);   // intent-to-write prefetch 2 KiB ahead: the destination line is on its way while the current one is stored (400 MB warm: 52 -> 27 ms in a plain store loop)
        const auto r0 = hn::Mul(vv, hn::LoadU(d, b + j)), r1 = hn::Mul(vv, hn::LoadU(d, b + j + L));
        hn::StoreU(r0, d, out + j); hn::StoreU(r1, d, out + j + L);
    }
    for (; j + L <= n; j += L) { const auto r = hn::Mul(vv, hn::LoadU(d, b + j)); hn::StoreU(r, d, out + j); }
    if (j < n) { const std::size_t rem = n - j; hn::StoreN(hn::Mul(vv, hn::LoadN(d, b + j, rem)), d, out + j, rem); }
}
void OuterRows(const float* HWY_RESTRICT a, std::size_t nA, const float* HWY_RESTRICT b, std::size_t nB, float* HWY_RESTRICT out) {
    const hn::ScalableTag<float> d;
    for (std::size_t i = 0; i < nA; ++i) {
        float* o = out + i * nB; const float v = a[i];
        Row(d, v, b, nB, o);
    }
}
}  // namespace HWY_NAMESPACE
}  // namespace logds::AGREE::coo::outer_simd
HWY_AFTER_NAMESPACE();
#if HWY_ONCE
namespace logds::AGREE::coo::outer_simd {
HWY_EXPORT(OuterRows);
void outer_rows(const float* a, std::size_t nA, const float* b, std::size_t nB, float* out) { HWY_DYNAMIC_DISPATCH(OuterRows)(a, nA, b, nB, out); }
}  // namespace logds::AGREE::coo::outer_simd
#endif
