// dense_simd.cpp - Highway kernels of the dense -> sparse conversion; compiled once per SIMD target (foreach_target.h) and dispatched at run time.
#include "logds/AGREE/computation_graph/components/nodes/ForeSum/kernels/dense/dense_simd.hpp"
#include <algorithm>
#undef HWY_TARGET_INCLUDE
#define HWY_TARGET_INCLUDE "computation_graph/components/nodes/ForeSum/kernels/dense/dense_simd.cpp"
#include "hwy/foreach_target.h"  // must precede highway.h
#include "hwy/highway.h"
HWY_BEFORE_NAMESPACE();
namespace logds::AGREE::coo::dense_simd {
namespace HWY_NAMESPACE {
namespace hn = hwy::HWY_NAMESPACE;
// "v != 0" must be true for NaN, like the scalar `data[i] != 0.f`. Highway's Ne is false for NaN on the AVX2 / AVX-512 targets (ordered compare) but true on SSE, so the predicate is Not(Eq(v, 0)): Eq is false for NaN on every target.
HWY_INLINE auto NonZero(hn::ScalableTag<float> d, hn::Vec<hn::ScalableTag<float>> x) { return hn::Not(hn::Eq(x, hn::Zero(d))); }
std::size_t CountCapped(const float* HWY_RESTRICT v, std::size_t n, std::size_t cap) {
    const hn::ScalableTag<float> d;
    const std::size_t L = hn::Lanes(d);
    std::size_t nz = 0, i = 0;
    // blocks of 4 vectors: the cap is tested once per block, the common (sparse) case is a pure streaming read
    for (; i + 4 * L <= n; i += 4 * L) {
        nz += hn::CountTrue(d, NonZero(d, hn::LoadU(d, v + i))) + hn::CountTrue(d, NonZero(d, hn::LoadU(d, v + i + L))) +
              hn::CountTrue(d, NonZero(d, hn::LoadU(d, v + i + 2 * L))) + hn::CountTrue(d, NonZero(d, hn::LoadU(d, v + i + 3 * L)));
        if (nz > cap) return nz;
    }
    for (; i < n; ++i) nz += v[i] != 0.f;
    return nz;
}
std::size_t Compact(const float* HWY_RESTRICT v, std::size_t n, std::uint64_t* HWY_RESTRICT key, float* HWY_RESTRICT val) {
    const hn::ScalableTag<float> d;
    const hn::RebindToUnsigned<decltype(d)> du;
    const std::size_t L = hn::Lanes(d);
    const auto lane = hn::Iota(du, 0);
    alignas(64) std::uint32_t tmp[64] = {};
    std::size_t w = 0, i = 0;
    // indices are compressed as 32-bit offsets inside a chunk (< 2^32 cells) and widened with the chunk base: no 64-bit lane arithmetic in the hot loop
    constexpr std::size_t kChunk = std::size_t{1} << 30;
    for (std::size_t base = 0; base < n; base += kChunk) {
        const std::size_t end = std::min(n, base + kChunk);
        for (i = base; i + L <= end; i += L) {
            const auto x = hn::LoadU(d, v + i);
            const auto m = NonZero(d, x);
            if (hn::AllFalse(d, m)) continue;
            const std::size_t c = hn::CompressBlendedStore(x, m, d, val + w);
            const auto idx = hn::Add(lane, hn::Set(du, static_cast<std::uint32_t>(i - base)));
            hn::CompressBlendedStore(idx, hn::RebindMask(du, m), du, tmp);
            for (std::size_t j = 0; j < c; ++j) key[w + j] = static_cast<std::uint64_t>(base) + tmp[j];
            w += c;
        }
        for (; i < end; ++i)
            if (v[i] != 0.f) { key[w] = i; val[w++] = v[i]; }
    }
    return w;
}
}  // namespace HWY_NAMESPACE
}  // namespace logds::AGREE::coo::dense_simd
HWY_AFTER_NAMESPACE();
#if HWY_ONCE
namespace logds::AGREE::coo::dense_simd {
HWY_EXPORT(CountCapped);
HWY_EXPORT(Compact);
std::size_t count_nonzero(const float* v, std::size_t n) { return HWY_DYNAMIC_DISPATCH(CountCapped)(v, n, ~std::size_t{0}); }
std::size_t count_nonzero_capped(const float* v, std::size_t n, std::size_t cap) { return HWY_DYNAMIC_DISPATCH(CountCapped)(v, n, cap); }
std::size_t compact(const float* v, std::size_t n, std::uint64_t* key, float* val) { return HWY_DYNAMIC_DISPATCH(Compact)(v, n, key, val); }
}  // namespace logds::AGREE::coo::dense_simd
#endif
