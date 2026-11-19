// csf_simd.cpp - Highway kernels of the CSF join (see csf_simd.hpp). This file is compiled once per SIMD target (foreach_target.h) and
// dispatched at run time.
#include "logds/AGREE/computation_graph/components/nodes/ForeSum/kernels/csf_simd.hpp"

#include <cstdlib>
#include <cstring>
#include <string>

#undef HWY_TARGET_INCLUDE
#define HWY_TARGET_INCLUDE "computation_graph/components/nodes/ForeSum/kernels/csf_simd.cpp"
#include "hwy/foreach_target.h"  // must precede highway.h
#include "hwy/highway.h"

HWY_BEFORE_NAMESPACE();
namespace logds::AGREE::csf::simd {
namespace HWY_NAMESPACE {
namespace hn = hwy::HWY_NAMESPACE;

// o[v] += x0[v] * x1[v] * x2[v] (operands optional / scalar). Separate Mul and Add: bit-identical to the scalar loop.
template <int N>
void AxpyN(unsigned sc, std::int64_t n, float* o, const float* const* p) {
    const hn::ScalableTag<float> d;
    using V = hn::Vec<decltype(d)>;
    const std::size_t L = hn::Lanes(d);
    V s0 = hn::Zero(d), s1 = hn::Zero(d), s2 = hn::Zero(d);
    if constexpr (N >= 1) { if (sc & 1u) s0 = hn::Set(d, p[0][0]); }
    if constexpr (N >= 2) { if (sc & 2u) s1 = hn::Set(d, p[1][0]); }
    if constexpr (N >= 3) { if (sc & 4u) s2 = hn::Set(d, p[2][0]); }
    std::int64_t v = 0;
    const std::int64_t nv = n - static_cast<std::int64_t>(L) + 1;
    for (; v < nv; v += static_cast<std::int64_t>(L)) {
        V prod = (sc & 1u) ? s0 : hn::LoadU(d, p[0] + v);
        if constexpr (N >= 2) prod = hn::Mul(prod, (sc & 2u) ? s1 : hn::LoadU(d, p[1] + v));
        if constexpr (N >= 3) prod = hn::Mul(prod, (sc & 4u) ? s2 : hn::LoadU(d, p[2] + v));
        hn::StoreU(hn::Add(hn::LoadU(d, o + v), prod), d, o + v);
    }
    for (; v < n; ++v) {  // tail, same operation order
        float prod = (sc & 1u) ? p[0][0] : p[0][v];
        if constexpr (N >= 2) prod *= (sc & 2u) ? p[1][0] : p[1][v];
        if constexpr (N >= 3) prod *= (sc & 4u) ? p[2][0] : p[2][v];
        o[v] += prod;
    }
}
void AxpyDispatch(int n_ops, unsigned sc, std::int64_t n, float* o, const float* const* p) {
    switch (n_ops) {
        case 1: AxpyN<1>(sc, n, o, p); break;
        case 2: AxpyN<2>(sc, n, o, p); break;
        default: AxpyN<3>(sc, n, o, p); break;
    }
}

// o[v] = ((o[v] + a0*r0[v]) + a1*r1[v]) + ... for g <= 4 rows: one load and one store of o per group. fma = false: separate Mul and Add (bit-identical to g single axpy calls);
// fma = true: fused multiply-add (one rounding less per term: faster and more accurate, but not bit-equal to the reference order).
template <bool FMA>
void AxpyGroupT(std::int64_t n, float* o, int g, const float* a, const float* const* r) {
    const hn::ScalableTag<float> d;
    using V = hn::Vec<decltype(d)>;
    const std::size_t L = hn::Lanes(d);
    V s[4];
    for (int j = 0; j < g; ++j) s[j] = hn::Set(d, a[j]);
    std::int64_t v = 0;
    const std::int64_t nv = n - static_cast<std::int64_t>(L) + 1;
    for (; v < nv; v += static_cast<std::int64_t>(L)) {
        V acc = hn::LoadU(d, o + v);
        for (int j = 0; j < g; ++j) {
            const V x = hn::LoadU(d, r[j] + v);
            if constexpr (FMA) acc = hn::MulAdd(s[j], x, acc);
            else acc = hn::Add(acc, hn::Mul(s[j], x));
        }
        hn::StoreU(acc, d, o + v);
    }
    for (; v < n; ++v) {
        float t = o[v];
        for (int j = 0; j < g; ++j) { if constexpr (FMA) t = __builtin_fmaf(a[j], r[j][v], t); else t += a[j] * r[j][v]; }
        o[v] = t;
    }
}
void AxpyGroupDispatch(std::int64_t n, float* o, int g, const float* a, const float* const* r, bool fma) {
    if (fma) AxpyGroupT<true>(n, o, g, a, r);
    else AxpyGroupT<false>(n, o, g, a, r);
}


template <class D, class M>
inline std::uint64_t MaskBits(D d, M m) {  // lane mask -> bit t set iff lane t is true (<= 8 lanes: one byte)
    std::uint8_t bits[8] = {};
    hn::StoreMaskBits(d, m, bits);
    return bits[0];
}

// Block merge of two strictly increasing int32 lists: compares an L-lane block of a with every rotation of an L-lane block of b (all-pairs), emits the
// matching POSITIONS in ascending key order (so the join's summation order is untouched), then advances the block(s) whose last key is smaller.
// Restartable: ij = {i, j, done}. Stops when `cap` matches are buffered (done = 0) or when fewer than L entries remain in a list (done = 1; the caller
// finishes with a scalar merge from (i, j)). Lanes are capped at 8 (AVX2 width; AVX-512 / SVE use the same 8-lane loop, which is enough here).
std::size_t IntersectBlocks(const std::int32_t* a, std::size_t na, const std::int32_t* b, std::size_t nb, std::size_t* ij, std::int32_t* pa, std::int32_t* pb,
                            std::size_t cap) {
    const hn::CappedTag<std::int32_t, 8> d;
    const std::size_t L = hn::Lanes(d);
    std::int32_t tab[8][8];
    for (std::size_t r = 1; r < L; ++r)
        for (std::size_t l = 0; l < L; ++l) tab[r][l] = static_cast<std::int32_t>((l + r) % L);
    std::size_t i = ij[0], j = ij[1], k = 0;
    while (i + L <= na && j + L <= nb) {
        if (k + L > cap) { ij[0] = i; ij[1] = j; ij[2] = 0; return k; }
        const auto va = hn::LoadU(d, a + i);
        const auto vb = hn::LoadU(d, b + j);
        std::uint64_t any = MaskBits(d, hn::Eq(va, vb));
        std::int8_t rot[8];
        for (std::uint64_t m = any; m; m &= m - 1) rot[__builtin_ctzll(m)] = 0;
        for (std::size_t r = 1; r < L; ++r) {
            const auto idx = hn::SetTableIndices(d, tab[r]);
            std::uint64_t m = MaskBits(d, hn::Eq(va, hn::TableLookupLanes(vb, idx)));
            any |= m;
            for (; m; m &= m - 1) rot[__builtin_ctzll(m)] = static_cast<std::int8_t>(r);
        }
        for (std::uint64_t m = any; m; m &= m - 1) {
            const std::size_t t = static_cast<std::size_t>(__builtin_ctzll(m));
            pa[k] = static_cast<std::int32_t>(i + t);
            pb[k] = static_cast<std::int32_t>(j + (t + static_cast<std::size_t>(rot[t])) % L);
            ++k;
        }
        const std::int32_t amax = a[i + L - 1], bmax = b[j + L - 1];
        if (amax <= bmax) i += L;
        if (bmax <= amax) j += L;
    }
    ij[0] = i; ij[1] = j; ij[2] = 1;
    return k;
}

// Word-parallel AND of two bitmaps (a vector of 64-bit words at a time skips empty stretches), then the set bits are expanded to (coordinate, rank_a,
// rank_b). The rank of bit b of word w inside a fibre is pre[w] + popcount(word & (bit - 1)); popcnt is part of every x86 target from SSE4 up.
std::size_t BitmapAndRank(const std::uint64_t* A, const std::uint32_t* preA, const std::uint64_t* B, const std::uint32_t* preB, std::size_t* st, std::size_t w_end,
                          std::int32_t* u, std::int32_t* ra, std::int32_t* rb, std::size_t cap) {
    const hn::ScalableTag<std::uint64_t> d;
    const std::size_t L = hn::Lanes(d);
    std::size_t w = st[0], k = 0;
    while (w < w_end) {
        if (w + L <= w_end && hn::AllTrue(d, hn::Eq(hn::And(hn::LoadU(d, A + w), hn::LoadU(d, B + w)), hn::Zero(d)))) { w += L; continue; }
        const std::uint64_t x0 = A[w] & B[w];
        if (x0) {
            if (k + 64 > cap) { st[0] = w; st[1] = 0; return k; }
            for (std::uint64_t x = x0; x; x &= x - 1) {
                const std::uint64_t below = (x & (~x + 1)) - 1;
                u[k] = static_cast<std::int32_t>(w * 64 + static_cast<std::size_t>(__builtin_ctzll(x)));
                ra[k] = static_cast<std::int32_t>(preA[w] + static_cast<std::uint32_t>(__builtin_popcountll(A[w] & below)));
                rb[k] = static_cast<std::int32_t>(preB[w] + static_cast<std::uint32_t>(__builtin_popcountll(B[w] & below)));
                ++k;
            }
        }
        ++w;
    }
    st[0] = w_end; st[1] = 1;
    return k;
}
std::size_t BitmapProbe(const std::int32_t* a, std::size_t na, std::size_t* st, const std::uint64_t* B, const std::uint32_t* preB, std::int32_t* qa, std::int32_t* rb,
                        std::size_t cap) {
    std::size_t i = st[0], k = 0;
    for (; i < na && k < cap; ++i) {
        const std::uint32_t c = static_cast<std::uint32_t>(a[i]);
        const std::uint64_t word = B[c >> 6];
        if ((word >> (c & 63u)) & 1u) {
            qa[k] = static_cast<std::int32_t>(i);
            rb[k] = static_cast<std::int32_t>(preB[c >> 6] + static_cast<std::uint32_t>(__builtin_popcountll(word & ((1ull << (c & 63u)) - 1ull))));
            ++k;
        }
    }
    st[0] = i; st[1] = i >= na;
    return k;
}

std::int64_t TargetId() { return HWY_TARGET; }
std::size_t LanesF32() { return hn::Lanes(hn::ScalableTag<float>()); }
std::size_t LanesF64() { return hn::Lanes(hn::ScalableTag<double>()); }

}  // namespace HWY_NAMESPACE
}  // namespace logds::AGREE::csf::simd
HWY_AFTER_NAMESPACE();

#if HWY_ONCE
namespace logds::AGREE::csf::simd {
HWY_EXPORT(AxpyDispatch);
HWY_EXPORT(TargetId);
HWY_EXPORT(LanesF32);
HWY_EXPORT(LanesF64);
HWY_EXPORT(IntersectBlocks);
HWY_EXPORT(BitmapAndRank);
HWY_EXPORT(BitmapProbe);
HWY_EXPORT(AxpyGroupDispatch);

void axpy_group(std::int64_t n, float* o, int g, const float* a, const float* const* r, bool fma) { HWY_DYNAMIC_DISPATCH(AxpyGroupDispatch)(n, o, g, a, r, fma); }

void axpy_unit(int n_ops, unsigned scalar_mask, std::int64_t n, float* o, const float* const* p) { HWY_DYNAMIC_DISPATCH(AxpyDispatch)(n_ops, scalar_mask, n, o, p); }

std::size_t intersect_blocks(const std::int32_t* a, std::size_t na, const std::int32_t* b, std::size_t nb, std::size_t* ij, std::int32_t* pa, std::int32_t* pb,
                             std::size_t cap) {
    return HWY_DYNAMIC_DISPATCH(IntersectBlocks)(a, na, b, nb, ij, pa, pb, cap);
}

std::size_t bitmap_and_rank(const std::uint64_t* A, const std::uint32_t* preA, const std::uint64_t* B, const std::uint32_t* preB, std::size_t* st, std::size_t w_end,
                            std::int32_t* u, std::int32_t* ra, std::int32_t* rb, std::size_t cap) {
    return HWY_DYNAMIC_DISPATCH(BitmapAndRank)(A, preA, B, preB, st, w_end, u, ra, rb, cap);
}
std::size_t bitmap_probe(const std::int32_t* a, std::size_t na, std::size_t* st, const std::uint64_t* B, const std::uint32_t* preB, std::int32_t* qa, std::int32_t* rb,
                         std::size_t cap) {
    return HWY_DYNAMIC_DISPATCH(BitmapProbe)(a, na, st, B, preB, qa, rb, cap);
}

bool set_max_target(const char* name) {
    const std::string s = name ? name : "auto";
    int64_t mask = 0;
    if (s == "auto") mask = hwy::SupportedTargets();
    else if (s == "avx3" || s == "avx512") mask = HWY_AVX3 | HWY_AVX2 | HWY_SSE4 | HWY_SSSE3 | HWY_SSE2 | HWY_EMU128;
    else if (s == "avx2") mask = HWY_AVX2 | HWY_SSE4 | HWY_SSSE3 | HWY_SSE2 | HWY_EMU128;
    else if (s == "sse4") mask = HWY_SSE4 | HWY_SSSE3 | HWY_SSE2 | HWY_EMU128;
    else if (s == "ssse3") mask = HWY_SSSE3 | HWY_SSE2 | HWY_EMU128;
    else if (s == "sse2") mask = HWY_SSE2 | HWY_EMU128;
    else if (s == "scalar") mask = HWY_EMU128;
    else return false;
    hwy::SetSupportedTargetsForTest(mask & hwy::SupportedTargets() ? (mask & hwy::SupportedTargets()) : mask);
    return true;
}

const char* target_name() { return hwy::TargetName(HWY_DYNAMIC_DISPATCH(TargetId)()); }
std::size_t lanes_f32() { return HWY_DYNAMIC_DISPATCH(LanesF32)(); }
std::size_t lanes_f64() { return HWY_DYNAMIC_DISPATCH(LanesF64)(); }

namespace {
struct EnvInit {  // LOGDS_SIMD caps the target before the first kernel call
    EnvInit() { if (const char* e = std::getenv("LOGDS_SIMD")) set_max_target(e); }
} env_init;
}  // namespace
}  // namespace logds::AGREE::csf::simd
#endif
