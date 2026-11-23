// csf_simd.cpp - Highway kernels of the CSF join (see csf_simd.hpp). This file is compiled once per SIMD target (foreach_target.h) and
// dispatched at run time.
#include "logds/AGREE/computation_graph/components/nodes/ForeSum/kernels/csf_simd.hpp"

#include <algorithm>
#include <chrono>
#include <numeric>
#include <random>
#include <algorithm>
#include <vector>
#include <cstdlib>
#include <sys/mman.h>
#include <unistd.h>
#include <cstring>
#include <string>

#undef HWY_TARGET_INCLUDE
#define HWY_TARGET_INCLUDE "computation_graph/components/nodes/ForeSum/kernels/csf_simd.cpp"
#include "hwy/foreach_target.h"  // must precede highway.h
#include "hwy/highway.h"
#include "hwy/aligned_allocator.h"   // AllocateAligned (L1 port probes)
#include "hwy/nanobenchmark.h"   // PreventElision (op-cost probe)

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


// Op-cost probe (hw/machine.hpp OpKind): ns per ONE operation, as the min of 5 timed loops. `k` independent chains measure the throughput (all issue ports busy), one chain the latency (each op waits for the
// previous result). Constants keep the values finite and normal (no denormal slow path). `which` is machine::OpKind (kept an int here: this file does not depend on hw/).
template <class D, class V, int K, class Step>
HWY_INLINE double TimeVec(const D d, double c, Step step, std::int64_t iters) {
    double best = 1e30; using T = hn::TFromD<D>;
    for (int trial = 0; trial < 5; ++trial) {
        V a0 = hn::Set(d, static_cast<T>(c)), a1 = a0, a2 = a0, a3 = a0, a4 = a0, a5 = a0, a6 = a0, a7 = a0;
        const auto t0 = std::chrono::steady_clock::now();
        for (std::int64_t i = 0; i < iters; ++i) {
            a0 = step(a0);
            if constexpr (K > 1) { a1 = step(a1); a2 = step(a2); a3 = step(a3); a4 = step(a4); a5 = step(a5); a6 = step(a6); a7 = step(a7); }
        }
        const auto t1 = std::chrono::steady_clock::now();
        double sink = static_cast<double>(hn::GetLane(a0)) + (K > 1 ? static_cast<double>(hn::GetLane(a1)) + static_cast<double>(hn::GetLane(a2)) + static_cast<double>(hn::GetLane(a3)) + static_cast<double>(hn::GetLane(a4)) + static_cast<double>(hn::GetLane(a5)) + static_cast<double>(hn::GetLane(a6)) + static_cast<double>(hn::GetLane(a7)) : 0.0);
        hwy::PreventElision(sink);
        best = std::min(best, std::chrono::duration<double, std::nano>(t1 - t0).count() / (static_cast<double>(iters) * K));
    }
    return best;
}
template <class T, int K, class Step>
double TimeScalar(T init, Step step, std::int64_t iters) {   // a plain dependent chain: the compiler may not reorder floating-point operations, so each op waits for the previous one
    double best = 1e30;
    for (int trial = 0; trial < 5; ++trial) {
        T a = init; const auto t0 = std::chrono::steady_clock::now();
        for (std::int64_t i = 0; i < iters; ++i) a = step(a);
        const auto t1 = std::chrono::steady_clock::now();
        hwy::PreventElision(a);
        best = std::min(best, std::chrono::duration<double, std::nano>(t1 - t0).count() / static_cast<double>(iters));
    }
    return best;
}

// L1 port probes: vector loads / stores / gathers over an L1-resident buffer (4 KiB: 64 vectors of 16 floats; the address rotates so that the compiler can neither hoist nor merge the accesses).
// A loaded vector is consumed by an empty asm statement (no ALU instruction competes with the load ports).
// The operand is the native register of the vector (v.raw: __m128 / __m256 / __m512) with constraint "v" (any SSE/AVX/AVX-512 register, gcc and clang/icx alike); passing the Highway wrapper itself
// with "x" fails on clang-based compilers (icx/icpx: "indirect register inputs") and "x" cannot name zmm16-31. Emulated targets (EMU128 / SCALAR) have no register: lane extract instead.
template <class V> HWY_INLINE void Consume(V v) {
#if HWY_ARCH_X86 && HWY_TARGET != HWY_EMU128 && HWY_TARGET != HWY_SCALAR
    asm volatile("" : : "v"(v.raw) : "memory");
#else
    hwy::PreventElision(hn::GetLane(v));
#endif
}
double L1Mem(int what, std::int64_t iters) {
    const hn::ScalableTag<float> d; const std::size_t L = hn::Lanes(d); constexpr std::size_t kBytes = 4096; const std::size_t nv = kBytes / (L * sizeof(float));
    auto buf = hwy::AllocateAligned<float>(kBytes / sizeof(float) + L); auto idx = hwy::AllocateAligned<std::int32_t>(1024 + L);
    for (std::size_t i = 0; i < kBytes / sizeof(float); ++i) buf[i] = 1.0f + static_cast<float>(i & 7);
    std::uint32_t r = 12345; for (std::size_t i = 0; i < 1024 + L; ++i) { r = r * 1664525u + 1013904223u; idx[i] = static_cast<std::int32_t>((r >> 8) & (kBytes / sizeof(float) - 1)); }
    const auto cst = hn::Set(d, 1.5f); double best = 1e30; const std::size_t mask = nv - 1;   // nv is a power of two
    for (int trial = 0; trial < 5; ++trial) {
        const auto t0 = std::chrono::steady_clock::now(); std::size_t o = 0;
        if (what == 0) for (std::int64_t i = 0; i < iters; ++i, o += 8) { for (int k = 0; k < 8; ++k) Consume(hn::Load(d, buf.get() + ((o + static_cast<std::size_t>(k)) & mask) * L)); }
        else if (what == 1) for (std::int64_t i = 0; i < iters; ++i, o += 8) { for (int k = 0; k < 8; ++k) hn::Store(cst, d, buf.get() + ((o + static_cast<std::size_t>(k)) & mask) * L); hwy::PreventElision(*buf.get()); }
        else for (std::int64_t i = 0; i < iters; ++i, o += 8) { for (int k = 0; k < 8; ++k) Consume(hn::GatherIndex(d, buf.get(), hn::Load(hn::ScalableTag<std::int32_t>(), idx.get() + ((o + static_cast<std::size_t>(k)) & 63) * L))); }
        const auto t1 = std::chrono::steady_clock::now(); hwy::PreventElision(*buf.get());
        best = std::min(best, std::chrono::duration<double, std::nano>(t1 - t0).count() / (static_cast<double>(iters) * 8.0));
    }
    return best;
}

// Probe buffer with a selectable page backing (THP probe): LOGDS_THP=1 -> 2 MiB aligned + MADV_HUGEPAGE, =0 -> MADV_NOHUGEPAGE, unset -> the OS default as before. Returns nullptr on failure.
static void* probe_alloc(std::size_t bytes) {
    const char* e = std::getenv("LOGDS_THP"); const std::size_t pg = static_cast<std::size_t>(sysconf(_SC_PAGESIZE)); const std::size_t huge = std::size_t(2) << 20; void* mem = nullptr;
    if (e && e[0] == '1') { const std::size_t b = ((bytes + huge - 1) / huge) * huge; if (posix_memalign(&mem, huge, b) != 0) return nullptr; madvise(mem, b, MADV_HUGEPAGE); return mem; }
    if (posix_memalign(&mem, pg, ((bytes + pg - 1) / pg) * pg) != 0) return nullptr; if (e && e[0] == '0') madvise(mem, ((bytes + pg - 1) / pg) * pg, MADV_NOHUGEPAGE); return mem;
}

// ns per VECTOR GATHER (hn::GatherIndex, L lanes of random float indices) over a table of `span_bytes` (4 KiB pages as allocated by the OS): the loop of the cell-vectorised kernels (two independent gathers per step feeding one dependent FMA).
// Prices a gather the way the instruction really runs (uop serialisation, lines in flight, page walks), not as independent loads; indices stream from a 4 MiB list (sequential, prefetched).
double vgather_span_ns(std::size_t span_bytes, std::size_t window_bytes, std::size_t steps) {
    const hn::ScalableTag<float> d; const hn::ScalableTag<std::int32_t> di; const std::size_t L = hn::Lanes(d);
    const std::size_t elems = std::max<std::size_t>(span_bytes / sizeof(float), L), nidx = std::size_t(1) << 20;
    const std::size_t win = std::clamp<std::size_t>(window_bytes ? window_bytes / sizeof(float) : elems, L, elems);          // random picks fall inside a window of `win` floats; the window advances by itself (a row / tile at a time) through the span and wraps
    void* mem = nullptr; const std::size_t pg = static_cast<std::size_t>(sysconf(_SC_PAGESIZE)); const std::size_t bytes = ((elems * sizeof(float) + pg - 1) / pg) * pg;
    mem = probe_alloc(bytes); if (!mem) return 0.0; float* buf = static_cast<float*>(mem); void* mem2 = probe_alloc(bytes); if (!mem2) return 0.0; float* buf2 = static_cast<float*>(mem2);       // two tables like the kernel's A and B
    for (std::size_t i = 0; i < elems; ++i) { buf[i] = 1.0f + static_cast<float>(i & 7); buf2[i] = buf[i]; }          // first touch: the pages exist before the timing
    auto idx = hwy::AllocateAligned<std::int32_t>(nidx + L); std::uint64_t r = 88172645463325252ull;
    if (steps == 0) {
    for (std::size_t i = 0; i < nidx + L; ++i) { r ^= r << 13; r ^= r >> 7; r ^= r << 17; const std::size_t step = i / (2 * L), base = (step * win) % elems; idx[i] = static_cast<std::int32_t>((base + r % win) % elems); }
    } else {          // strided lanes (cell-vectorised kernels): a block of `steps` steps keeps its L random columns inside one window (row) and moves every lane by one window per step; A and B gathers independent
        std::vector<std::int64_t> cols(2 * L);
        for (std::size_t g2 = 0; g2 < nidx / (2 * L); ++g2) {
            const std::size_t t = g2 % steps; if (t == 0) for (auto& c : cols) { r ^= r << 13; r ^= r >> 7; r ^= r << 17; c = static_cast<std::int64_t>(r % win); }
            for (std::size_t j = 0; j < 2 * L; ++j) idx[g2 * 2 * L + j] = static_cast<std::int32_t>((static_cast<std::size_t>(cols[j]) + t * win) % elems);
        }
    }
    double best = 1e30; auto acc = hn::Zero(d);
    for (int trial = 0; trial < 5; ++trial) {
        const auto t0 = std::chrono::steady_clock::now();
        for (std::size_t o = 0; o + 2 * L <= nidx; o += 2 * L) acc = hn::MulAdd(hn::GatherIndex(d, buf, hn::LoadU(di, idx.get() + o)), hn::GatherIndex(d, buf2, hn::LoadU(di, idx.get() + o + L)), acc);
        const auto t1 = std::chrono::steady_clock::now(); hwy::PreventElision(hn::GetLane(acc));
        best = std::min(best, std::chrono::duration<double, std::nano>(t1 - t0).count() / (static_cast<double>(nidx) / static_cast<double>(L)));
    }
    std::free(mem); std::free(mem2); return best;
}

// Differential experiment (calibration/diagnosis only): the DotCellsVec loop and variants that change ONE property at a time, ns per vector gather.
//  0 the kernel loop (indices from va += stride)   1 indices from a precomputed table (same addresses)   2 A and B are one table   3 offB = offA (same columns)
//  4 each step draws FRESH random columns (no fixed lane columns)   5 columns sorted ascending inside the block   6 one gather per step (A only)   7 offsets clustered (8 lanes within 16 floats)
double cells_variant_ns(int variant, std::size_t nnz, std::size_t n, std::size_t W) {
    const hn::ScalableTag<float> d; const hn::RebindToSigned<decltype(d)> di; const std::size_t L = hn::Lanes(d);
    auto A = hwy::AllocateAligned<float>(n * W), B = hwy::AllocateAligned<float>(n * W); std::uint64_t r = 88172645463325252ull; auto rng = [&] { r ^= r << 13; r ^= r >> 7; r ^= r << 17; return r; };
    for (std::size_t i = 0; i < n * W; ++i) { A[i] = 1.0f + float(i & 7); B[i] = A[i] * 0.5f; }
    std::vector<std::int32_t> oa(nnz), ob(nnz); for (std::size_t e = 0; e < nnz; ++e) { oa[e] = std::int32_t(rng() % W); ob[e] = variant == 3 ? oa[e] : std::int32_t(rng() % W); }
    if (variant == 5) for (std::size_t e = 0; e + L <= nnz; e += L) { std::sort(oa.begin() + e, oa.begin() + e + L); std::sort(ob.begin() + e, ob.begin() + e + L); }
    if (variant == 7) for (std::size_t e = 0; e + L <= nnz; e += L) { const std::int32_t ba = oa[e] & ~15, bb = ob[e] & ~15; for (std::size_t q = 0; q < L; ++q) { oa[e + q] = ba + std::int32_t(q); ob[e + q] = bb + std::int32_t(q); } }
    const float* Bp = (variant == 2) ? A.get() : B.get(); const std::size_t blocks = nnz / L;
    std::vector<std::int32_t> tab; if (variant == 1 || variant == 4) { tab.resize(blocks * n * 2 * L); for (std::size_t b = 0; b < blocks; ++b) for (std::size_t t = 0; t < n; ++t) for (std::size_t q = 0; q < L; ++q) {
        const std::int32_t ca = variant == 4 ? std::int32_t(rng() % W) : oa[b * L + q], cb = variant == 4 ? std::int32_t(rng() % W) : ob[b * L + q];
        tab[((b * n + t) * 2) * L + q] = ca + std::int32_t(t * W); tab[((b * n + t) * 2 + 1) * L + q] = cb + std::int32_t(t * W); } }
    std::vector<float> out(nnz); double best = 1e30; const auto vs = hn::Set(di, std::int32_t(W));
    for (int trial = 0; trial < 5; ++trial) {
        const auto t0 = std::chrono::steady_clock::now();
        for (std::size_t b = 0; b < blocks; ++b) {
            auto acc = hn::Zero(d);
            if (variant == 1 || variant == 4) { const std::int32_t* tp = tab.data() + b * n * 2 * L; for (std::size_t t = 0; t < n; ++t) acc = hn::MulAdd(hn::GatherIndex(d, A.get(), hn::LoadU(di, tp + 2 * t * L)), hn::GatherIndex(d, Bp, hn::LoadU(di, tp + (2 * t + 1) * L)), acc); }
            else { auto va = hn::LoadU(di, oa.data() + b * L), vb = hn::LoadU(di, ob.data() + b * L);
                if (variant == 6) for (std::size_t t = 0; t < n; ++t) { acc = hn::Add(acc, hn::GatherIndex(d, A.get(), va)); va = hn::Add(va, vs); }
                else for (std::size_t t = 0; t < n; ++t) { acc = hn::MulAdd(hn::GatherIndex(d, A.get(), va), hn::GatherIndex(d, Bp, vb), acc); va = hn::Add(va, vs); vb = hn::Add(vb, vs); } }
            hn::StoreU(acc, d, out.data() + b * L);
        }
        const auto t1 = std::chrono::steady_clock::now(); hwy::PreventElision(out[0]);
        best = std::min(best, std::chrono::duration<double, std::nano>(t1 - t0).count() / (double(blocks) * double(n) * (variant == 6 ? 1.0 : 2.0)));
    }
    return best;
}

// Run-walk probe (calibration only): visit many RUNS of `run_bytes` contiguous bytes inside a table of `span_bytes`, with `fma` dependent FMAs per loaded vector between the loads.
// One function answers three questions about the machine, each as a measured grid (nothing assumes a cache geometry):
//   mode 0  run starts uniformly random, `fma` swept      -> memory-level parallelism UNDER COMPUTE (how many run starts overlap when each run also carries work: the instruction window, not the MSHR count)
//   mode 1  run starts at i * stride_bytes (mod span)     -> hardware prefetch of constant-stride runs (short runs, strides beyond the stream prefetcher's reach) vs mode 0 at the same span/run
//   mode 2  K = span/stride lines at i * stride, cycled    -> set conflicts: strides that map K lines onto few sets (virtual or physical indexing, any level) show as a cliff in ns per access
// Returns ns per run (mode 0/1) or ns per line access (mode 2).
double runwalk_ns(int mode, std::size_t span_bytes, std::size_t run_bytes, std::size_t stride_bytes, int fma) {
    const hn::ScalableTag<float> d; const std::size_t L = hn::Lanes(d), vb = L * sizeof(float);
    const std::size_t run = std::max<std::size_t>((run_bytes / vb) * vb, vb), nv = run / vb, span = std::max(span_bytes, run * 2);
    const std::size_t pg = static_cast<std::size_t>(sysconf(_SC_PAGESIZE)); void* mem = probe_alloc(span + run); if (!mem) return 0.0;
    float* buf = static_cast<float*>(mem); for (std::size_t i = 0; i < (span + run) / sizeof(float); ++i) buf[i] = 1.0f + float(i & 7);      // first touch before timing
    const std::size_t nruns = std::size_t(1) << 16; std::vector<std::uint64_t> off(nruns); std::uint64_t r = 88172645463325252ull;
    const std::size_t slots = std::max<std::size_t>(span / run, 1);
    for (std::size_t i = 0; i < nruns; ++i) {
        r ^= r << 13; r ^= r >> 7; r ^= r << 17;
        if (mode == 0) off[i] = (r % slots) * run;
        else if (mode == 1) off[i] = (i * stride_bytes) % (slots * run);
        else off[i] = (i % std::max<std::size_t>(span / std::max<std::size_t>(stride_bytes, vb), 1)) * std::max<std::size_t>(stride_bytes, vb);
    }
    const float* base = buf; const auto cst = hn::Set(d, 0.999f); double best = 1e30; auto acc = hn::Zero(d);
    for (int trial = 0; trial < 5; ++trial) {
        const auto t0 = std::chrono::steady_clock::now();
        for (std::size_t i = 0; i < nruns; ++i) {
            const float* p = base + off[i] / sizeof(float);
            for (std::size_t v = 0; v < nv; ++v) { const auto x = hn::LoadU(d, p + v * L); acc = hn::MulAdd(x, cst, acc); for (int j = 1; j < fma; ++j) acc = hn::MulAdd(acc, cst, x); }
        }
        const auto t1 = std::chrono::steady_clock::now(); hwy::PreventElision(hn::GetLane(acc));
        best = std::min(best, std::chrono::duration<double, std::nano>(t1 - t0).count() / double(nruns));
    }
    std::free(mem); return best;
}

// y += a * x over a 256-float row, repeated, in L1 (two 16 KiB buffers): the real read-modify-write kernel loop (2 unaligned loads + FMA + unaligned store + induction), ns per vector. `unaligned`: x is 16 B and y 4096+32 B past a
// 64 B boundary (what ordinary std::vector rows of odd length give; captures split-line accesses and 4 KiB-alias disambiguation); otherwise both are 64 B aligned with y - x = 8192 + 64.
double RmwL1(bool unaligned, std::int64_t iters) {
    const hn::ScalableTag<float> d; const std::size_t L = hn::Lanes(d); constexpr std::size_t kElems = 256;
    auto buf = hwy::AllocateAligned<float>(16384 / sizeof(float) * 2 + 64);
    for (std::size_t i = 0; i < 16384 / sizeof(float) * 2; ++i) buf[i] = 1.0f;
    const float* x = buf.get() + (unaligned ? 4 : 0); float* y = buf.get() + (unaligned ? 1024 + 8 : 2048 + 16);
    const auto alpha = hn::Set(d, 1.00001f); double best = 1e30; const std::int64_t rows = std::max<std::int64_t>(1, iters / 16);
    for (int trial = 0; trial < 7; ++trial) {
        const auto t0 = std::chrono::steady_clock::now();
        for (std::int64_t r = 0; r < rows; ++r) { for (std::size_t i = 0; i + L <= kElems; i += L) hn::StoreU(hn::MulAdd(hn::LoadU(d, x + i), alpha, hn::LoadU(d, y + i)), d, y + i); }
        const auto t1 = std::chrono::steady_clock::now(); hwy::PreventElision(*y);        // (not read inside the row loop: that would add a store-to-load dependency the real kernel does not have)
        best = std::min(best, std::chrono::duration<double, std::nano>(t1 - t0).count() / (static_cast<double>(rows) * static_cast<double>(kElems / L)));
    }
    return best;
}
// Streaming bandwidth: GB/s over a working set of `bytes` (re-read repeatedly, so it lives in the cache level it fits). mode 0 = read-only sum (4 accumulators); mode 1 = axpy y += a*x on two buffers of bytes/2 (2 reads + 1 write per element,
// bytes counted = 3/2 of the working set per sweep). The buffer is 2 MiB aligned with MADV_HUGEPAGE. min of 3 trials of >= 256 MiB moved.
double StreamGBs(int mode, std::size_t bytes) {
    const hn::ScalableTag<float> d; const std::size_t L = hn::Lanes(d); bytes = std::max<std::size_t>(bytes, 8 * L * sizeof(float));
    const std::size_t half = (bytes / 2) / (L * sizeof(float)) * L;   // floats per buffer in mode 1
    const std::size_t n0 = bytes / sizeof(float) / (4 * L) * (4 * L);
    void* mem = nullptr; if (posix_memalign(&mem, std::size_t(2) << 20, bytes + (std::size_t(2) << 20)) != 0) return 0.0;
#ifdef MADV_HUGEPAGE
    madvise(mem, bytes + (std::size_t(2) << 20), MADV_HUGEPAGE);
#endif
    float* x = static_cast<float*>(mem); for (std::size_t i = 0; i < bytes / sizeof(float); ++i) x[i] = 0.5f + static_cast<float>(i & 3);
    float* y = x + half; const auto a = hn::Set(d, 0.999f); double best = 0.0;
    const double moved = mode == 0 || mode == 2 ? static_cast<double>(n0) * sizeof(float) : 3.0 * static_cast<double>(half) * sizeof(float);   // mode 2: store-only fill of the whole buffer (write-allocate + write-back, nothing read)
    const std::int64_t reps = std::max<std::int64_t>(1, static_cast<std::int64_t>(256.0 * 1048576.0 / moved));
    for (int trial = 0; trial < 3; ++trial) {
        const auto t0 = std::chrono::steady_clock::now(); auto s0 = hn::Zero(d), s1 = s0, s2 = s0, s3 = s0;
        for (std::int64_t r = 0; r < reps; ++r) {
            if (mode == 0) for (std::size_t i = 0; i < n0; i += 4 * L) { s0 = hn::Add(s0, hn::LoadU(d, x + i)); s1 = hn::Add(s1, hn::LoadU(d, x + i + L)); s2 = hn::Add(s2, hn::LoadU(d, x + i + 2 * L)); s3 = hn::Add(s3, hn::LoadU(d, x + i + 3 * L)); }
            else if (mode == 2) for (std::size_t i = 0; i < n0; i += 4 * L) { hn::StoreU(a, d, x + i); hn::StoreU(a, d, x + i + L); hn::StoreU(a, d, x + i + 2 * L); hn::StoreU(a, d, x + i + 3 * L); }
            else for (std::size_t i = 0; i + L <= half; i += L) hn::StoreU(hn::MulAdd(a, hn::LoadU(d, x + i), hn::LoadU(d, y + i)), d, y + i);
        }
        const auto t1 = std::chrono::steady_clock::now(); hwy::PreventElision(hn::GetLane(hn::Add(hn::Add(s0, s1), hn::Add(s2, s3)))); hwy::PreventElision(y[0]);
        best = std::max(best, moved * static_cast<double>(reps) / std::chrono::duration<double, std::nano>(t1 - t0).count());   // bytes per ns = GB/s
    }
    std::free(mem); return best;
}

// Effective bandwidth (GB/s of logical bytes) of visiting random `run_bytes`-long contiguous chunks of a `span_bytes` buffer in random order (default 4 KiB pages): the start-up latency of each chunk, the stream prefetcher's warm-up and the
// sustained bandwidth in ONE number per (span, run). mode 0 = read (sum of the chunk), mode 1 = read-modify-write of the chunk (y = a*y; logical bytes = the chunk once, the write-allocate / write-back cost is inside the rate).
double ChunkGBs(int mode, std::size_t span_bytes, std::size_t run_bytes) {
    const hn::ScalableTag<float> d; const std::size_t L = hn::Lanes(d); const std::size_t vb = L * sizeof(float);
    run_bytes = std::max<std::size_t>(vb, run_bytes / vb * vb); span_bytes = std::max(span_bytes, run_bytes);
    const std::size_t chunks = std::max<std::size_t>(1, span_bytes / run_bytes), run_f = run_bytes / sizeof(float);
    void* mem = nullptr; if (posix_memalign(&mem, static_cast<std::size_t>(sysconf(_SC_PAGESIZE) > 0 ? sysconf(_SC_PAGESIZE) : 4096), chunks * run_bytes) != 0) return 0.0;
#ifdef MADV_NOHUGEPAGE
    madvise(mem, chunks * run_bytes, MADV_NOHUGEPAGE);
#endif
    float* buf = static_cast<float*>(mem); for (std::size_t i = 0; i < chunks * run_f; ++i) buf[i] = 1.0f;
    std::vector<std::uint32_t> order(chunks); std::iota(order.begin(), order.end(), 0u); std::mt19937 rng(42); std::shuffle(order.begin(), order.end(), rng);
    const std::size_t work = std::max<std::size_t>(chunks * run_bytes, std::size_t(24) << 20), visits = work / run_bytes; const auto alpha = hn::Set(d, 1.00001f); double best = 0.0;
    for (int trial = 0; trial < 3; ++trial) {
        auto s0 = hn::Zero(d), s1 = s0;
        const auto t0 = std::chrono::steady_clock::now();
        for (std::size_t v = 0; v < visits; ++v) {
            float* c = buf + static_cast<std::size_t>(order[v % chunks]) * run_f; std::size_t i = 0;
            if (mode == 0) { for (; i + 2 * L <= run_f; i += 2 * L) { s0 = hn::Add(s0, hn::LoadU(d, c + i)); s1 = hn::Add(s1, hn::LoadU(d, c + i + L)); } for (; i + L <= run_f; i += L) s0 = hn::Add(s0, hn::LoadU(d, c + i)); }
            else for (; i + L <= run_f; i += L) hn::StoreU(hn::Mul(hn::LoadU(d, c + i), alpha), d, c + i);
        }
        const auto t1 = std::chrono::steady_clock::now(); hwy::PreventElision(hn::GetLane(hn::Add(s0, s1))); hwy::PreventElision(buf[0]);
        best = std::max(best, static_cast<double>(visits * run_bytes) / std::chrono::duration<double, std::nano>(t1 - t0).count());
    }
    std::free(mem); return best;
}

// Read bandwidth (GB/s of logical bytes) of visiting random `run_bytes` chunks where `touched_bytes` of distinct chunks (the cache footprint) are scattered over a `span_bytes` address range (the page reach), 4 KiB pages, visit order shuffled.
// touched decides the cache level a re-visit hits; span decides the STLB / page-walk pressure: 2 MB touched over 128 MB behaves like L2/L3 hits that each pay a page walk.
double SpanGBs(std::size_t touched_bytes, std::size_t span_bytes, std::size_t run_bytes) {
    const hn::ScalableTag<float> d; const std::size_t L = hn::Lanes(d), vb = L * sizeof(float);
    run_bytes = std::max<std::size_t>(vb, run_bytes / vb * vb); span_bytes = std::max(span_bytes, touched_bytes);
    const std::size_t rf = run_bytes / sizeof(float), slots = std::max<std::size_t>(2, span_bytes / run_bytes), active = std::clamp<std::size_t>(touched_bytes / run_bytes, 1, slots);
    void* mem = nullptr; if (posix_memalign(&mem, static_cast<std::size_t>(sysconf(_SC_PAGESIZE) > 0 ? sysconf(_SC_PAGESIZE) : 4096), slots * run_bytes) != 0) return 0.0;
#ifdef MADV_NOHUGEPAGE
    madvise(mem, slots * run_bytes, MADV_NOHUGEPAGE);
#endif
    float* buf = static_cast<float*>(mem); for (std::size_t i = 0; i < slots * rf; ++i) buf[i] = 1.0f;
    std::vector<std::uint32_t> all(slots); std::iota(all.begin(), all.end(), 0u); std::mt19937 rng(1337); std::shuffle(all.begin(), all.end(), rng); all.resize(active); std::shuffle(all.begin(), all.end(), rng);
    const std::size_t steps = std::max<std::size_t>(active * 3, (std::size_t(24) << 20) / run_bytes); double best = 0.0;
    for (int trial = 0; trial < 3; ++trial) {
        auto s0 = hn::Zero(d), s1 = s0;
        const auto t0 = std::chrono::steady_clock::now();
        for (std::size_t v = 0; v < steps; ++v) { const float* c = buf + static_cast<std::size_t>(all[v % active]) * rf; std::size_t i = 0;
            for (; i + 2 * L <= rf; i += 2 * L) { s0 = hn::Add(s0, hn::LoadU(d, c + i)); s1 = hn::Add(s1, hn::LoadU(d, c + i + L)); } for (; i + L <= rf; i += L) s0 = hn::Add(s0, hn::LoadU(d, c + i)); }
        const auto t1 = std::chrono::steady_clock::now(); hwy::PreventElision(hn::GetLane(hn::Add(s0, s1)));
        best = std::max(best, static_cast<double>(steps * run_bytes) / std::chrono::duration<double, std::nano>(t1 - t0).count());
    }
    std::free(mem); return best;
}
// Overlap probe: dst[i] = one FMA of src[i], plus k-1 further INDEPENDENT FMAs of the same loaded vector (each result consumed by an empty asm: no extra ALU op, no dependence chain, so the core time is k x the FMA throughput) over two arrays of `bytes` each; ns per vector. k = 0 is a pure copy (streaming cost at this working set); larger k moves the kernel from memory- to core-bound.
template <int K> double StreamFmaT(float* HWY_RESTRICT dst, const float* HWY_RESTRICT src, std::size_t nfloats, std::int64_t reps) {
    const hn::ScalableTag<float> d; const std::size_t L = hn::Lanes(d); const auto c = hn::Set(d, 1.00001f), a = hn::Set(d, 0.00001f); double best = 1e30;
    const auto a1 = hn::Set(d, 0.00002f), a2 = hn::Set(d, 0.00003f), a3 = hn::Set(d, 0.00004f), a4 = hn::Set(d, 0.00005f), a5 = hn::Set(d, 0.00006f), a6 = hn::Set(d, 0.00007f), a7 = hn::Set(d, 0.00008f);   // addends live in registers: no broadcast / constant load per FMA
    const auto m1 = hn::Set(d, 1.00002f), m2 = hn::Set(d, 1.00003f), m3 = hn::Set(d, 1.00004f), m4 = hn::Set(d, 1.00005f), m5 = hn::Set(d, 1.00006f), m6 = hn::Set(d, 1.00007f), m7 = hn::Set(d, 1.00008f);
    for (int trial = 0; trial < 3; ++trial) {
        const auto t0 = std::chrono::steady_clock::now();
        for (std::int64_t rep = 0; rep < reps; ++rep) for (std::size_t i = 0; i + L <= nfloats; i += L) {
            const auto v = hn::LoadU(d, src + i); auto r = v; if constexpr (K > 0) r = hn::MulAdd(v, c, a);
#pragma GCC unroll 64
            for (int k = 1; k < K; ++k) { const int j = k & 7, q = k >> 3; Consume(hn::MulAdd(v, q == 0 ? c : q == 1 ? m1 : q == 2 ? m2 : q == 3 ? m3 : q == 4 ? m4 : q == 5 ? m5 : q == 6 ? m6 : m7, j == 0 ? a : j == 1 ? a1 : j == 2 ? a2 : j == 3 ? a3 : j == 4 ? a4 : j == 5 ? a5 : j == 6 ? a6 : a7)); }   // 64 distinct (multiplier, addend) pairs: no two FMAs can be merged
            hn::StoreU(r, d, dst + i); }
        const auto t1 = std::chrono::steady_clock::now(); hwy::PreventElision(dst[0]);
        best = std::min(best, std::chrono::duration<double, std::nano>(t1 - t0).count() / (static_cast<double>(reps) * static_cast<double>(nfloats / L)));
    }
    return best;
}
double StreamFma(int k, std::size_t bytes) {
    const hn::ScalableTag<float> d; const std::size_t L = hn::Lanes(d); const std::size_t nf = std::max<std::size_t>(bytes / sizeof(float) / L * L, 8 * L);
    void* mem = nullptr; if (posix_memalign(&mem, std::size_t(2) << 20, 2 * nf * sizeof(float) + (std::size_t(2) << 20)) != 0) return 0.0;
#ifdef MADV_HUGEPAGE
    madvise(mem, 2 * nf * sizeof(float), MADV_HUGEPAGE);
#endif
    float* src = static_cast<float*>(mem); float* dst = src + nf; for (std::size_t i = 0; i < nf; ++i) { src[i] = 0.5f + static_cast<float>(i & 3); dst[i] = 0.0f; }
    const std::int64_t reps = std::max<std::int64_t>(1, static_cast<std::int64_t>(128.0 * 1048576.0 / (2.0 * static_cast<double>(nf) * sizeof(float))));
    double r = 0.0;
    switch (k) { case 0: r = StreamFmaT<0>(dst, src, nf, reps); break; case 1: r = StreamFmaT<1>(dst, src, nf, reps); break; case 2: r = StreamFmaT<2>(dst, src, nf, reps); break; case 4: r = StreamFmaT<4>(dst, src, nf, reps); break;
                 case 8: r = StreamFmaT<8>(dst, src, nf, reps); break; case 16: r = StreamFmaT<16>(dst, src, nf, reps); break; case 32: r = StreamFmaT<32>(dst, src, nf, reps); break; case 64: r = StreamFmaT<64>(dst, src, nf, reps); break; default: break; }
    std::free(mem); return r;
}
double OpNs(int which, std::int64_t iters) {
    const hn::ScalableTag<float> f; const hn::ScalableTag<double> g; using VF = hn::Vec<decltype(f)>; using VD = hn::Vec<decltype(g)>;
    const auto kf = hn::Set(f, 1.0000001f), cf = hn::Set(f, 0.25f); const auto kd = hn::Set(g, 1.0000001), cd = hn::Set(g, 0.25), half_d = hn::Set(g, 0.5); const auto half_f = hn::Set(f, 0.5f);
    switch (which) {
        case 0: return TimeVec<decltype(f), VF, 1>(f, 1.0, [&](VF x) { return hn::Add(x, cf); }, iters);                       // VAddLat
        case 1: return TimeVec<decltype(f), VF, 8>(f, 1.0, [&](VF x) { return hn::Add(x, cf); }, iters);                       // VAddTp
        case 2: return TimeVec<decltype(f), VF, 8>(f, 1.0, [&](VF x) { return hn::Mul(x, kf); }, iters);                       // VMulTp
        case 3: return TimeVec<decltype(f), VF, 1>(f, 1.0, [&](VF x) { return hn::MulAdd(x, half_f, cf); }, iters);            // VFmaLat
        case 4: return TimeVec<decltype(f), VF, 8>(f, 1.0, [&](VF x) { return hn::MulAdd(x, half_f, cf); }, iters);            // VFmaTp
        case 5: return TimeVec<decltype(f), VF, 1>(f, 1.0, [&](VF x) { return hn::Div(x, kf); }, iters);                       // VDivLat
        case 6: return TimeVec<decltype(f), VF, 8>(f, 1.0, [&](VF x) { return hn::Div(x, kf); }, iters);                       // VDivTp
        case 7: return TimeVec<decltype(f), VF, 8>(f, 2.0, [&](VF x) { return hn::Sqrt(x); }, iters);                          // VSqrtTp
        case 8: return TimeVec<decltype(g), VD, 8>(g, 1.0, [&](VD x) { return hn::MulAdd(x, half_d, cd); }, iters);            // VFma64Tp
        case 9: return TimeVec<decltype(g), VD, 8>(g, 1.0, [&](VD x) { return hn::Div(x, kd); }, iters);                       // VDiv64Tp
        case 10: return TimeScalar<float, 1>(1.0f, [](float x) { return x + 0.25f; }, iters);                                  // SAddLat
        case 11: return TimeScalar<float, 1>(1.0f, [](float x) { return x * 1.0000001f; }, iters);                             // SMulLat
        case 12: return TimeScalar<float, 1>(1.0f, [](float x) { return x / 1.0000001f; }, iters);                             // SDivLat
        case 13: return TimeScalar<double, 1>(1.0, [](double x) { return x / 1.0000001; }, iters);                             // SDiv64Lat
        case 14: return L1Mem(0, iters);                                                                                       // VLoadTp
        case 15: return L1Mem(1, iters);                                                                                       // VStoreTp
        case 16: return L1Mem(2, iters);                                                                                       // VGatherL1
        case 19: case 20: {          // 19: ReduceSum throughput (8 independent vector -> scalar reductions per iteration, each fed by its own vadd); 20: the same loop without the reductions (the vadd baseline, subtracted by the caller)
            auto v0 = hn::Set(f, 1.f), v1 = hn::Set(f, 2.f), v2 = hn::Set(f, 3.f), v3 = hn::Set(f, 4.f), v4 = hn::Set(f, 5.f), v5 = hn::Set(f, 6.f), v6 = hn::Set(f, 7.f), v7 = hn::Set(f, 8.f); float s0 = 0, s1 = 0, s2 = 0, s3 = 0, s4 = 0, s5 = 0, s6 = 0, s7 = 0;
            const auto t0 = std::chrono::steady_clock::now();
            for (std::int64_t i = 0; i < iters; ++i) {
                v0 = hn::Add(v0, cf); v1 = hn::Add(v1, cf); v2 = hn::Add(v2, cf); v3 = hn::Add(v3, cf); v4 = hn::Add(v4, cf); v5 = hn::Add(v5, cf); v6 = hn::Add(v6, cf); v7 = hn::Add(v7, cf);
                if (which == 19) { s0 += hn::ReduceSum(f, v0); s1 += hn::ReduceSum(f, v1); s2 += hn::ReduceSum(f, v2); s3 += hn::ReduceSum(f, v3); s4 += hn::ReduceSum(f, v4); s5 += hn::ReduceSum(f, v5); s6 += hn::ReduceSum(f, v6); s7 += hn::ReduceSum(f, v7); }
                else { Consume(v0); Consume(v1); Consume(v2); Consume(v3); Consume(v4); Consume(v5); Consume(v6); Consume(v7); } }
            const auto t1 = std::chrono::steady_clock::now(); hwy::PreventElision(s0 + s1 + s2 + s3 + s4 + s5 + s6 + s7 + hn::GetLane(v0 + v1 + v2 + v3 + v4 + v5 + v6 + v7));
            return std::chrono::duration<double, std::nano>(t1 - t0).count() / (8.0 * static_cast<double>(iters)); }
        case 21: {                   // ReduceSum latency: one dependent chain (the scalar result is broadcast back into the next vector)
            float s = 0.f; const auto t0 = std::chrono::steady_clock::now();
            for (std::int64_t i = 0; i < iters; ++i) s = hn::ReduceSum(f, hn::Add(hn::Set(f, s), cf));
            const auto t1 = std::chrono::steady_clock::now(); hwy::PreventElision(s); return std::chrono::duration<double, std::nano>(t1 - t0).count() / static_cast<double>(iters); }
        case 17: return RmwL1(false, iters);                                                                                   // VRmwAligned
        case 18: return RmwL1(true, iters);                                                                                    // VRmwUnaligned
        default: return 0.0;
    }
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
HWY_EXPORT(vgather_span_ns);
HWY_EXPORT(runwalk_ns);
HWY_EXPORT(cells_variant_ns);
HWY_EXPORT(TargetId);
HWY_EXPORT(LanesF32);
HWY_EXPORT(LanesF64);
HWY_EXPORT(OpNs);
HWY_EXPORT(StreamGBs);
HWY_EXPORT(ChunkGBs);
HWY_EXPORT(SpanGBs);
HWY_EXPORT(StreamFma);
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
double op_ns(int which, std::int64_t iters) { return HWY_DYNAMIC_DISPATCH(OpNs)(which, iters); }
double cells_variant_ns(int variant, std::size_t nnz, std::size_t n, std::size_t W) { return HWY_DYNAMIC_DISPATCH(cells_variant_ns)(variant, nnz, n, W); }
double runwalk_ns(int mode, std::size_t span_bytes, std::size_t run_bytes, std::size_t stride_bytes, int fma) { return HWY_DYNAMIC_DISPATCH(runwalk_ns)(mode, span_bytes, run_bytes, stride_bytes, fma); }
double vgather_span_ns(std::size_t span_bytes, std::size_t window_bytes, std::size_t steps) { return HWY_DYNAMIC_DISPATCH(vgather_span_ns)(span_bytes, window_bytes, steps); }
double span_gbs(std::size_t touched_bytes, std::size_t span_bytes, std::size_t run_bytes) { return HWY_DYNAMIC_DISPATCH(SpanGBs)(touched_bytes, span_bytes, run_bytes); }
double chunk_gbs(int mode, std::size_t span_bytes, std::size_t run_bytes) { return HWY_DYNAMIC_DISPATCH(ChunkGBs)(mode, span_bytes, run_bytes); }
double stream_gbs(int mode, std::size_t bytes) { return HWY_DYNAMIC_DISPATCH(StreamGBs)(mode, bytes); }
double stream_fma_ns(int k, std::size_t bytes) { return HWY_DYNAMIC_DISPATCH(StreamFma)(k, bytes); }

namespace {
struct EnvInit {  // LOGDS_SIMD caps the target before the first kernel call
    EnvInit() { if (const char* e = std::getenv("LOGDS_SIMD")) set_max_target(e); }
} env_init;
}  // namespace
}  // namespace logds::AGREE::csf::simd
#endif
