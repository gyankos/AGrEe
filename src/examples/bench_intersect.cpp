// bench_intersect.cpp - sorted-list intersection strategies (the inner step of the CSF join), compiled for the BASELINE ISA (no -march).
// Strategies: linear merge (two pointers; the FastUntimedAnd / TimedIntersection pattern of KnoBAB), branchless merge, galloping (exponential
// + binary search from the smaller list; what csf.cpp does today), SSE4.1 block merge (4x4 all-pairs compare), and bitmap AND (+ popcount walk).
// Output: CSV  strategy,|A|,|B|,universe,out,ns_total,ns_per_min.
#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>
#include <immintrin.h>

using u32 = std::uint32_t;
using Clock = std::chrono::steady_clock;

static size_t linear(const u32* a, size_t na, const u32* b, size_t nb, u32* o) {
    size_t i = 0, j = 0, k = 0;
    while (i < na && j < nb) {
        if (a[i] < b[j]) ++i;
        else if (a[i] > b[j]) ++j;
        else { o[k++] = a[i]; ++i; ++j; }
    }
    return k;
}
static size_t branchless(const u32* a, size_t na, const u32* b, size_t nb, u32* o) {
    size_t i = 0, j = 0, k = 0;
    while (i < na && j < nb) {
        const u32 x = a[i], y = b[j];
        o[k] = x;
        k += (x == y);
        i += (x <= y);
        j += (y <= x);
    }
    return k;
}
static size_t gallop_lb(const u32* b, size_t j, size_t nb, u32 v) {  // first index >= v in b[j..nb)
    size_t step = 1, lo = j, hi = j;
    while (hi < nb && b[hi] < v) { lo = hi + 1; hi += step; step <<= 1; }
    if (hi > nb) hi = nb;
    return std::lower_bound(b + lo, b + hi, v) - b;
}
static size_t galloping(const u32* a, size_t na, const u32* b, size_t nb, u32* o) {  // a = smaller
    size_t j = 0, k = 0;
    for (size_t i = 0; i < na && j < nb; ++i) {
        j = gallop_lb(b, j, nb, a[i]);
        if (j < nb && b[j] == a[i]) { o[k++] = a[i]; ++j; }
    }
    return k;
}
static size_t lowerbound_seek(const u32* a, size_t na, const u32* b, size_t nb, u32* o) {  // a = smaller; plain std::lower_bound per element (UntimedUntil1 style)
    size_t j = 0, k = 0;
    for (size_t i = 0; i < na && j < nb; ++i) {
        j = std::lower_bound(b + j, b + nb, a[i]) - b;
        if (j < nb && b[j] == a[i]) { o[k++] = a[i]; ++j; }
    }
    return k;
}
// offset jump (UntimedUntil2 style MoveForward): valid when b is a contiguous run b[j] = c + j; position = v - c, O(1) per element of a
static size_t offset_jump(const u32* a, size_t na, const u32* b, size_t nb, u32* o) {
    size_t k = 0;
    const u32 c = b[0];
    for (size_t i = 0; i < na; ++i) {
        const u32 v = a[i];
        o[k] = v;
        k += (v >= c) & (v - c < nb);
    }
    return k;
}
// SSE4.1: 4x4 block, rotate b through 4 positions comparing with a (Schlegel / Inoue style); emits matches in a-order via mask table-free loop.
__attribute__((target("sse4.1"))) static size_t simd_block(const u32* a, size_t na, const u32* b, size_t nb, u32* o) {
    size_t i = 0, j = 0, k = 0;
    while (i + 4 <= na && j + 4 <= nb) {
        const __m128i va = _mm_loadu_si128((const __m128i*)(a + i));
        const __m128i vb = _mm_loadu_si128((const __m128i*)(b + j));
        __m128i m = _mm_cmpeq_epi32(va, vb);
        m = _mm_or_si128(m, _mm_cmpeq_epi32(va, _mm_shuffle_epi32(vb, 0x39)));
        m = _mm_or_si128(m, _mm_cmpeq_epi32(va, _mm_shuffle_epi32(vb, 0x4E)));
        m = _mm_or_si128(m, _mm_cmpeq_epi32(va, _mm_shuffle_epi32(vb, 0x93)));
        int mask = _mm_movemask_ps(_mm_castsi128_ps(m));
        while (mask) { int t = __builtin_ctz(mask); o[k++] = a[i + t]; mask &= mask - 1; }
        const u32 amax = a[i + 3], bmax = b[j + 3];
        i += (amax <= bmax) * 4;
        j += (bmax <= amax) * 4;
    }
    return k + linear(a + i, na - i, b + j, nb - j, o + k);
}
// bitmap AND over a universe: words precomputed per list (the hybrid layout of EmptyHeaded); timing = AND + walk
static size_t bitmap_and(const std::uint64_t* A, const std::uint64_t* B, size_t words, u32* o) {
    size_t k = 0;
    for (size_t w = 0; w < words; ++w) {
        std::uint64_t x = A[w] & B[w];
        while (x) { o[k++] = static_cast<u32>(w * 64 + __builtin_ctzll(x)); x &= x - 1; }
    }
    return k;
}

static std::vector<u32> sample(std::mt19937_64& g, u32 universe, size_t n) {
    std::vector<u32> v;
    v.reserve(n);
    std::uniform_int_distribution<u32> d(0, universe - 1);
    while (v.size() < n) { v.push_back(d(g)); if (v.size() >= n) { std::sort(v.begin(), v.end()); v.erase(std::unique(v.begin(), v.end()), v.end()); } }
    return v;
}

template <class F> static double timeit(F f, size_t& out) {
    double best = 1e30;
    for (int rep = 0; rep < 7; ++rep) {
        const auto t0 = Clock::now();
        int reps = 0;
        do { out = f(); ++reps; } while (std::chrono::duration<double>(Clock::now() - t0).count() < 0.01);
        best = std::min(best, std::chrono::duration<double, std::nano>(Clock::now() - t0).count() / reps);
    }
    return best;
}

int main() {
    std::mt19937_64 g(7);
    std::printf("strategy,na,nb,universe,out,ns_total,ns_per_small\n");
    {   // banded: b = contiguous run (a full fibre), a = sparse sample; offset jump is exact here
        const u32 U2 = 1u << 20;
        for (size_t na : {16ul, 256ul, 4096ul})
            for (size_t nb : {4096ul, 65536ul, 262144ul}) {
                auto a = sample(g, U2, na);
                std::vector<u32> b(nb);
                const u32 c = 1000;
                for (size_t i = 0; i < nb; ++i) b[i] = c + static_cast<u32>(i);
                std::vector<u32> o(a.size() + 8);
                size_t out;
                struct S2 { const char* n; size_t (*f)(const u32*, size_t, const u32*, size_t, u32*); } T[] = {
                    {"band_linear", linear}, {"band_galloping", galloping}, {"band_lower_bound", lowerbound_seek}, {"band_offset", offset_jump}};
                for (auto& s2 : T) {
                    double ns = timeit([&] { return s2.f(a.data(), a.size(), b.data(), b.size(), o.data()); }, out);
                    std::printf("%s,%zu,%zu,%u,%zu,%.0f,%.2f\n", s2.n, a.size(), b.size(), U2, out, ns, ns / a.size());
                }
            }
    }
    const u32 U = 1u << 20;
    for (size_t na : {16ul, 256ul, 4096ul, 65536ul})
        for (double ratio : {1.0, 4.0, 32.0, 512.0}) {
            const size_t nb = static_cast<size_t>(na * ratio);
            if (nb > U / 2 || nb < na) continue;
            auto a = sample(g, U, na);
            auto b = sample(g, U, nb);
            std::vector<u32> o(std::max(a.size(), b.size()) + 8);
            const size_t words = U / 64;
            std::vector<std::uint64_t> A(words, 0), B(words, 0);
            for (u32 x : a) A[x >> 6] |= 1ull << (x & 63);
            for (u32 x : b) B[x >> 6] |= 1ull << (x & 63);
            struct S { const char* n; size_t (*f)(const u32*, size_t, const u32*, size_t, u32*); } S[] = {
                {"linear", linear}, {"branchless", branchless}, {"galloping", galloping}, {"lower_bound", lowerbound_seek}, {"simd_sse41", simd_block}};
            auto emit = [&](const char* n, double ns, size_t out) {
                std::printf("%s,%zu,%zu,%u,%zu,%.0f,%.2f\n", n, a.size(), b.size(), U, out, ns, ns / a.size());
            };
            size_t out;
            for (auto& s : S) { double ns = timeit([&] { return s.f(a.data(), a.size(), b.data(), b.size(), o.data()); }, out); emit(s.n, ns, out); }
            double ns = timeit([&] { return bitmap_and(A.data(), B.data(), words, o.data()); }, out);
            emit("bitmap", ns, out);
        }
}
