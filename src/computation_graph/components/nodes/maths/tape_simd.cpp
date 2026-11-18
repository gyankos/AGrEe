// tape_simd.cpp - Highway kernels of tape.hpp, compiled once per SIMD target and dispatched at run time.
#include "logds/AGREE/computation_graph/components/nodes/maths/tape_simd.hpp"

#include <algorithm>

#undef HWY_TARGET_INCLUDE
#define HWY_TARGET_INCLUDE "computation_graph/components/nodes/maths/tape_simd.cpp"
#include "hwy/foreach_target.h"  // must precede highway.h
#include "hwy/highway.h"

HWY_BEFORE_NAMESPACE();
namespace logds::AGREE::tape::simd {
namespace HWY_NAMESPACE {
namespace hn = hwy::HWY_NAMESPACE;

void ReduceRows(const float* in, std::size_t outer, std::size_t inner, float* out) {
    const hn::ScalableTag<float> d; const std::size_t L = hn::Lanes(d);
    for (std::size_t r = 0; r < outer; ++r) {
        const float* v = in + r * inner; std::size_t i = 0;
        auto a0 = hn::Zero(d), a1 = hn::Zero(d), a2 = hn::Zero(d), a3 = hn::Zero(d);   // independent chains hide the add latency
        for (; i + 4 * L <= inner; i += 4 * L) { a0 = hn::Add(a0, hn::LoadU(d, v + i)); a1 = hn::Add(a1, hn::LoadU(d, v + i + L)); a2 = hn::Add(a2, hn::LoadU(d, v + i + 2 * L)); a3 = hn::Add(a3, hn::LoadU(d, v + i + 3 * L)); }
        for (; i + L <= inner; i += L) a0 = hn::Add(a0, hn::LoadU(d, v + i));
        if (i < inner) a0 = hn::Add(a0, hn::LoadN(d, v + i, inner - i));
        out[r] = hn::ReduceSum(d, hn::Add(hn::Add(a0, a1), hn::Add(a2, a3)));
    }
}

void HadamardReduce(int nops, const float* const* op, std::size_t S, std::size_t N, float* out) {
    const hn::ScalableTag<float> d; const std::size_t L = hn::Lanes(d); constexpr std::size_t kChunk = 65536;
    for (std::size_t s = 0; s < S; ++s) {
        const float* x = op[0] + s * N; const float* y = op[1] + s * N; const float* z = nops > 2 ? op[2] + s * N : nullptr; const float* w = nops > 3 ? op[3] + s * N : nullptr;
        double total = 0;
        for (std::size_t c0 = 0; c0 < N; c0 += kChunk) {
            const std::size_t c1 = std::min(N, c0 + kChunk); std::size_t k = c0;
            auto a0 = hn::Zero(d), a1 = hn::Zero(d);
            auto term = [&](std::size_t at, bool tail, std::size_t rem) {
                auto ld = [&](const float* p) { return tail ? hn::LoadN(d, p + at, rem) : hn::LoadU(d, p + at); };
                auto p = hn::Mul(ld(x), ld(y));
                if (nops == 2) return p;
                if (nops == 3) return hn::Mul(p, ld(z));
                return hn::Mul(hn::Mul(p, ld(z)), ld(w));
            };
            for (; k + 2 * L <= c1; k += 2 * L) { a0 = hn::Add(a0, term(k, false, 0)); a1 = hn::Add(a1, term(k + L, false, 0)); }
            for (; k + L <= c1; k += L) a0 = hn::Add(a0, term(k, false, 0));
            if (k < c1) a0 = hn::Add(a0, term(k, true, c1 - k));
            total += static_cast<double>(hn::ReduceSum(d, hn::Add(a0, a1)));
        }
        out[s] = static_cast<float>(total);
    }
}

void StridedInner(const float* a, std::int64_t sa, const float* b, std::int64_t sb, float* c, std::int64_t sc, std::int64_t n) {
    const hn::ScalableTag<float> d; const std::int64_t L = static_cast<std::int64_t>(hn::Lanes(d));
    const bool a_ok = sa == 0 || sa == 1, b_ok = !b || sb == 0 || sb == 1;
    if (sc == 0) {   // reduction into one cell
        if (a_ok && b_ok && sa == 1 && (!b || sb == 1)) {
            auto acc = hn::Zero(d); std::int64_t i = 0;
            for (; i + L <= n; i += L) { auto va = hn::LoadU(d, a + i); acc = b ? hn::MulAdd(va, hn::LoadU(d, b + i), acc) : hn::Add(acc, va); }
            if (i < n) { auto va = hn::LoadN(d, a + i, static_cast<std::size_t>(n - i)); acc = b ? hn::MulAdd(va, hn::LoadN(d, b + i, static_cast<std::size_t>(n - i)), acc) : hn::Add(acc, va); }
            c[0] += hn::ReduceSum(d, acc); return;
        }
        double t = 0; for (std::int64_t i = 0; i < n; ++i) t += static_cast<double>(a[i * sa]) * (b ? static_cast<double>(b[i * sb]) : 1.0);
        c[0] += static_cast<float>(t); return;
    }
    if (sc == 1 && a_ok && b_ok) {   // c[i] += a * b with a, b vectors or broadcast scalars
        std::int64_t i = 0;
        const auto sa0 = hn::Set(d, a[0]); const auto sb0 = hn::Set(d, b ? b[0] : 1.f);
        for (; i + L <= n; i += L) {
            auto va = sa ? hn::LoadU(d, a + i) : sa0; auto vb = b ? (sb ? hn::LoadU(d, b + i) : sb0) : sb0;
            hn::StoreU(hn::MulAdd(va, vb, hn::LoadU(d, c + i)), d, c + i);
        }
        if (i < n) {
            const std::size_t rem = static_cast<std::size_t>(n - i);
            auto va = sa ? hn::LoadN(d, a + i, rem) : sa0; auto vb = b ? (sb ? hn::LoadN(d, b + i, rem) : sb0) : sb0;
            hn::StoreN(hn::MulAdd(va, vb, hn::LoadN(d, c + i, rem)), d, c + i, rem);
        }
        return;
    }
    for (std::int64_t i = 0; i < n; ++i) c[i * sc] += a[i * sa] * (b ? b[i * sb] : 1.f);
}

void GemmTile(const float* Ap, const float* Bp, float* C, std::size_t mc, std::size_t nc, std::size_t kc) {
    const hn::ScalableTag<float> d; const std::size_t L = hn::Lanes(d);
    for (std::size_t m = 0; m < mc; ++m) {
        const float* ar = Ap + m * kc; float* cr = C + m * nc;
        std::size_t n = 0;
        for (; n + L <= nc; n += L) {
            auto acc = hn::LoadU(d, cr + n);
            for (std::size_t k = 0; k < kc; ++k) acc = hn::MulAdd(hn::Set(d, ar[k]), hn::LoadU(d, Bp + k * nc + n), acc);
            hn::StoreU(acc, d, cr + n);
        }
        if (n < nc) {
            const std::size_t rem = nc - n; auto acc = hn::LoadN(d, cr + n, rem);
            for (std::size_t k = 0; k < kc; ++k) acc = hn::MulAdd(hn::Set(d, ar[k]), hn::LoadN(d, Bp + k * nc + n, rem), acc);
            hn::StoreN(acc, d, cr + n, rem);
        }
    }
}

}  // namespace HWY_NAMESPACE
}  // namespace logds::AGREE::tape::simd
HWY_AFTER_NAMESPACE();

#if HWY_ONCE
namespace logds::AGREE::tape::simd {
HWY_EXPORT(ReduceRows);
HWY_EXPORT(HadamardReduce);
HWY_EXPORT(StridedInner);
HWY_EXPORT(GemmTile);
void reduce_rows(const float* in, std::size_t outer, std::size_t inner, float* out) { HWY_DYNAMIC_DISPATCH(ReduceRows)(in, outer, inner, out); }
void hadamard_reduce(int nops, const float* const* op, std::size_t S, std::size_t N, float* out) { HWY_DYNAMIC_DISPATCH(HadamardReduce)(nops, op, S, N, out); }
void strided_inner(const float* a, std::int64_t sa, const float* b, std::int64_t sb, float* c, std::int64_t sc, std::int64_t n) { HWY_DYNAMIC_DISPATCH(StridedInner)(a, sa, b, sb, c, sc, n); }
void gemm_tile(const float* Ap, const float* Bp, float* C, std::size_t mc, std::size_t nc, std::size_t kc) { HWY_DYNAMIC_DISPATCH(GemmTile)(Ap, Bp, C, mc, nc, kc); }
}  // namespace logds::AGREE::tape::simd
#endif
