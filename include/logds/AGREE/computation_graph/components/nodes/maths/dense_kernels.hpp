// kernels.hpp - dense float kernels shared by the std and NumCpp backends: GEMM (OpenBLAS / MKL / blocked fallback),
// OpenMP-parallel element-wise loops, and in-place broadcast helpers.
//
// Build switches (CMake options LOGDS_BLAS and LOGDS_OPENMP):
//   LOGDS_HAVE_CBLAS          a CBLAS provider is linked (OpenBLAS or MKL); LOGDS_CBLAS_HEADER is its header,
//                             LOGDS_CBLAS_SGEMM / LOGDS_CBLAS_SET_THREADS the (possibly prefixed) symbol names
//   _OPENMP                   the compiler runs with -fopenmp: loops above kParallelMin elements are split among threads
// Everything is header-only inline; with neither switch the code is plain portable C++ (the GEMM then uses a cache-blocked
// i-k-j kernel, which is still ~10x faster than the textbook triple loop).
#pragma once
#include "logds/AGREE/sync.hpp"
#include "logds/AGREE/utilities/simd_pragma.hpp"
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <vector>

#include "logds/AGREE/computation_graph/operands/structures/shape.hpp"

#ifdef LOGDS_HAVE_CBLAS
#include LOGDS_CBLAS_HEADER
#ifdef LOGDS_BLAS_MKL
#include <mkl_service.h>
#endif
#endif
#if defined(_OPENMP) && LOGDS_CONCURRENCY
#include <omp.h>
#endif

namespace logds::AGREE::kernels {

inline constexpr std::size_t kParallelMin = 1u << 15;  // below this many elements a parallel region costs more than it saves
inline constexpr std::size_t kParallelMinTranscendental = 1u << 11;

// ---- threads -----------------------------------------------------------------------------------------------------------
inline void set_threads(int n) {
#if defined(_OPENMP) && LOGDS_CONCURRENCY
    omp_set_num_threads(n);
#endif
#if defined(LOGDS_HAVE_CBLAS) && defined(LOGDS_CBLAS_SET_THREADS)
    LOGDS_CBLAS_SET_THREADS(n);
#endif
    (void)n;
}
// While several graph nodes run concurrently (layer-parallel schedule) every GEMM must be single-threaded: a threaded BLAS called from
// inside an OpenMP region oversubscribes the cores (and pthread OpenBLAS warns it may hang). Set/restored OUTSIDE the parallel region.
struct BlasSerialGuard {
    int saved;
    BlasSerialGuard() : saved(0) {
#if defined(_OPENMP) && LOGDS_CONCURRENCY
        saved = omp_get_max_threads();
#endif
#if defined(LOGDS_HAVE_CBLAS) && defined(LOGDS_CBLAS_SET_THREADS)
        LOGDS_CBLAS_SET_THREADS(1);
#endif
    }
    ~BlasSerialGuard() {
#if defined(LOGDS_HAVE_CBLAS) && defined(LOGDS_CBLAS_SET_THREADS)
        LOGDS_CBLAS_SET_THREADS(saved > 0 ? saved : 1);
#endif
    }
};
inline int max_threads() {
#if defined(_OPENMP) && LOGDS_CONCURRENCY
    return omp_get_max_threads();
#else
    return 1;
#endif
}
inline const char* gemm_provider() {
#ifdef LOGDS_HAVE_CBLAS
#ifdef LOGDS_BLAS_NAME
    return LOGDS_BLAS_NAME;
#else
    return "cblas";
#endif
#else
    return "builtin-blocked";
#endif
}

// ---- GEMM: C(MxN) = op(A)(MxK) * op(B)(KxN) + beta * C, all row-major contiguous ---------------------------------------------
inline void sgemm(bool ta, bool tb, std::size_t M, std::size_t N, std::size_t K, const float* A, const float* B, float* C, float beta) {
    if (M == 0 || N == 0) return;
#ifdef LOGDS_HAVE_CBLAS
    if (K == 0) {  // BLAS would still read A/B pointers; the product is the empty sum
        if (beta == 0.f) std::fill(C, C + M * N, 0.f);
        else if (beta != 1.f) for (std::size_t i = 0; i < M * N; ++i) C[i] *= beta;
        return;
    }
    LOGDS_CBLAS_SGEMM(CblasRowMajor, ta ? CblasTrans : CblasNoTrans, tb ? CblasTrans : CblasNoTrans, static_cast<int>(M), static_cast<int>(N),
                      static_cast<int>(K), 1.f, A, static_cast<int>(ta ? M : K), B, static_cast<int>(tb ? K : N), beta, C, static_cast<int>(N));
#else
    std::vector<float> at, bt;  // pack the transposed operands once so that the hot loop is always the contiguous NN case
    if (ta) {
        at.resize(M * K);
        for (std::size_t k = 0; k < K; ++k)
            for (std::size_t i = 0; i < M; ++i) at[i * K + k] = A[k * M + i];
        A = at.data();
    }
    if (tb) {
        bt.resize(K * N);
        for (std::size_t j = 0; j < N; ++j)
            for (std::size_t k = 0; k < K; ++k) bt[k * N + j] = B[j * K + k];
        B = bt.data();
    }
    constexpr std::size_t KB = 256;
#if defined(_OPENMP) && LOGDS_CONCURRENCY
#pragma omp parallel for schedule(static) if (M * N * K > (1u << 18))
#endif
    for (std::int64_t ii = 0; ii < static_cast<std::int64_t>(M); ++ii) {
        const std::size_t i = static_cast<std::size_t>(ii);
        float* c = C + i * N;
        if (beta == 0.f) std::fill(c, c + N, 0.f);
        else if (beta != 1.f) for (std::size_t j = 0; j < N; ++j) c[j] *= beta;
        for (std::size_t k0 = 0; k0 < K; k0 += KB) {
            const std::size_t k1 = std::min(K, k0 + KB);
            for (std::size_t k = k0; k < k1; ++k) {
                const float a = A[i * K + k];
                const float* b = B + k * N;
LOGDS_OMP_SIMD()
                for (std::size_t j = 0; j < N; ++j) c[j] += a * b[j];
            }
        }
    }
#endif
}

// ---- element-wise loops --------------------------------------------------------------------------------------------------
// f(i) for i in [0, n). Measured: a parallel region costs ~0.3 ms even with ONE thread and blocks the vectoriser of the loop body, so the
// parallel path is taken only when more than one thread exists and n is large; every other case is a plain `omp simd` loop.
// Parallel chunks run the same simd loop inside (bodies must be independent per index).
template <class F>
inline void for_each_index(std::size_t n, F&& f, std::size_t threshold = kParallelMin) {
#if defined(_OPENMP) && LOGDS_CONCURRENCY
    if (n > threshold && omp_get_max_threads() > 1 && !omp_in_parallel()) {
        constexpr std::int64_t K = 8192;
        const std::int64_t chunks = (static_cast<std::int64_t>(n) + K - 1) / K;
#pragma omp parallel for schedule(static)
        for (std::int64_t c = 0; c < chunks; ++c) {
            const std::size_t lo = static_cast<std::size_t>(c * K), hi = std::min(n, lo + static_cast<std::size_t>(K));
LOGDS_OMP_SIMD()
            for (std::size_t i = lo; i < hi; ++i) f(i);
        }
        return;
    }
#endif
    (void)threshold;
LOGDS_OMP_SIMD()
    for (std::size_t i = 0; i < n; ++i) f(i);
}
// f(r) for r in [0, rows) where each call does its own inner loop (row / column broadcast): parallel across rows, no simd on the outer loop
template <class F>
inline void for_each_row(std::size_t rows, std::size_t row_len, F&& f) {
#if defined(_OPENMP) && LOGDS_CONCURRENCY
    if (rows * row_len > kParallelMin && omp_get_max_threads() > 1 && !omp_in_parallel()) {
#pragma omp parallel for schedule(static)
        for (std::int64_t r = 0; r < static_cast<std::int64_t>(rows); ++r) f(static_cast<std::size_t>(r));
        return;
    }
#endif
    for (std::size_t r = 0; r < rows; ++r) f(r);
}

// y = f(x) over a contiguous buffer (x and y may be the same pointer)
template <class F>
inline void unary(const float* x, float* y, std::size_t n, F&& f, bool transcendental = false) {
    for_each_index(n, [&](std::size_t i) { y[i] = f(x[i]); }, transcendental ? kParallelMinTranscendental : kParallelMin);
}

// How the right operand lines up with the left one, both seen as (R x C) matrices: the 4 patterns that cover almost every use.
enum class Pattern { Full, Scalar, Row, Col, Generic };
struct Layout {
    Pattern pattern = Pattern::Generic;
    std::size_t R = 0, C = 0;  // x seen as R x C
};
// Classifies y against x (y must broadcast into x, see broadcasts_into).
inline Layout classify(const IntShape& xs, const IntShape& ys) {
    Layout l;
    const std::size_t n = element_count(xs);
    const std::size_t m = element_count(ys);
    const std::size_t C = xs.empty() ? 1 : static_cast<std::size_t>(xs.back());
    l.C = C ? C : 1;
    l.R = n / l.C;
    if (m == n && ys.size() <= xs.size()) {
        l.pattern = Pattern::Full;
        return l;
    }
    if (m == 1) {
        l.pattern = Pattern::Scalar;
        return l;
    }
    // y = (1,..,1,C) -> Row ; y = (..same leading dims.., 1) -> Col
    const std::size_t off = xs.size() - ys.size();
    bool all_one_but_last = true, same_but_last = true;
    for (std::size_t k = 0; k < ys.size(); ++k) {
        const bool last = k + 1 == ys.size();
        if (!last && ys[k] != 1) all_one_but_last = false;
        if (!last && ys[k] != xs[off + k]) same_but_last = false;
    }
    if (all_one_but_last && static_cast<std::size_t>(ys.back()) == C) l.pattern = Pattern::Row;
    else if (same_but_last && ys.back() == 1 && off == 0) l.pattern = Pattern::Col;
    else if (same_but_last && ys.back() == 1) l.pattern = Pattern::Generic;
    return l;
}

// x[i] = swap ? f(y_b, x[i]) : f(x[i], y_b), y broadcast onto x. Returns false (nothing done) for the Generic pattern.
template <class F>
inline bool binary_inplace(float* x, const IntShape& xs, const float* y, const IntShape& ys, F&& f, bool swap = false) {
    const Layout l = classify(xs, ys);
    const std::size_t n = l.R * l.C;
    auto apply = [&](float a, float b) { return swap ? f(b, a) : f(a, b); };
    switch (l.pattern) {
        case Pattern::Full: for_each_index(n, [&](std::size_t i) { x[i] = apply(x[i], y[i]); }); return true;
        case Pattern::Scalar: { const float b = y[0]; for_each_index(n, [&](std::size_t i) { x[i] = apply(x[i], b); }); return true; }
        case Pattern::Row: {
            const std::size_t C = l.C;
            for_each_row(l.R, C, [&](std::size_t r) { float* xr = x + r * C;
LOGDS_OMP_SIMD()
                for (std::size_t j = 0; j < C; ++j) xr[j] = apply(xr[j], y[j]); });
            return true;
        }
        case Pattern::Col: {
            const std::size_t C = l.C;
            for_each_row(l.R, C, [&](std::size_t r) { float* xr = x + r * C; const float b = y[r];
LOGDS_OMP_SIMD()
                for (std::size_t j = 0; j < C; ++j) xr[j] = apply(xr[j], b); });
            return true;
        }
        case Pattern::Generic: return false;
    }
    return false;
}

}  // namespace logds::AGREE::kernels
