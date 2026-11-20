// Opaque-library probe: times exactly the MKL calls the library makes (single thread), each piece separately.
//   gemm  M N K          : cblas_sgemm RowMajor NoTrans/NoTrans, C = A*B (beta 0), warm operands -> "gemm M N K | ns"
//   spmm  R K N p skew   : CSR A[R,K] with p nonzeros per row (skew 0: uniform; 1: Zipf-like row lengths, same mean), B[K,N], C[R,N]; the code's sequence create_csr / sparse_s_mm / destroy (mkl_route.cpp, batched.cpp)
//                          -> "spmm R K N p skew nnz | create_ns mm_ns destroy_ns optimize_ns mm_after_optimize_ns"   (optimize+mm is NOT what the library does; it is reported to size the inspector)
// median of 7 in one process; the driver runs 3 processes per grid point.
#include <mkl.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>
using clk = std::chrono::steady_clock;
static double ns(clk::time_point a, clk::time_point b) { return std::chrono::duration<double, std::nano>(b - a).count(); }
static double med(std::vector<double> v) { std::sort(v.begin(), v.end()); return v[v.size() / 2]; }
int main(int, char** a) {
    mkl_set_num_threads(1); std::mt19937_64 g(7);
    if (!std::strcmp(a[1], "gemm")) {
        const long M = atol(a[2]), N = atol(a[3]), K = atol(a[4]); std::vector<float> A(M * K), B(K * N), C(M * N); for (auto& x : A) x = float(g() % 7) * .1f; for (auto& x : B) x = float(g() % 5) * .1f;
        std::vector<double> t; for (int r = 0; r < 9; ++r) { auto t0 = clk::now(); cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, M, N, K, 1.f, A.data(), K, B.data(), N, 0.f, C.data(), N); t.push_back(ns(t0, clk::now())); }
        t.erase(t.begin()); std::printf("gemm %ld %ld %ld | %.0f\n", M, N, K, med(t)); return 0;
    }
    const long R = atol(a[2]), K = atol(a[3]), N = atol(a[4]), p = atol(a[5]); const int skew = atoi(a[6]);
    std::vector<MKL_INT> rp(R + 1), ci; std::vector<float> va; std::vector<long> len(R, p);
    if (skew) { double s = 0; std::vector<double> w(R); for (long i = 0; i < R; ++i) { w[i] = 1.0 / std::pow(1.0 + (g() % R), 0.9); s += w[i]; } for (long i = 0; i < R; ++i) len[i] = std::min<long>(K, std::lround(w[i] / s * double(R) * double(p))); }
    for (long i = 0; i < R; ++i) { std::vector<MKL_INT> row(len[i]); for (auto& c : row) c = g() % K; std::sort(row.begin(), row.end()); row.erase(std::unique(row.begin(), row.end()), row.end()); for (auto c : row) { ci.push_back(c); va.push_back(1.f); } rp[i + 1] = ci.size(); }
    const long nnz = ci.size(); std::vector<float> B(K * N, 1.f), C(R * N, 0.f); matrix_descr d{SPARSE_MATRIX_TYPE_GENERAL, SPARSE_FILL_MODE_LOWER, SPARSE_DIAG_NON_UNIT};
    std::vector<double> tc, tm, td, to, tm2;
    for (int r = 0; r < 7; ++r) {
        sparse_matrix_t m; auto t0 = clk::now(); mkl_sparse_s_create_csr(&m, SPARSE_INDEX_BASE_ZERO, R, K, rp.data(), rp.data() + 1, ci.data(), va.data()); auto t1 = clk::now();
        mkl_sparse_s_mm(SPARSE_OPERATION_NON_TRANSPOSE, 1.f, m, d, SPARSE_LAYOUT_ROW_MAJOR, B.data(), N, N, 0.f, C.data(), N); auto t2 = clk::now(); mkl_sparse_destroy(m); auto t3 = clk::now();
        tc.push_back(ns(t0, t1)); tm.push_back(ns(t1, t2)); td.push_back(ns(t2, t3));
        mkl_sparse_s_create_csr(&m, SPARSE_INDEX_BASE_ZERO, R, K, rp.data(), rp.data() + 1, ci.data(), va.data()); auto u0 = clk::now(); mkl_sparse_set_mm_hint(m, SPARSE_OPERATION_NON_TRANSPOSE, d, SPARSE_LAYOUT_ROW_MAJOR, N, 1); mkl_sparse_optimize(m); auto u1 = clk::now();
        mkl_sparse_s_mm(SPARSE_OPERATION_NON_TRANSPOSE, 1.f, m, d, SPARSE_LAYOUT_ROW_MAJOR, B.data(), N, N, 0.f, C.data(), N); auto u2 = clk::now(); mkl_sparse_destroy(m); to.push_back(ns(u0, u1)); tm2.push_back(ns(u1, u2));
    }
    std::printf("spmm %ld %ld %ld %ld %d %ld | %.0f %.0f %.0f %.0f %.0f\n", R, K, N, p, skew, nnz, med(tc), med(tm), med(td), med(to), med(tm2));
}
