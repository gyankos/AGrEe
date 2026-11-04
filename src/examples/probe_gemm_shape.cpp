// probe_gemm_shape.cpp - batched small-N GEMM: how should Bt blocks of C[M,N] = A[M,K] B[K,N] be issued?  per-block row-major sgemm (what the dispatcher does),
// the transposed orientation C^T = B^T A^T, cblas_sgemm_batch, and (for reference) the flop rate.   usage: probe_gemm_shape [Bt M K N]
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <vector>
#include <mkl.h>
using clk = std::chrono::steady_clock;
static double ms(clk::time_point a) { return std::chrono::duration<double, std::milli>(clk::now() - a).count(); }
template <class F> static double best(F&& f) { double b = 1e30; for (int r = 0; r < 7; ++r) { const auto t0 = clk::now(); f(); b = std::min(b, ms(t0)); } return b; }
int main(int argc, char** argv) {
    const MKL_INT Bt = argc > 1 ? atoi(argv[1]) : 215, M = argc > 2 ? atoi(argv[2]) : 215, K = argc > 3 ? atoi(argv[3]) : 215, N = argc > 4 ? atoi(argv[4]) : 16;
    std::vector<float> A((size_t)Bt * M * K, .5f), B((size_t)Bt * K * N, .25f), C((size_t)Bt * M * N, 0.f);
    const double fl = 2.0 * Bt * M * K * N;
    auto rate = [&](double t) { return fl / (t * 1e-3) / 1e9; };
    double t1 = best([&] { for (MKL_INT q = 0; q < Bt; ++q) cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, M, N, K, 1.f, &A[(size_t)q * M * K], K, &B[(size_t)q * K * N], N, 0.f, &C[(size_t)q * M * N], N); });
    // transposed orientation: C^T[N,M] = B^T[N,K] A^T[K,M]; in row-major terms this is a column-major call of the original -> swap operands
    double t2 = best([&] { for (MKL_INT q = 0; q < Bt; ++q) cblas_sgemm(CblasColMajor, CblasNoTrans, CblasNoTrans, N, M, K, 1.f, &B[(size_t)q * K * N], N, &A[(size_t)q * M * K], K, 0.f, &C[(size_t)q * M * N], N); });
    std::vector<const float*> pa(Bt), pb(Bt); std::vector<float*> pc(Bt);
    for (MKL_INT q = 0; q < Bt; ++q) { pa[q] = &A[(size_t)q * M * K]; pb[q] = &B[(size_t)q * K * N]; pc[q] = &C[(size_t)q * M * N]; }
    CBLAS_TRANSPOSE ta = CblasNoTrans, tb = CblasNoTrans; MKL_INT g = Bt; const float al = 1.f, be = 0.f;
    double t3 = best([&] { cblas_sgemm_batch(CblasRowMajor, &ta, &tb, &M, &N, &K, &al, pa.data(), &K, pb.data(), &N, &be, pc.data(), &N, 1, &g); });
    std::printf("Bt=%d M=%d K=%d N=%d  (%.1f MFLOP)\n", (int)Bt, (int)M, (int)K, (int)N, fl * 1e-6);
    std::printf("  per-block RowMajor sgemm      : %8.3f ms  %6.1f GFLOP/s\n", t1, rate(t1));
    std::printf("  per-block ColMajor (swapped)  : %8.3f ms  %6.1f GFLOP/s\n", t2, rate(t2));
    std::printf("  cblas_sgemm_batch (RowMajor)  : %8.3f ms  %6.1f GFLOP/s\n", t3, rate(t3));
    std::printf("  mkl threads %d\n", mkl_get_max_threads());
}
