// probe_mkl_batched.cpp - the r6_n22 geometry (block-diagonal, Bt blocks of MxK, dense width N) with C fresh / pre-touched / reused, timing mkl::spmm alone.
//   usage: probe_mkl_batched [n=22] [rank=6] [N=16] [nnz=11338]
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>
#include "logds/AGREE/computation_graph/operands/intermediate/sparse_coo.hpp"
#include "logds/AGREE/computation_graph/components/nodes/ForeSum/kernels/sparse_coo_kernels.hpp"
#include "logds/AGREE/computation_graph/components/nodes/ForeSum/kernels/mkl/mkl_route.hpp"
#include "logds/AGREE/computation_graph/components/nodes/ForeSum/sparse_dispatch.hpp"
#include "logds/AGREE/hw/scratch.hpp"
using namespace logds::AGREE::coo;
using logds::AGREE::NdVec;
using clk = std::chrono::steady_clock;
static double ms(clk::time_point a) { return std::chrono::duration<double, std::milli>(clk::now() - a).count(); }
int main(int argc, char** argv) {
    const std::int64_t n = argc > 1 ? std::atoll(argv[1]) : 22, rk = argc > 2 ? std::atoll(argv[2]) : 6, N = argc > 3 ? std::atoll(argv[3]) : 16;
    const std::size_t nnz = argc > 4 ? std::strtoull(argv[4], nullptr, 10) : 11338;
    std::int64_t Bt = 1; for (int i = 0; i < rk - 2; ++i) Bt *= n;
    const std::int64_t M = n, K = n, R = Bt * M;
    Dims dims(rk, n);
    std::mt19937_64 g(3);
    std::vector<std::int64_t> coords(nnz * rk); std::vector<float> vals(nnz, 1.f);
    for (auto& c : coords) c = static_cast<std::int64_t>(g() % n);
    Coo A = Coo::from_triplets(dims, coords.data(), vals.data(), nnz);
    std::printf("rows R=%lld cols=%lld N=%lld nnz=%zu | B %.0f MB C %.0f MB\n", (long long)R, (long long)(Bt * K), (long long)N, A.nnz(), double(Bt * K * N) * 4e-6, double(R * N) * 4e-6);
    float* B = static_cast<float*>(std::malloc(static_cast<std::size_t>(Bt * K * N) * 4));
    for (std::int64_t i = 0; i < Bt * K * N; ++i) B[i] = 1.f;   // B fully touched (as the benchmark's operand is)
    float* Cr = static_cast<float*>(std::malloc(static_cast<std::size_t>(R * N) * 4)); std::memset(Cr, 0, static_cast<std::size_t>(R * N) * 4);
    mkl::spmm(A, B, M, K, N, Cr, Bt);   // builds + caches the CSR
    auto best = [&](auto&& f) { double b = 1e30; for (int r = 0; r < 200; ++r) b = std::min(b, f()); return b; };
    std::printf("reused C (touched)         : %8.2f ms (%.1f us)\n", best([&] { const auto t0 = clk::now(); mkl::spmm(A, B, M, K, N, Cr, Bt); return ms(t0); }), best([&] { const auto t0 = clk::now(); mkl::spmm(A, B, M, K, N, Cr, Bt); return ms(t0); }) * 1e3);
    std::printf("fresh C, no pre-touch      : %8.2f ms (alloc included)\n", best([&] { const auto t0 = clk::now(); float* C = new float[static_cast<std::size_t>(R * N)]; mkl::spmm(A, B, M, K, N, C, Bt); const double t = ms(t0); delete[] C; return t; }));
    std::printf("fresh C, memset BEFORE timer: %7.2f ms (spmm only)\n", best([&] { float* C = new float[static_cast<std::size_t>(R * N)]; std::memset(C, 0, static_cast<std::size_t>(R * N) * 4); const auto t0 = clk::now(); mkl::spmm(A, B, M, K, N, C, Bt); const double t = ms(t0); delete[] C; return t; }));
    std::printf("alloc + memset only        : %8.2f ms\n", best([&] { const auto t0 = clk::now(); float* C = new float[static_cast<std::size_t>(R * N)]; std::memset(C, 0, static_cast<std::size_t>(R * N) * 4); const double t = ms(t0); delete[] C; return t; }));
    {   // the dispatcher itself: by-value (fresh result each call) against _into on the reused scratch
        std::string lb, eq; for (int i = 0; i < rk - 2; ++i) lb += char('a' + i);
        eq = lb + "pq," + lb + "qz->" + lb + "pz";
        std::vector<Arg> args(2); args[0].sparse = &A; args[1].dense = B; args[1].dense_dims = Dims(); for (int i = 0; i < rk - 2; ++i) args[1].dense_dims.push_back(n); args[1].dense_dims.push_back(n); args[1].dense_dims.push_back(N);
        std::printf("einsum_auto_dense (by value, fresh result) : %8.2f ms (%.1f us)\n", best([&] { const auto t0 = clk::now(); NdVec y = einsum_auto_dense(eq, args); const double t = ms(t0); return t; }), best([&] { const auto t0 = clk::now(); NdVec y = einsum_auto_dense(eq, args); const double t = ms(t0); return t; }) * 1e3);
        float* sc = scratch::acquire(static_cast<std::size_t>(R * N));
        std::printf("einsum_auto_dense_into (scratch, reused)    : %8.2f ms (%.1f us)\n", best([&] { const auto t0 = clk::now(); einsum_auto_dense_into(eq, args, sc, static_cast<std::size_t>(R * N)); return ms(t0); }), best([&] { const auto t0 = clk::now(); einsum_auto_dense_into(eq, args, sc, static_cast<std::size_t>(R * N)); return ms(t0); }) * 1e3);
        std::printf("einsum_auto_dense_into accumulate (beta=1)  : %8.2f ms\n", best([&] { const auto t0 = clk::now(); einsum_auto_dense_into(eq, args, sc, static_cast<std::size_t>(R * N), true); return ms(t0); }));
    }
    std::printf("spmm with Bt=1 (one %lldx%lld block, same nnz): ", (long long)R, (long long)(Bt * K));
    { Coo A1 = Coo::from_triplets({R, Bt * K}, std::vector<std::int64_t>([&] { std::vector<std::int64_t> c; for (std::size_t i = 0; i < nnz; ++i) { c.push_back(g() % R); c.push_back(g() % (Bt * K)); } return c; }()).data(), vals.data(), nnz);
      mkl::spmm(A1, B, R, Bt * K, N, Cr, 1);
      std::printf("%.2f ms\n", best([&] { const auto t0 = clk::now(); mkl::spmm(A1, B, R, Bt * K, N, Cr, 1); return ms(t0); })); }
}
