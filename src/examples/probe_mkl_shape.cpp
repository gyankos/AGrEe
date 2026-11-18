// probe_mkl_shape.cpp - mkl::spmm time against block shape at FIXED nnz: separates per-row cost, per-cell cost and gather cost.
//   usage: probe_mkl_shape [nnz]      (run with MKL_NUM_THREADS=1 and without, under taskset)
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>
#include "logds/AGREE/computation_graph/operands/intermediate/sparse_coo.hpp"
#include "logds/AGREE/computation_graph/components/nodes/ForeSum/kernels/mkl/mkl_route.hpp"
using namespace logds::AGREE::coo;
int main(int argc, char** argv) {
    const std::size_t nnz = argc > 1 ? std::strtoull(argv[1], nullptr, 10) : 10000;
    std::printf("mkl available=%d nnz=%zu\nR(rows) K N | cells(MB) | ms | ns/row | ns/cell\n", int(mkl::available()), nnz);
    std::mt19937_64 g(1);
    struct S { std::int64_t R, K, N; };
    for (S s : {S{1 << 14, 64, 16}, S{1 << 16, 64, 16}, S{1 << 18, 64, 16}, S{1 << 20, 64, 16}, S{1 << 22, 64, 16},
                S{1 << 18, 64, 4}, S{1 << 18, 64, 64}, S{1 << 18, 64, 256}, S{1 << 14, 64, 1024}, S{1 << 16, 64, 1024},
                S{1 << 18, 4096, 16}, S{1 << 18, 1 << 20, 16}}) {
        // one batch block (batch = 1): rows R, columns K; random positions
        std::vector<std::uint64_t> key(nnz);
        for (auto& k : key) k = (g() % static_cast<std::uint64_t>(s.R)) * static_cast<std::uint64_t>(s.K) + g() % static_cast<std::uint64_t>(s.K);
        std::vector<std::int64_t> coords; std::vector<float> vals(nnz, 1.f);
        for (auto k : key) { coords.push_back(static_cast<std::int64_t>(k / s.K)); coords.push_back(static_cast<std::int64_t>(k % s.K)); }
        Coo A = Coo::from_triplets({s.R, s.K}, coords.data(), vals.data(), nnz);
        std::vector<float> B(static_cast<std::size_t>(s.K * s.N), 1.f), C(static_cast<std::size_t>(s.R * s.N), 0.f);
        mkl::spmm(A, B.data(), s.R, s.K, s.N, C.data(), 1);   // warm: builds the CSR
        double best = 1e30;
        for (int r = 0; r < 7; ++r) {
            const auto t0 = std::chrono::steady_clock::now();
            mkl::spmm(A, B.data(), s.R, s.K, s.N, C.data(), 1);
            best = std::min(best, std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
        }
        double fresh = 1e30, touch = 1e30;   // C allocated (and freed) per call: pays the first touch; `touch` = the same allocation written by memset alone
        for (int r = 0; r < 5; ++r) {
            { const auto t0 = std::chrono::steady_clock::now();
              float* Cf = new float[static_cast<std::size_t>(s.R * s.N)];
              mkl::spmm(A, B.data(), s.R, s.K, s.N, Cf, 1);
              fresh = std::min(fresh, std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
              delete[] Cf; }
            { const auto t0 = std::chrono::steady_clock::now();
              float* Cf = new float[static_cast<std::size_t>(s.R * s.N)];
              std::memset(Cf, 0, static_cast<std::size_t>(s.R * s.N) * 4);
              touch = std::min(touch, std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
              delete[] Cf; }
        }
        std::printf("   reused %.2f ms | fresh C %.2f ms | alloc+memset only %.2f ms\n", best, fresh, touch);
        std::printf("%9lld %8lld %5lld | %8.1f | %9.3f | %7.2f | %6.3f\n", (long long)s.R, (long long)s.K, (long long)s.N, double(s.R * s.N) * 4e-6, best, best * 1e6 / double(s.R), best * 1e6 / double(s.R * s.N));
    }
}
