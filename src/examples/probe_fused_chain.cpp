// probe_fused_chain.cpp - S[M,K] * D1[K,N] * D2[N,Z] -> [M,Z]: the fused row-workspace kernel against the pairwise route (MKL SpMM + dense engine), both forced through
// einsum_auto_dense_into on a reused buffer (first touch excluded). CSV: M,K,N,Z,nnz,fused_ms,pair_ms.   usage: probe_fused_chain [out.csv]
#include <chrono>
#include <cstdio>
#include <random>
#include <vector>
#include "logds/AGREE/computation_graph/operands/intermediate/sparse_coo.hpp"
#include "logds/AGREE/computation_graph/components/nodes/ForeSum/kernels/sparse_coo_kernels.hpp"
#include "logds/AGREE/computation_graph/components/nodes/ForeSum/sparse_dispatch.hpp"
using namespace logds::AGREE::coo;
using clk = std::chrono::steady_clock;
static double ms(clk::time_point a) { return std::chrono::duration<double, std::milli>(clk::now() - a).count(); }
int main(int argc, char** argv) {
    std::FILE* out = argc > 1 ? std::fopen(argv[1], "w") : stdout;
    std::fprintf(out, "M,K,N,Z,nnz,fused_ms,pair_ms\n");
    std::mt19937_64 g(11);
    for (std::int64_t n : {50, 300, 2000, 12000, 80000})
        for (std::int64_t R : {4, 16, 64})
            for (double dens : {1e-4, 1e-3, 1e-2, 1e-1}) {
                const double want = dens * double(n) * double(n);
                if (want < 4 || want > 6e6) continue;
                const std::size_t nnz = std::size_t(want);
                std::vector<std::int64_t> coords; std::vector<float> vals(nnz, 1.f);
                for (std::size_t i = 0; i < nnz; ++i) { coords.push_back(std::int64_t(g() % n)); coords.push_back(std::int64_t(g() % n)); }
                Coo S = Coo::from_triplets({n, n}, coords.data(), vals.data(), nnz);
                std::vector<float> D1(std::size_t(n * R), 0.5f), D2(std::size_t(R * R), 0.25f), C(std::size_t(n * R), 0.f);
                std::vector<Arg> args(3); args[0].sparse = &S; args[1].dense = D1.data(); args[1].dense_dims = {n, R}; args[2].dense = D2.data(); args[2].dense_dims = {R, R};
                auto t = [&](Strategy st) {
                    AutoOptions o; o.force = int(st);
                    einsum_auto_dense_into("ab,by,yz->az", args, C.data(), C.size(), false, nullptr, o);
                    double b = 1e30; const int reps = nnz * R > 2e7 ? 5 : 31;
                    for (int r = 0; r < reps; ++r) { const auto t0 = clk::now(); einsum_auto_dense_into("ab,by,yz->az", args, C.data(), C.size(), false, nullptr, o); b = std::min(b, ms(t0)); }
                    return b;
                };
                std::fprintf(out, "%lld,%lld,%lld,%lld,%zu,%.6f,%.6f\n", (long long)n, (long long)n, (long long)R, (long long)R, S.nnz(), t(Strategy::ChainFused), t(Strategy::PairwiseChain));
                std::fflush(out);
            }
}
