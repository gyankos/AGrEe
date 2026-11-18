// bench_mirror.cpp - what the persistent dense mirror saves on a repeated dense route (the sparse-to-dense conversion of the sparse operand).
// y[i,j,r] = sum_k A[i,j,k] B[k,r], A sparse (random, given density), B dense; forced DenseFull; warm medians with and without AutoOptions::mirror.
// Usage: bench_mirror [--reps N] [--csv file]
#include <algorithm>
#include <chrono>
#include <fstream>
#include <iostream>
#include <random>
#include <vector>

#include "logds/AGREE/computation_graph/operands/intermediate/sparse_coo.hpp"
#include "logds/AGREE/computation_graph/components/nodes/ForeSum/kernels/sparse_coo_kernels.hpp"
#include "logds/AGREE/computation_graph/components/nodes/ForeSum/sparse_dispatch.hpp"

using namespace logds::AGREE;
using clk = std::chrono::steady_clock;
template <class F>
static double med_ms(int reps, F&& f) {
    f();
    std::vector<double> t;
    for (int i = 0; i < reps; ++i) { const auto a = clk::now(); f(); t.push_back(std::chrono::duration<double, std::milli>(clk::now() - a).count()); }
    std::sort(t.begin(), t.end());
    return t[t.size() / 2];
}
int main(int argc, char** argv) {
    int reps = 15;
    std::string csv = "bench_mirror.csv";
    for (int i = 1; i < argc; ++i) { std::string a = argv[i]; if (a == "--reps") reps = std::stoi(argv[++i]); else if (a == "--csv") csv = argv[++i]; }
    std::ofstream out(csv);
    out << "extent,r,density,no_mirror_ms,mirror_ms,build_ms,speedup\n";
    for (int n : {32, 64, 96}) {
        for (int r : {4, 32}) {
            for (double dens : {0.5, 0.1}) {
                const coo::Dims da{n, n, n}, db{n, r};
                std::mt19937_64 g(11);
                std::uniform_real_distribution<float> u(-1.f, 1.f), p(0.f, 1.f);
                std::vector<std::int64_t> co;
                std::vector<float> va;
                for (int i = 0; i < n; ++i) for (int j = 0; j < n; ++j) for (int k = 0; k < n; ++k) if (p(g) < dens) { co.push_back(i); co.push_back(j); co.push_back(k); va.push_back(u(g)); }
                coo::Coo A = coo::Coo::from_triplets(da, co.data(), va.data(), va.size());
                std::vector<float> B(static_cast<std::size_t>(n) * static_cast<std::size_t>(r));
                for (auto& x : B) x = u(g);
                std::vector<coo::Arg> args(2);
                args[0].sparse = &A; args[1].dense = B.data(); args[1].dense_dims = db;
                coo::AutoOptions o; o.force = static_cast<int>(coo::Strategy::DenseFull);
                const double t0 = med_ms(reps, [&] { (void)coo::einsum_auto_dense("ijk,kr->ijr", args, nullptr, o); });
                o.mirror = true;
                const auto b0 = clk::now();
                A.dense_mirror();
                const double build = std::chrono::duration<double, std::milli>(clk::now() - b0).count();
                const double t1 = med_ms(reps, [&] { (void)coo::einsum_auto_dense("ijk,kr->ijr", args, nullptr, o); });
                A.drop_dense_mirror();
                out << n << ',' << r << ',' << dens << ',' << t0 << ',' << t1 << ',' << build << ',' << t0 / t1 << "\n";
                std::cerr << "n=" << n << " r=" << r << " dens=" << dens << ": " << t0 << " ms -> " << t1 << " ms with the mirror (build " << build << " ms)\n";
            }
        }
    }
    return 0;
}
