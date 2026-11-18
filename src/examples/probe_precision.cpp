// probe_precision.cpp - accuracy of the multiway join for MTTKRP under the three accumulation modes, against a double reference. Usage: probe_precision [n] [nnz]
#include <cmath>
#include <cstdio>
#include <random>
#include <vector>
#include "logds/AGREE/computation_graph/operands/intermediate/csf.hpp"
#include "logds/AGREE/computation_graph/components/nodes/ForeSum/kernels/sparse_coo_kernels.hpp"
#include "logds/AGREE/computation_graph/operands/backends/std/nd_vec_tensor.hpp"
#include "logds/AGREE/computation_graph/operands/intermediate/sparse_coo.hpp"
#include "logds/AGREE/computation_graph/components/nodes/ForeSum/sparse_dispatch.hpp"
using namespace logds::AGREE;
int main(int argc, char** argv) {
    const int n = argc > 1 ? std::atoi(argv[1]) : 100, R = 16; const std::size_t nnz = argc > 2 ? std::stoul(argv[2]) : 50000;
    std::mt19937 g(5); std::normal_distribution<float> N(0.f, 1.f);
    std::vector<std::int64_t> co; std::vector<float> v;
    for (std::size_t i = 0; i < nnz; ++i) { co.push_back(g() % n); co.push_back(g() % n); co.push_back(g() % n); v.push_back(N(g)); }
    coo::Coo S = coo::Coo::from_triplets({n, n, n}, co.data(), v.data(), v.size(), coo::SortAlgo::InPlace);
    std::vector<float> D1(n * R), D2(n * R);
    for (auto& x : D1) x = N(g);
    for (auto& x : D2) x = N(g);
    std::vector<double> ref(static_cast<std::size_t>(n) * R, 0.0), mag(ref.size(), 0.0);
    for (std::size_t i = 0; i < S.nnz(); ++i) {
        std::uint64_t k = S.key[i]; const int c = k % n, b = (k / n) % n, a = k / n / n;
        for (int z = 0; z < R; ++z) { const double t = static_cast<double>(S.val[i]) * D1[b * R + z] * D2[c * R + z]; ref[a * R + z] += t; mag[a * R + z] += std::fabs(t); }
    }
    for (int mode : {0, 1, 2, 3}) {
        csf::Tuning t = csf::tuning(); t.precision = mode; csf::set_tuning(t);
        std::vector<coo::Arg> args(3);
        args[0].sparse = &S;
        args[1].dense = D1.data(); args[1].dense_dims = {n, R};
        args[2].dense = D2.data(); args[2].dense_dims = {n, R};
        NdVec y = coo::einsum_dense_out("abc,bz,cz->az", args);
        coo::AutoOptions o; o.force = 0;   // the route the benchmark's "join" column forces
        NdVec y2 = coo::einsum_auto_dense("abc,bz,cz->az", args, nullptr, o);
        {
            double w2 = 0;
            for (std::size_t i = 0; i < ref.size(); ++i) if (mag[i] > 0) w2 = std::max(w2, std::fabs(y2.values()[i] - ref[i]) / (mag[i] * 5.96e-8));
            std::printf("  via einsum_auto_dense(force=0): max err %.3f u\n", w2);
        }
        double worst = 0, sum = 0; std::size_t cnt = 0;
        for (std::size_t i = 0; i < ref.size(); ++i) if (mag[i] > 0) { const double e = std::fabs(y.values()[i] - ref[i]) / (mag[i] * 5.96e-8); worst = std::max(worst, e); sum += e; ++cnt; }
        std::printf("precision %d: max err %.3f u, mean %.3f u over %zu cells\n", mode, worst, sum / cnt, cnt);
    }
}
