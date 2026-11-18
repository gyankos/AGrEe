// bench_dense_fused - dense star / chain3: every fused kernel, the library path (NdVec::einsum) and the cost-rule choice, with the error against a float64 reference.
// usage: bench_dense_fused [--min-time S] [--csv FILE] [--zeros F]   (run one process per machine state; pin with taskset)
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <random>
#include <string>
#include "logds/AGREE/utilities/aligned.hpp"
#include "logds/AGREE/computation_graph/components/nodes/ForeSum/kernels/dense/dense_fused.hpp"
#include "logds/AGREE/computation_graph/operands/backends/std/nd_vec_tensor.hpp"
using namespace logds::AGREE; namespace df = logds::AGREE::dense_fused;
using clk = std::chrono::steady_clock;
template <class F> double med_ms(F&& f, double min_time) {   // median of single-call times over >= min_time seconds (>= 7 calls)
    std::vector<double> t; const auto t0 = clk::now();
    do { const auto a = clk::now(); f(); t.push_back(std::chrono::duration<double, std::milli>(clk::now() - a).count()); } while (t.size() < 7 || std::chrono::duration<double>(clk::now() - t0).count() < min_time);
    std::sort(t.begin(), t.end()); return t[t.size() / 2];
}
AlignedVec<float> rnd(std::size_t n, unsigned seed, double zeros) {
    std::mt19937 g(seed); std::uniform_real_distribution<float> u(-1.f, 1.f); std::uniform_real_distribution<double> z(0, 1);
    AlignedVec<float> v(n); for (auto& x : v) x = z(g) < zeros ? 0.f : u(g); return v;
}
int main(int argc, char** argv) {
    double min_time = 0.3, zeros = 0.0; std::string csv;
    for (int i = 1; i + 1 < argc; i += 2) { std::string k = argv[i]; if (k == "--min-time") min_time = std::stod(argv[i + 1]); else if (k == "--csv") csv = argv[i + 1]; else if (k == "--zeros") zeros = std::stod(argv[i + 1]); }
    std::ofstream fo; if (!csv.empty()) { const bool fresh = !std::ifstream(csv).good(); fo.open(csv, std::ios::app); if (fresh) fo << "workload,shape,zeros,kernel,ms,err,chosen\n"; }
    auto emit = [&](const std::string& w, const std::string& sh, const std::string& k, double ms, double err, bool chosen) {
        std::printf("%-7s %-26s z=%.2f %-24s %9.4f ms  err %.2e %s\n", w.c_str(), sh.c_str(), zeros, k.c_str(), ms, err, chosen ? "<- chosen" : "");
        if (fo) fo << w << ',' << sh << ',' << zeros << ',' << k << ',' << ms << ',' << err << ',' << chosen << '\n';
    };
    // ---- star ----
    for (std::size_t S : {64, 512, 4096, 16384}) {
        const std::size_t B = 8, X = 16; df::StarShape ss; ss.k = 3; ss.S = S; ss.B = B; for (int j = 0; j < 3; ++j) ss.n[j] = X;
        AlignedVec<float> d[3] = {rnd(S * B * X, 1, zeros), rnd(S * B * X, 2, zeros), rnd(S * B * X, 3, zeros)}; const float* op[3] = {d[0].data(), d[1].data(), d[2].data()};
        std::vector<double> ref(S, 0.0);
        for (std::size_t s = 0; s < S; ++s) for (std::size_t b = 0; b < B; ++b) { double p = 1; for (int j = 0; j < 3; ++j) { double r = 0; for (std::size_t x = 0; x < X; ++x) r += d[j][(s * B + b) * X + x]; p *= r; } ref[s] += p; }
        auto err = [&](const float* o) { double m = 0, e = 0; for (double r : ref) m = std::max(m, std::abs(r)); for (std::size_t s = 0; s < S; ++s) e = std::max(e, std::abs(o[s] - ref[s])); return e / std::max(m, 1e-6); };
        const std::string sh = "S=" + std::to_string(S) + ",B=8,X=16"; const auto chosen = df::choose_star(ss);
        std::vector<NdVec> ops; for (int j = 0; j < 3; ++j) ops.emplace_back(IntShape{(std::int64_t)S, (std::int64_t)B, (std::int64_t)X}, FloatBuf::view(d[j].data(), S * B * X, nullptr));
        NdVec y = NdVec::einsum("sbx,sby,sbz->s", ops); const double e0 = err(y.values().data());
        emit("star", sh, "ndvec.einsum", med_ms([&] { y = NdVec::einsum("sbx,sby,sbz->s", ops); }, min_time), e0, false);
        const std::vector<std::vector<std::int64_t>> shapes(3, {(std::int64_t)S, (std::int64_t)B, (std::int64_t)X});
        for (df::Kernel k : {df::Kernel::StarFused, df::Kernel::StarPresum}) {
            std::vector<float> out; std::vector<std::int64_t> os;
            df::run_kernel(k, "sbx,sby,sbz->s", shapes, op, out, os);
            emit("star", sh, df::kernel_name(k), med_ms([&] { df::run_kernel(k, "sbx,sby,sbz->s", shapes, op, out, os); }, min_time), err(out.data()), k == chosen);
        }
    }
    // ---- chain3: B=1024 rows, I, H=64, K=32 ----
    for (std::size_t I : {256, 512, 2048, 8192}) {
        const std::size_t A = 1024, C = 64, D = 32; df::ChainShape cs{A, I, C, D};
        auto X = rnd(A * I, 1, zeros), W1 = rnd(I * C, 2, 0.0), W2 = rnd(C * D, 3, 0.0); const float* op[3] = {X.data(), W1.data(), W2.data()};
        std::vector<double> ref(A * D, 0.0);
        for (std::size_t a = 0; a < A; ++a) for (std::size_t h = 0; h < C; ++h) { double t = 0; for (std::size_t b = 0; b < I; ++b) t += (double)X[a * I + b] * W1[b * C + h]; for (std::size_t q = 0; q < D; ++q) ref[a * D + q] += t * W2[h * D + q]; }
        auto err = [&](const float* o) { double m = 0, e = 0; for (double r : ref) m = std::max(m, std::abs(r)); for (std::size_t i = 0; i < ref.size(); ++i) e = std::max(e, std::abs(o[i] - ref[i])); return e / std::max(m, 1e-6); };
        const std::string sh = "A=1024,B=" + std::to_string(I) + ",C=64,D=32"; const auto chosen = df::choose_chain(cs);
        std::vector<NdVec> ops; ops.emplace_back(IntShape{(std::int64_t)A, (std::int64_t)I}, FloatBuf::view(X.data(), A * I, nullptr)); ops.emplace_back(IntShape{(std::int64_t)I, (std::int64_t)C}, FloatBuf::view(W1.data(), I * C, nullptr)); ops.emplace_back(IntShape{(std::int64_t)C, (std::int64_t)D}, FloatBuf::view(W2.data(), C * D, nullptr));
        NdVec y = NdVec::einsum("ab,bc,cd->ad", ops);
        emit("chain3", sh, "ndvec.einsum", med_ms([&] { y = NdVec::einsum("ab,bc,cd->ad", ops); }, min_time), err(y.values().data()), false);
        const std::vector<std::vector<std::int64_t>> shapes = {{(std::int64_t)A, (std::int64_t)I}, {(std::int64_t)I, (std::int64_t)C}, {(std::int64_t)C, (std::int64_t)D}};
        for (df::Kernel k : {df::Kernel::ChainRowblock, df::Kernel::ChainAssoc, df::Kernel::ChainTile}) {
            std::vector<float> out; std::vector<std::int64_t> os;
            df::run_kernel(k, "ab,bc,cd->ad", shapes, op, out, os);
            emit("chain3", sh, df::kernel_name(k), med_ms([&] { df::run_kernel(k, "ab,bc,cd->ad", shapes, op, out, os); }, min_time), err(out.data()), k == chosen);
        }
    }
}
