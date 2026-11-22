// probe_spgemm.cpp - times spgemm::multiply (numeric pass, median of 7 after a warm call; ONE process per case, run pinned: taskset -c 0) and prints the line of results/probe_gustavson.cpp plus the skews.
// usage: probe_spgemm M K N ra rb [skewA skewB] [--sketch-only]
//   ra / rb: mean entries per row of A / B; skewA / skewB: sigma of a log-normal row-length distribution with the SAME mean (0 = every row has exactly ra / rb entries: the recipe of probe_gustavson.cpp, same seeds -> the same data)
//   stderr: the sketches of the real arrays: `join <M> <nnz_a> <np> <flops_ent> <a f>...` (hw::JoinSketch), `rowlen A|B ...` (hw::RowLengthSketch), `exact <flops> <nnzC_expected_by_analyse> <nnzC>`.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <string>
#include <vector>
#include "logds/AGREE/computation_graph/components/nodes/ForeSum/kernels/spgemm/spgemm.hpp"
#include "logds/AGREE/hw/index_sketch.hpp"
#include "logds/AGREE/hw/join_sketch.hpp"
using namespace logds::AGREE::coo;
static Coo mk(int64_t R, int64_t C, int64_t per, double sigma, unsigned seed) {
    std::mt19937_64 g(seed), gl(seed + 1000); std::normal_distribution<double> nd(0.0, 1.0); const double mu = std::log(static_cast<double>(per)) - 0.5 * sigma * sigma;
    std::vector<std::uint64_t> k; std::vector<float> v; k.reserve(static_cast<std::size_t>(R * per)); std::vector<std::uint64_t> row;
    for (int64_t r = 0; r < R; ++r) {
        const int64_t len = sigma == 0.0 ? per : std::min<int64_t>(C, std::max<int64_t>(1, static_cast<int64_t>(std::llround(std::exp(mu + sigma * nd(gl))))));
        row.assign(static_cast<std::size_t>(len), 0); for (auto& x : row) x = g() % static_cast<std::uint64_t>(C);
        std::sort(row.begin(), row.end()); row.erase(std::unique(row.begin(), row.end()), row.end()); for (auto c : row) { k.push_back(static_cast<std::uint64_t>(r * C) + c); v.push_back(1.f); }
    }
    return Coo::from_sorted_unique(Dims{R, C}, k, v);
}
static void csr(const Coo& X, int64_t R, int64_t C, std::vector<std::uint32_t>& rp, std::vector<std::uint32_t>& col) {
    rp.assign(static_cast<std::size_t>(R) + 1, 0); col.resize(X.nnz());
    for (std::size_t i = 0; i < X.nnz(); ++i) { ++rp[static_cast<std::size_t>(X.key[i] / static_cast<std::uint64_t>(C)) + 1]; col[i] = static_cast<std::uint32_t>(X.key[i] % static_cast<std::uint64_t>(C)); }
    for (int64_t r = 0; r < R; ++r) rp[static_cast<std::size_t>(r) + 1] += rp[static_cast<std::size_t>(r)];
}
int main(int argc, char** a) {
    if (argc < 6) { std::fprintf(stderr, "usage: probe_spgemm M K N ra rb [skewA skewB] [--sketch-only]\n"); return 2; }
    const bool sk_only = std::string(a[argc - 1]) == "--sketch-only"; const int na = argc - (sk_only ? 1 : 0);
    const int64_t M = atoll(a[1]), K = atoll(a[2]), N = atoll(a[3]), ra = atoll(a[4]), rb = atoll(a[5]); const double sA = na > 6 ? atof(a[6]) : 0.0, sB = na > 7 ? atof(a[7]) : 0.0;
    Coo A = mk(M, K, ra, sA, 1), B = mk(K, N, rb, sB, 2);
    std::vector<std::uint32_t> arp, acol, brp, bcol; csr(A, M, K, arp, acol); csr(B, K, N, brp, bcol);
    const auto js = logds::AGREE::hw::JoinSketch::of(arp.data(), static_cast<std::size_t>(M), acol.data(), brp.data());
    std::fprintf(stderr, "join %lld %zu %zu %.17g", static_cast<long long>(M), js.nnz_a, js.np, js.flops_ent); for (std::size_t i = 0; i < js.np; ++i) std::fprintf(stderr, " %g %g", js.a[i], js.f[i]); std::fprintf(stderr, "\n");
    const auto ra_s = logds::AGREE::hw::RowLengthSketch::of(arp.data(), static_cast<std::size_t>(M)), rb_s = logds::AGREE::hw::RowLengthSketch::of(brp.data(), static_cast<std::size_t>(K));
    std::fprintf(stderr, "rowlen A %zu %zu %.17g %.17g %.17g\nrowlen B %zu %zu %.17g %.17g %.17g\n", ra_s.rows, ra_s.np, ra_s.mean, ra_s.std, ra_s.max, rb_s.rows, rb_s.np, rb_s.mean, rb_s.std, rb_s.max);
    spgemm::Stats an; spgemm::analyse(A, M, K, B, N, an);
    spgemm::Stats st; Coo out; spgemm::multiply(A, M, K, B, N, out, true, &st);   // warm: builds the CSR caches
    std::fprintf(stderr, "exact %.0f %.0f %zu\n", an.flops, an.out_nnz, out.nnz());
    if (sk_only) return 0;
    std::vector<double> t, s;
    for (int i = 0; i < 7; ++i) { spgemm::Stats x; Coo o; spgemm::multiply(A, M, K, B, N, o, true, &x); t.push_back(x.numeric_ms); s.push_back(x.symbolic_ms); }
    std::sort(t.begin(), t.end()); std::sort(s.begin(), s.end()); const double num = t[3] * 1e6;
    std::printf("M=%lld K=%lld N=%lld ra=%lld rb=%lld | nnzA=%zu nnzB=%zu flops=%.0f nnzC=%zu | numeric %.0f ns (%.2f ns/flop, %.1f ns/start, %.1f ns/Cnnz) symbolic %.0f ns | skewA=%g skewB=%g\n",
                static_cast<long long>(M), static_cast<long long>(K), static_cast<long long>(N), static_cast<long long>(ra), static_cast<long long>(rb), A.nnz(), B.nnz(), an.flops, out.nnz(), num, num / an.flops, num / static_cast<double>(A.nnz()), num / static_cast<double>(out.nnz()), s[3] * 1e6, sA, sB);
}
