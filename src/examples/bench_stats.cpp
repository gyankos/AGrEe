// bench_stats.cpp - cost of the ingest statistics against the load itself.  For rank r in 2..7 and nnz in {1e4, 1e5, 1e6, 1e7}: time from_keys (sort), prefix_counts()
// (one pass), axis_distinct() (sample), and check prefix_counts() against a brute-force count of distinct prefixes. Usage: bench_stats [--csv out.csv]
#include <algorithm>
#include <cmath>
#include <chrono>
#include <cstdio>
#include <fstream>
#include <random>
#include <set>
#include <string>
#include <vector>

#include "logds/AGREE/computation_graph/operands/intermediate/sparse_coo.hpp"

using namespace logds::AGREE;
using clk = std::chrono::steady_clock;
static double ms(clk::time_point a) { return std::chrono::duration<double, std::milli>(clk::now() - a).count(); }
int main(int argc, char** argv) {
    std::string csv = "bench_stats.csv";
    for (int i = 1; i < argc; ++i) if (std::string(argv[i]) == "--csv") csv = argv[++i];
    std::ofstream out(csv);
    out << "rank,nnz,ext,load_ms,prefix_ms,axis_ms,prefix_pct_of_load,axis_pct_of_load,prefix_ns_per_nnz,exact\n";
    int bad = 0;
    for (int r = 2; r <= 7; ++r)
        for (std::size_t nnz : {10000ul, 100000ul, 1000000ul, 10000000ul}) {
            // extent so that numel ~ 50 x nnz (density ~2%), capped by u64
            int ext = std::max(2, static_cast<int>(std::pow(50.0 * static_cast<double>(nnz), 1.0 / r)));
            coo::Dims dims(static_cast<std::size_t>(r), ext);
            std::mt19937_64 g(r * 131 + nnz);
            double numel = std::pow(static_cast<double>(ext), r);
            std::vector<std::uint64_t> keys(nnz); std::vector<float> vals(nnz, 1.f);
            for (auto& k : keys) k = g() % static_cast<std::uint64_t>(numel);
            double best_load = 1e300; coo::Coo c;
            for (int rep = 0; rep < 3; ++rep) { const auto t = clk::now(); c = coo::Coo::from_keys(dims, keys, vals); best_load = std::min(best_load, ms(t)); }
            const auto t1 = clk::now(); const auto& pc = c.prefix_counts(); const double t_pc = ms(t1);
            const auto t2 = clk::now(); (void)c.axis_distinct(); const double t_ad = ms(t2);
            // brute force check (only up to 1e6 entries)
            bool exact = true; double max_rel = 0;
            if (c.nnz() <= 1000000) {
                std::vector<std::uint64_t> ss(static_cast<std::size_t>(r)); std::uint64_t t = 1;
                for (int l = r; l-- > 0;) { ss[static_cast<std::size_t>(l)] = t; t *= static_cast<std::uint64_t>(ext); }
                for (int l = 0; l < r; ++l) { std::set<std::uint64_t> s; for (std::size_t i = 0; i < c.nnz(); ++i) s.insert(c.key[i] / ss[static_cast<std::size_t>(l)]); const double rel = std::fabs(static_cast<double>(pc[static_cast<std::size_t>(l)]) - static_cast<double>(s.size())) / static_cast<double>(s.size()); max_rel = std::max(max_rel, rel); if (s.size() != pc[static_cast<std::size_t>(l)]) exact = false; }
            }
                        std::printf("rank %d nnz %8zu (stored %8zu) load %9.3f ms  prefix %7.3f ms (%5.1f%%, %.2f ns/nnz)  axis %6.3f ms (%5.1f%%)  %s\n", r, nnz, c.nnz(), best_load, t_pc, 100 * t_pc / best_load, 1e6 * t_pc / c.nnz(), t_ad, 100 * t_ad / best_load, exact ? "exact" : "approx");
            if (!exact) std::printf("        max relative error of a level count: %.1f%%\n", 100 * max_rel);
            bad += (!exact && max_rel > 0.12);
            out << r << ',' << nnz << ',' << ext << ',' << best_load << ',' << t_pc << ',' << t_ad << ',' << 100 * t_pc / best_load << ',' << 100 * t_ad / best_load << ',' << 1e6 * t_pc / c.nnz() << ',' << exact << '\n';
        }
    return bad ? 1 : 0;
}
