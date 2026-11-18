// bench_coo_sort.cpp - cost of sorting COO into the single block: stable LSD radix (scratch in the block), in-place American-flag radix (no scratch),
// std::stable_sort of an index (baseline). One process per variant so ru_maxrss / page faults are attributable.
//   bench_coo_sort --algo radix|inplace|argsort --n 4000000 --dims 2048,2048,256 [--reps 5]
// Output (CSV): algo,n,dims,block_bytes_per_nnz,ingest_ms,reorder_ms,peak_rss_delta_mb,minor_faults_delta
#include <sys/resource.h>

#include <algorithm>
#include <chrono>
#include <iostream>
#include <random>
#include <string>

#include "logds/AGREE/computation_graph/operands/intermediate/sparse_coo.hpp"

using namespace logds::AGREE;
using clk = std::chrono::steady_clock;

int main(int argc, char** argv) {
    std::string algo = "radix", dimstr = "2048,2048,256";
    std::size_t n = 4000000;
    int reps = 5;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--algo") algo = argv[++i];
        else if (a == "--n") n = std::stoull(argv[++i]);
        else if (a == "--dims") dimstr = argv[++i];
        else if (a == "--reps") reps = std::stoi(argv[++i]);
    }
    coo::Dims dims;
    for (size_t p = 0;;) { auto q = dimstr.find(',', p); dims.push_back(std::stoll(dimstr.substr(p, q == std::string::npos ? q : q - p))); if (q == std::string::npos) break; p = q + 1; }
    const std::uint64_t N = coo::numel_of(dims);
    std::mt19937_64 g(1);
    std::vector<std::uint64_t> keys(n);
    std::vector<float> vals(n);
    for (std::size_t i = 0; i < n; ++i) { keys[i] = g() % N; vals[i] = static_cast<float>(i % 97) * 0.01f; }
    const auto alg = algo == "radix" ? coo::SortAlgo::Radix : algo == "inplace" ? coo::SortAlgo::InPlace : coo::SortAlgo::Argsort;
    auto usage = [] { rusage u{}; getrusage(RUSAGE_SELF, &u); return u; };
    const rusage u0 = usage();
    std::vector<double> ti, tr;
    coo::Coo c;
    std::vector<int> rev(dims.size());
    for (std::size_t i = 0; i < rev.size(); ++i) rev[i] = static_cast<int>(rev.size() - 1 - i);
    for (int r = 0; r < reps; ++r) {
        auto a = clk::now();
        c = coo::Coo::from_keys(dims, keys, vals, alg);
        ti.push_back(std::chrono::duration<double, std::milli>(clk::now() - a).count());
        a = clk::now();
        c.reorder(rev, alg == coo::SortAlgo::Radix ? coo::SortAlgo::Radix : alg);
        tr.push_back(std::chrono::duration<double, std::milli>(clk::now() - a).count());
    }
    const rusage u1 = usage();
    std::sort(ti.begin(), ti.end());
    std::sort(tr.begin(), tr.end());
    std::cout << algo << ',' << n << ",\"" << dimstr << "\"" << ',' << static_cast<double>(c.bytes()) / static_cast<double>(c.nnz()) << ',' << ti[ti.size() / 2] << ',' << tr[tr.size() / 2] << ','
              << (u1.ru_maxrss - u0.ru_maxrss) / 1024.0 << ',' << (u1.ru_minflt - u0.ru_minflt) << '\n';
}
