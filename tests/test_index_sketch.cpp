// the index-locality sketch: exact range, sequential runs are not jumps, shuffles are, and the fraction depends on the consumer's row stride / run / window
#include <catch2/catch_test_macros.hpp>
#include <algorithm>
#include <cstdint>
#include <numeric>
#include <random>
#include <vector>
#include "logds/AGREE/hw/index_sketch.hpp"
using logds::AGREE::hw::IndexSketch;

TEST_CASE("index sketch: range is exact, empty and single-element inputs are safe", "[sketch]") {
    std::vector<std::uint32_t> v{7, 3, 9, 3, 1000, 2};
    const auto s = IndexSketch::of(v.data(), v.size());
    CHECK(s.min == 2); CHECK(s.max == 1000); CHECK(s.n == 6);
    CHECK(IndexSketch::of(v.data(), 0).random_fraction(4, 4, 64) == 0.0);
    CHECK(IndexSketch::of(v.data(), 1).random_fraction(4, 4, 64) == 0.0);
}

TEST_CASE("index sketch: consecutive rows are sequential for any row stride, a shuffle is random", "[sketch]") {
    const std::size_t n = 100000, N = 64;                       // rows of N floats
    std::vector<std::uint32_t> seq(n); std::iota(seq.begin(), seq.end(), 0u);
    const auto a = IndexSketch::of(seq.data(), n);
    CHECK(a.random_fraction(N * 4, N * 4, 64) == 0.0);          // next row starts exactly where the run ended
    std::vector<std::uint32_t> shuf = seq; std::mt19937 g(1); std::shuffle(shuf.begin(), shuf.end(), g);
    const auto b = IndexSketch::of(shuf.data(), n);
    CHECK(b.random_fraction(N * 4, N * 4, 64) > 0.99);
    CHECK(b.np == IndexSketch::kPairs);
}

TEST_CASE("index sketch: forward gaps inside the window are sequential, outside are random; backward is always random", "[sketch]") {
    std::vector<std::uint64_t> fwd(5000); for (std::size_t i = 0; i < fwd.size(); ++i) fwd[i] = i * 80;   // 80 float elements apart = 320 B, run 64 B -> gap 256 B
    const auto f = IndexSketch::of(fwd.data(), fwd.size());
    CHECK(f.random_fraction(4, 64, 512) == 0.0);
    CHECK(f.random_fraction(4, 64, 128) == 1.0);
    std::vector<std::uint64_t> bwd(fwd.rbegin(), fwd.rend());
    CHECK(IndexSketch::of(bwd.data(), bwd.size()).random_fraction(4, 64, 1 << 20) == 1.0);
}

TEST_CASE("index sketch: measured weights give partial credit to short forward gaps", "[sketch]") {
    logds::AGREE::hw::SeqWeights sw; sw.n = 3; sw.gap = {0, 64, 256}; sw.w = {0.0, 0.2, 0.6};
    CHECK(sw(0) == 0.0); CHECK(sw(64) == 0.2); CHECK(sw(32) == 0.1);                          // linear from gap 0 to the next point
    CHECK(sw(128) > 0.39); CHECK(sw(128) < 0.41);                                              // log2-linear: halfway in log2 between 64 and 256 -> 0.4
    CHECK(sw(256) == 0.6); CHECK(sw(257) == 1.0); CHECK(sw(-1) == 1.0);                        // past the measured range / backward: a full random start
    std::vector<std::uint64_t> fwd(5000); for (std::size_t i = 0; i < fwd.size(); ++i) fwd[i] = i * 32;   // 128 B steps, run 64 B -> gap 64 B
    const auto f = IndexSketch::of(fwd.data(), fwd.size());
    logds::AGREE::hw::SeqWeightsBySpan bs; bs.n = 2; bs.span = {1024.0, 1048576.0}; bs.curve[0].n = 2; bs.curve[0].gap = {0, 1 << 20}; bs.curve[0].w = {1.0, 1.0}; bs.curve[1] = sw;   // resident array: no advantage, weight 1
    CHECK(f.random_fraction(4, 64, bs, 512) == 1.0);                                           // below the first span: that curve
    CHECK(f.random_fraction(4, 64, bs, 1048576) > 0.199); CHECK(f.random_fraction(4, 64, bs, 1048576) < 0.201);
    const double mid = f.random_fraction(4, 64, bs, 32768);                                    // half way (log2) between the spans: halfway between 1.0 and 0.2
    CHECK(mid > 0.59); CHECK(mid < 0.61);
}

TEST_CASE("index sketch: page fraction and row-length skew", "[sketch]") {
    using logds::AGREE::hw::RowLengthSketch;
    std::vector<std::uint32_t> seq(4000); std::iota(seq.begin(), seq.end(), 0u);
    const auto a = IndexSketch::of(seq.data(), seq.size());
    CHECK(a.page_fraction(4, 4096) == 0.0);                                                    // 4 B steps never cross a page
    CHECK(a.page_fraction(8192, 4096) == 1.0);                                                 // 8 KiB rows always do
    std::vector<std::uint32_t> uni(1001); for (std::size_t i = 0; i < uni.size(); ++i) uni[i] = static_cast<std::uint32_t>(i * 7);
    const auto u = RowLengthSketch::of(uni.data(), 1000);
    CHECK(u.mean == 7.0); CHECK(u.cv() == 0.0); CHECK(u.skew() == 1.0);                        // equal rows: no skew
    std::vector<std::uint32_t> sk(1001); sk[0] = 0; for (std::size_t i = 0; i < 1000; ++i) sk[i + 1] = sk[i] + (i % 10 == 0 ? 91u : 1u);   // one row in ten is 91 long, the rest 1
    const auto k = RowLengthSketch::of(sk.data(), 1000);
    CHECK(k.max == 91.0); CHECK(k.mean > 9.9); CHECK(k.mean < 10.1); CHECK(k.cv() > 2.69); CHECK(k.cv() < 2.71);   // mean 10, std 27 -> cv 2.7
    CHECK(RowLengthSketch::of(sk.data(), 0).cv() == 0.0);
}

#include "logds/AGREE/hw/join_sketch.hpp"
TEST_CASE("join sketch: entry-sampled flops are exact on a full sample and robust to a heavy A row", "[sketch]") {
    using logds::AGREE::hw::JoinSketch;
    std::vector<std::uint32_t> arp{0, 2, 4, 6}, acol{0, 1, 1, 2, 0, 2}, brp{0, 3, 4, 10};       // B row lengths 3, 1, 6
    const auto j = JoinSketch::of(arp.data(), 3, acol.data(), brp.data());
    CHECK(j.nnz_a == 6); CHECK(j.flops() == 3 + 1 + 1 + 6 + 3 + 6); CHECK(j.flops_rows() == 20.0);   // per-row flops 4, 7, 9 -> every row sampled: both estimators exact
    CHECK(j.nnz_c_upper(5) == 4 + 5 + 5);                                                          // worst case per row min(f_i, N)
    const std::size_t M = 4000; std::vector<std::uint32_t> hp(M + 1, 0), hc; std::vector<std::uint32_t> bp(11, 0); for (std::size_t i = 0; i < 10; ++i) bp[i + 1] = bp[i] + 2;     // B: 10 rows of length 2
    for (std::size_t i = 0; i < M; ++i) { const std::size_t len = i == 7 ? 2000 : 1; for (std::size_t q = 0; q < len; ++q) hc.push_back(static_cast<std::uint32_t>(q % 10)); hp[i + 1] = hp[i] + static_cast<std::uint32_t>(len); }
    const auto h = JoinSketch::of(hp.data(), M, hc.data(), bp.data());                              // row 7 holds half of the entries and is not on the row stride
    CHECK(h.flops() == 2.0 * static_cast<double>(h.nnz_a)); CHECK(h.flops_rows() < 0.7 * h.flops()); CHECK(h.flops_rows() > 0.6 * h.flops());   // the entry estimator is exact here; the row sample misses the heavy row (1/3 of the entries): 2/3 of the flops
}
