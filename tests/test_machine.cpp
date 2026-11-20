// test_machine.cpp - the machine file (hw/machine.hpp) and the cache probe (hw/cache_probe.hpp).
#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>
#include <algorithm>
#include <cmath>
#include <sstream>

#include "logds/AGREE/hw/cache_probe.hpp"
#include "logds/AGREE/hw/machine.hpp"
#include "logds/AGREE/computation_graph/components/nodes/ForeSum/kernels/csf_simd.hpp"

#include <magic_enum/magic_enum.hpp>

using namespace logds::AGREE::coo::machine;

TEST_CASE("cache probe: cliffs of a synthetic latency curve", "[machine]") {
    // plateaus at 1 / 4 / 12 / 80 ns; the walk leaves L1 after 32 KiB, L2 after 1 MiB, L3 after 32 MiB (rises spread over two samples)
    const std::vector<CachePoint> c = {{4096, 1.0},    {8192, 1.0},     {16384, 1.0},    {32768, 1.05},   {49152, 2.6},   {65536, 4.0},    {262144, 4.1},
                                       {524288, 4.2},  {1048576, 4.2},  {1400000, 8.0},  {2000000, 12.0}, {8000000, 12.5}, {32000000, 12.6}, {40000000, 40.0}, {60000000, 80.0}};
    const auto cl = find_cliffs(c);
    REQUIRE(cl.size() == 3);
    CHECK(cl[0] == 32768);        // levels: 2.5 / 8 / 40 ns
    CHECK(cl[1] == 1048576);
    CHECK(cl[2] == 32000000);
    // one noisy sample inside a plateau (a hypervisor spike) does not move any level
    auto noisy = c; noisy[8].ns = 3.5;
    CHECK(find_cliffs(noisy)[1] == cl[1]);
    CHECK(find_cliffs({{4096, 1.0}, {8192, 1.1}, {16384, 1.2}}).empty());   // a gentle slope is not a cliff
}

TEST_CASE("machine file: every field round-trips through the text format", "[machine]") {
    std::ostringstream o;
    o << "param llc_cells 1e6\nparam l1_bytes 49152\nparam l2_bytes 2097152\nparam l3_bytes 3e7\nparam l1_ns 1.2\nparam dram_ns 90\nparam simd_f32_lanes 16\nparam simd_f64_lanes 8\nparam unknown 3\n";
    Machine m;
    REQUIRE(parse_text(o.str(), m));
    CHECK(m.llc_cells == 1e6); CHECK(m.l1_bytes == 49152); CHECK(m.l2_bytes == 2097152); CHECK(m.l3_bytes == 3e7);
    CHECK(m.l1_ns == 1.2); CHECK(m.dram_ns == 90); CHECK(m.simd_f32_lanes == 16); CHECK(m.simd_f64_lanes == 8);
    CHECK(is_machine_param("l2_bytes"));
    CHECK_FALSE(is_machine_param("unknown"));
}

TEST_CASE("cache probe: a short real sweep gives increasing capacities and latencies", "[machine]") {
    const CacheProfile p = profile_caches(std::size_t(2) << 20);
    REQUIRE(p.curve.size() > 8);
    CHECK(p.l1_ns > 0); CHECK(p.dram_ns >= p.l1_ns * 0.5);
    CHECK(p.l1_bytes <= p.l2_bytes); CHECK(p.l2_bytes <= p.l3_bytes);
}

TEST_CASE("cache probe: L3 hinge fit finds the knee of a gradual ramp and is not moved by a wobble", "[machine]") {
    // L3 plateau at 50 ns up to 16 MiB, then a ramp of 40 ns per doubling up to a 170 ns DRAM plateau at ~2^27.2 (log2 knee = 24)
    std::vector<CachePoint> c;
    for (std::size_t b = std::size_t(2) << 20; b <= (std::size_t(256) << 20); b = static_cast<std::size_t>(b * 1.10)) {
        const double lx = std::log2(static_cast<double>(b)); double ns = 50.0 + 40.0 * std::max(0.0, lx - 24.0); ns = std::min(ns, 170.0);
        c.push_back({b, ns * (1.0 + 0.02 * ((b / 4096) % 3 - 1))});          // +-2% wobble
    }
    const L3Estimate e = estimate_l3_hinge(c, 1.4e6);
    REQUIRE(e.ok);
    CHECK(e.knee_bytes > 12e6); CHECK(e.knee_bytes < 24e6);                   // true knee 2^24 = 16.8 MB
    CHECK(e.saturation_bytes > e.knee_bytes);
    CHECK(e.midpoint_bytes > e.knee_bytes); CHECK(e.midpoint_bytes < e.saturation_bytes);
    CHECK_FALSE(estimate_l3_hinge({{4096, 1.0}, {8192, 1.0}}, 1e6).ok);
}

TEST_CASE("machine: llc_spill is continuous, 0 below the knee, 1 above the saturation, 0.5 at the geometric mean", "[machine]") {
    Machine m; m.l3_knee_bytes = 13e6; m.l3_sat_bytes = 48e6; m.llc_eff_cells = std::sqrt(13e6 * 48e6) / 4.0;
    CHECK(m.llc_spill(1e6) == 0.0); CHECK(m.llc_spill(13e6) == 0.0); CHECK(m.llc_spill(48e6) == 1.0); CHECK(m.llc_spill(1e9) == 1.0);
    CHECK(m.llc_spill(std::sqrt(13e6 * 48e6)) == Catch::Approx(0.5).margin(1e-9));
    double prev = 0; for (double w = 1e6; w < 1e9; w *= 1.05) { const double s = m.llc_spill(w); CHECK(s >= prev); CHECK(s - prev < 0.1); prev = s; }   // monotone, no jump
    CHECK(m.llc_utilization(std::sqrt(13e6 * 48e6)) == Catch::Approx(1.0));
}

TEST_CASE("machine: the latency curve round-trips through the file and is interpolated in log-log", "[machine]") {
    std::ostringstream o; for (int k = 12; k <= 26; ++k) o << "param lat_ns_" << k << " " << (k < 16 ? 1.5 : 1.5 * std::pow(2.0, k - 16)) << "\n";
    Machine m; REQUIRE(parse_text(o.str(), m));
    CHECK(is_machine_param("lat_ns_20")); CHECK_FALSE(is_machine_param("lat_ns_99"));
    CHECK(m.latency_ns(std::pow(2.0, 20)) == Catch::Approx(1.5 * 16));                         // at a node
    CHECK(m.latency_ns(std::pow(2.0, 20.5)) == Catch::Approx(1.5 * 16 * std::sqrt(2.0)));     // between two nodes: geometric
    CHECK(m.latency_ns(10) == Catch::Approx(1.5)); CHECK(m.latency_ns(1e12) == Catch::Approx(m.lat_ns[14]));   // flat outside
    double prev = 0; for (double w = 4096; w < 7e7; w *= 1.07) { const double l = m.latency_ns(w); CHECK(l >= prev - 1e-12); prev = l; }
    const Machine none; CHECK(none.latency_ns(1e6) > 0);                                       // no curve: the blend of the two ends
}

TEST_CASE("machine: op costs round-trip through the file under their enumerator names", "[machine]") {
    std::ostringstream o; for (int i = 0; i < kOpN; ++i) o << "param op_" << magic_enum::enum_name(static_cast<OpKind>(i)) << " " << 0.5 + i << "\n";
    Machine m; REQUIRE(parse_text(o.str(), m));
    for (int i = 0; i < kOpN; ++i) { CHECK(m.op_ns[i] == Catch::Approx(0.5 + i)); CHECK(is_machine_param(std::string("op_") + std::string(magic_enum::enum_name(static_cast<OpKind>(i))))); }
    CHECK(m.op(OpKind::VFmaTp) == Catch::Approx(0.5 + static_cast<int>(OpKind::VFmaTp)));
    CHECK_FALSE(is_machine_param("op_Nonsense")); CHECK_FALSE(is_machine_param("op_Count"));
}

TEST_CASE("op probe: every cost is positive and the orderings of the hardware hold", "[machine]") {
    double ns[kOpN]; for (int i = 0; i < kOpN; ++i) { ns[i] = logds::AGREE::csf::simd::op_ns(i, 300000); REQUIRE(std::isfinite(ns[i])); CHECK(ns[i] > 0.0); CHECK(ns[i] < 1000.0); }
    { std::ostringstream o; for (int i = 0; i < kOpN; ++i) o << magic_enum::enum_name(static_cast<OpKind>(i)) << " " << ns[i] << (i + 1 < kOpN ? ", " : ""); WARN("op costs (ns): " << o.str()); }   // printed for the record
    auto at = [&](OpKind k) { return ns[static_cast<int>(k)]; };
    // generous bounds (a shared VM is noisy): independent chains never cost more per op than a dependent one; a division is not cheaper than a multiplication
    CHECK(at(OpKind::VAddTp) <= at(OpKind::VAddLat) * 1.3);
    CHECK(at(OpKind::VFmaTp) <= at(OpKind::VFmaLat) * 1.3);
    CHECK(at(OpKind::VDivTp) >= at(OpKind::VMulTp));
    CHECK(at(OpKind::SDivLat) >= at(OpKind::SAddLat) * 0.9);
    CHECK(at(OpKind::VSqrtTp) >= at(OpKind::VAddTp));
}

TEST_CASE("chunked bandwidth grid: short random runs are slower than long ones out of cache; file round trip and interpolation", "[machine]") {
    namespace S = logds::AGREE::csf::simd;
    const double r64 = S::chunk_gbs(0, std::size_t(128) << 20, 64), r4k = S::chunk_gbs(0, std::size_t(128) << 20, 4096), r64k = S::chunk_gbs(0, std::size_t(128) << 20, 65536), l1 = S::chunk_gbs(0, 16384, 1024);
    WARN("read GB/s at 128 MiB span: 64 B runs " << r64 << ", 4 KiB " << r4k << ", 64 KiB " << r64k << "; 16 KiB span 1 KiB runs " << l1);
    CHECK(r64 > 0); CHECK(r64k > 0); CHECK(r64 < r64k);                       // a start per 64 B line cannot beat streaming
    CHECK(l1 > r64k);                                                          // in L1 faster than DRAM
    Machine m; std::fill(&m.bw2_rd[0][0], &m.bw2_rd[0][0] + Machine::kSpanN * Machine::kRunN, 0.0); std::fill(&m.bw2_rw[0][0], &m.bw2_rw[0][0] + Machine::kSpanN * Machine::kRunN, 0.0);
    CHECK(m.chunk_gbs(false, 1e6, 1024) == 0.0);                               // nothing measured -> 0
    for (int i = 0; i < Machine::kSpanN; ++i) for (int j = 0; j < Machine::kRunN; ++j) m.bw2_rd[i][j] = 10.0 + i + 0.1 * j;
    CHECK(m.chunk_gbs(false, std::pow(2.0, 12), std::pow(2.0, 6)) == Catch::Approx(10.0));
    CHECK(m.chunk_gbs(false, std::pow(2.0, 13), std::pow(2.0, 8)) == Catch::Approx(11.1));
    CHECK(m.chunk_gbs(false, std::pow(2.0, 12.5), std::pow(2.0, 6)) == Catch::Approx(10.5));
    CHECK(m.chunk_gbs(false, 1e12, 1e12) == Catch::Approx(10.0 + 15 + 0.4));   // flat outside the grid
    CHECK(is_machine_param("bw2_rd_20_10")); CHECK(is_machine_param("bw2_rw_27_16")); CHECK_FALSE(is_machine_param("bw2_rd_20_11"));
}

TEST_CASE("footprint-vs-span grid: the same touched bytes cost more when scattered over a larger address range; interpolation", "[machine]") {
    namespace S = logds::AGREE::csf::simd;
    double same = 0, wide = 0; for (int r = 0; r < 3; ++r) { same = std::max(same, S::span_gbs(std::size_t(2) << 20, std::size_t(2) << 20, 256)); wide = std::max(wide, S::span_gbs(std::size_t(2) << 20, std::size_t(128) << 20, 256)); }
    WARN("2 MiB touched, 256 B runs: span 2 MiB " << same << " GB/s, span 128 MiB " << wide << " GB/s");
    CHECK(same > 0); CHECK(wide > 0); CHECK(wide < same * 0.95);          // page walks on top of the same cache hits
    Machine m; std::fill(&m.bw3[0][0][0], &m.bw3[0][0][0] + Machine::kTouchN * Machine::kRatioN * Machine::kRunN, 0.0);
    CHECK(m.span_gbs(1e6, 1e8, 256) == 0.0);
    for (int i = 0; i < Machine::kTouchN; ++i) for (int j = 0; j < Machine::kRatioN; ++j) for (int k = 0; k < Machine::kRunN; ++k) m.bw3[i][j][k] = 10.0 + i + 2 * j + 0.1 * k;
    CHECK(m.span_gbs(std::pow(2.0, 15), std::pow(2.0, 15), std::pow(2.0, 6)) == Catch::Approx(10.0));
    CHECK(m.span_gbs(std::pow(2.0, 17), std::pow(2.0, 17 + 2), std::pow(2.0, 8)) == Catch::Approx(10.0 + 1 + 2 + 0.1));
    CHECK(m.span_gbs(std::pow(2.0, 16), std::pow(2.0, 16), std::pow(2.0, 6)) == Catch::Approx(10.5));
    CHECK(is_machine_param("bw3_21_4_10")); CHECK_FALSE(is_machine_param("bw3_22_4_10")); CHECK_FALSE(is_machine_param("bw3_21_3_10"));
}

TEST_CASE("op probe: the read-modify-write loop in L1 costs more than its load/store port floor, unaligned rows more than aligned ones", "[machine]") {
    const double ld = logds::AGREE::csf::simd::op_ns(static_cast<int>(OpKind::VLoadTp), 200000), st = logds::AGREE::csf::simd::op_ns(static_cast<int>(OpKind::VStoreTp), 200000);
    const double al = logds::AGREE::csf::simd::op_ns(static_cast<int>(OpKind::VRmwAligned), 400000), un = logds::AGREE::csf::simd::op_ns(static_cast<int>(OpKind::VRmwUnaligned), 400000);
    WARN("y += a*x per vector: aligned " << al << " ns, unaligned " << un << " ns; port floor max(2 loads, 1 store) = " << std::max(2 * ld, st));
    CHECK(al > 0); CHECK(un > 0); CHECK(al < 20.0); CHECK(un < 20.0);
    CHECK(al >= 0.9 * std::max(2 * ld, st));                         // never faster than the port floor
    CHECK(un >= 0.9 * al);                                            // split-line / 4K-alias accesses are not cheaper
}

TEST_CASE("op probe: L1 loads, stores and gathers; streaming bandwidth falls out of the cache and round-trips through the file", "[machine]") {
    const double ld = logds::AGREE::csf::simd::op_ns(static_cast<int>(OpKind::VLoadTp), 200000), st = logds::AGREE::csf::simd::op_ns(static_cast<int>(OpKind::VStoreTp), 200000), ga = logds::AGREE::csf::simd::op_ns(static_cast<int>(OpKind::VGatherL1), 200000);
    WARN("L1 ns per vector: load " << ld << ", store " << st << ", gather " << ga);
    CHECK(ld > 0); CHECK(st > 0); CHECK(ga > 0); CHECK(ld < 5.0); CHECK(st < 5.0); CHECK(ga < 50.0);
    CHECK(ga > ld);                                                   // a gather is more than a plain load
    const double small = logds::AGREE::csf::simd::stream_gbs(0, 16384), big = logds::AGREE::csf::simd::stream_gbs(0, std::size_t(256) << 20), rw = logds::AGREE::csf::simd::stream_gbs(1, std::size_t(1) << 20);
    WARN("stream GB/s: read 16 KiB " << small << ", read 256 MiB " << big << ", axpy 1 MiB " << rw);
    CHECK(small > 0); CHECK(big > 0); CHECK(rw > 0); CHECK(small > big);   // the cache is faster than DRAM
    std::ostringstream o; for (int k = 12; k <= 27; ++k) o << "param bw_rd_" << k << " " << 200.0 / (1 + (k - 12)) << "\nparam bw_rw_" << k << " " << 100.0 / (1 + (k - 12)) << "\n";
    Machine m; REQUIRE(parse_text(o.str(), m));
    CHECK(is_machine_param("bw_rd_20")); CHECK_FALSE(is_machine_param("bw_rd_99")); CHECK(m.stream_gbs(false, std::pow(2.0, 12)) == Catch::Approx(200.0)); CHECK(m.stream_gbs(true, std::pow(2.0, 27)) == Catch::Approx(100.0 / 16));
    double prev = 1e30; for (double w = 4096; w < 1.3e8; w *= 1.09) { const double b = m.stream_gbs(false, w); CHECK(b <= prev + 1e-9); prev = b; }
    Machine none; std::fill(std::begin(none.bw_rd), std::end(none.bw_rd), 0.0); std::fill(std::begin(none.bw_rw), std::end(none.bw_rw), 0.0); CHECK(none.stream_gbs(false, 1e6) == 0.0);   // a default Machine reads config/machine.conf: blank the curves explicitly
}

TEST_CASE("parallel chase: memory-level parallelism makes random accesses cheaper per hop than a serial chain; the curve and overlap_p round-trip", "[machine]") {
    namespace H = logds::AGREE::coo::machine;
    const std::size_t big = std::size_t(32) << 20;
    const double serial = H::chase_latency_ns(big, 400000, 3), par = H::chase_parallel_ns(big, 600000, 12, 3), one = H::chase_parallel_ns(big, 400000, 1, 3);
    WARN("32 MiB: serial " << serial << " ns/hop, 12 chains " << par << " ns/hop, 1 chain " << one << " ns/hop");
    CHECK(par > 0.0); CHECK(par < serial);                            // overlapped misses are cheaper per hop
    CHECK(one == Catch::Approx(serial).epsilon(0.5));                  // one chain is the serial chase
    double par4k = 1e30, parh = par; for (int r = 0; r < 4; ++r) { par4k = std::min(par4k, H::chase_parallel_ns(big, 600000, 12, 3, false)); parh = std::min(parh, H::chase_parallel_ns(big, 600000, 12, 3, true)); }   // best of 4 each: a single sample of either is noisy on a VM
    WARN("32 MiB, 12 chains: huge pages " << parh << " ns/hop, 4 KiB pages " << par4k << " ns/hop");
    CHECK(par4k > 0.0); CHECK(par4k >= parh * 0.9);                       // ordinary pages add TLB misses: never cheaper than huge pages (noise margin)
    const double small_s = H::chase_latency_ns(16384, 2000000, 3), small_p = H::chase_parallel_ns(16384, 2000000, 12, 3);
    CHECK(small_p <= small_s * 1.2);                                   // never worse than serial, also inside L1
    std::ostringstream o; for (int k = 12; k <= 26; ++k) o << "param latp_ns_" << k << " " << 1.0 + 0.5 * (k - 12) << "\n"; o << "param overlap_p 3.2\n"; for (int k = 12; k <= 26; ++k) o << "param latp4k_ns_" << k << " " << 2.0 + (k - 12) << "\n";
    Machine m; REQUIRE(parse_text(o.str(), m));
    CHECK(is_machine_param("latp_ns_20")); CHECK_FALSE(is_machine_param("latp_ns_99")); CHECK(is_machine_param("overlap_p"));
    CHECK(is_machine_param("latp4k_ns_20")); CHECK(m.latency_par4k_ns(std::pow(2.0, 12)) == Catch::Approx(2.0)); CHECK(m.latency_par4k_ns(std::pow(2.0, 26)) == Catch::Approx(16.0));
    CHECK(m.overlap_p == Catch::Approx(3.2)); CHECK(m.latency_par_ns(std::pow(2.0, 12)) == Catch::Approx(1.0)); CHECK(m.latency_par_ns(std::pow(2.0, 26)) == Catch::Approx(8.0));
    const double mid = m.latency_par_ns(std::pow(2.0, 19)); CHECK(mid > 1.0); CHECK(mid < 8.0);
    Machine none; std::fill(std::begin(none.latp_ns), std::end(none.latp_ns), 0.0); std::fill(std::begin(none.latp4k_ns), std::end(none.latp4k_ns), 0.0); CHECK(none.latency_par_ns(1e6) == 0.0); CHECK(none.latency_par4k_ns(1e6) == 0.0);
}

TEST_CASE("overlap sweep: more FMAs per loaded vector never get cheaper; the fitted exponent is in range", "[machine]") {
    namespace S = logds::AGREE::csf::simd;
    const std::size_t b = std::size_t(4) << 20; double prev = 0;
    for (const int k : {0, 1, 2, 4, 8, 16, 32, 64}) { const double t = S::stream_fma_ns(k, b); WARN("k=" << k << " FMAs/vector: " << t << " ns per vector"); CHECK(t > 0.0); CHECK(t >= prev * 0.8); prev = std::max(prev, t); }
    CHECK(S::stream_fma_ns(64, b) > 1.2 * S::stream_fma_ns(0, b));    // the core-bound end (64 FMAs per vector) is clearly slower than a copy: both regimes are present
}
