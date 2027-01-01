// probe_kernel_cost.cpp - times ONE case of a SIMD kernel (one process per timed case; run it pinned: taskset -c 0) and prints a CSV line:
//   kernel,params...,ns_per_call,useful_flops,working_set_bytes
// usage: probe_kernel_cost dot_rows <nnz> <n> <rows>          cells each dotting an A row with a random B row of length n (A, B: `rows` x n)
//        probe_kernel_cost csc <nrows> <row_nnz> <N> <grows>   output rows, each the sum of row_nnz scaled rows (length N) of G (`grows` rows) gathered through grow[]
//        probe_kernel_cost profile x x x                        prints the machine.conf lines of the op costs and the streaming-bandwidth curves (median of 5 runs each; run pinned), to append to config/machine.conf
//        optional last argument for dot_rows: 1 = the A row offsets are random too (default: A sequential, B random); for csc: 1 = src[] is a random permutation (default src[e] = e)
//        probe_kernel_cost axpy <R> <N> <C>                    l1_workspace with one batch of R entries: W[ccol] += val * G[grow] over rows of length N (C distinct rows)
//        probe_kernel_cost dot_blocked <nnz> <n> <rows> <share>  dot_rows_blocked: runs of `share` consecutive cells share the A row (share 1: no run, the one-cell path; >= 4: the four-cell path), B rows random
//        probe_kernel_cost dot_cells <nnz> <n> <W> [1]        dot_cells_vec: A, B are n x W (contraction-major): cell e is column offA[e] / offB[e] < W, strides sA = sB = W; optional 1: A columns random too (default sequential)
//        probe_kernel_cost star_bwd <m> <S> <B> <ny>           star_bwd_rs: out[s,b,:] = g[s] * prod_j r_j[s,b] * v[:] (m row-sum arrays [S*B])
//        probe_kernel_cost chain_tile <A> <B> <C> <D> [zero%]  chain_tile: Y = (X W1) W2 in register tiles of 4 rows; zero%: share of X entries that are 0 (the zero-skip)
//        probe_kernel_cost outer <nA> <nB> x                   outer_rows: out[i*nB + j] = a[i] * b[j]
// `array <name> <bytes>` lines on stderr give the REAL allocated size of every array of the case (the check of the footprints derived from the source).
// The time is the minimum of 9 calls after 2 warm-up calls (the data stay in whatever cache level they fit). Compared with the model in python/.../kernel_descriptors/validate_costs.py.
#include "../../python/logds/AGREE/train_models/cost_model/kernel_descriptors/machine_sim/portable/probe_image.h"
#include "logds/AGREE/utilities/aligned.hpp"
#include "logds/AGREE/computation_graph/operands/intermediate/float_buf.hpp"
#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <atomic>
#include <thread>
#include <pthread.h>
#include <sched.h>
#include <string>
#include <vector>
#include <new>
#include <sys/mman.h>
#include <hwy/highway.h>
#include <hwy/targets.h>

#include "logds/AGREE/computation_graph/components/nodes/ForeSum/kernels/csf_simd.hpp"
#include "logds/AGREE/hw/machine.hpp"
#include "logds/AGREE/hw/cache_probe.hpp"
#include "logds/AGREE/hw/fingerprint.hpp"
#include <magic_enum/magic_enum.hpp>
#include "logds/AGREE/hw/index_sketch.hpp"
#include "logds/AGREE/computation_graph/components/nodes/ForeSum/kernels/sddmm/sddmm_simd.hpp"
#include "logds/AGREE/computation_graph/components/nodes/ForeSum/kernels/dense/dense_fused_simd.hpp"
#include "logds/AGREE/computation_graph/components/nodes/ForeSum/kernels/tspmm/tspmm_simd.hpp"
#include "logds/AGREE/computation_graph/components/nodes/ForeSum/kernels/outer/outer_simd.hpp"

using Clock = std::chrono::steady_clock;
// the locality sketch of every index array of the case, measured on the REAL arrays this process times (stderr, one line each): `sketch <name> <n> <min> <max> <pairs> <delta...>`.
// `--sketch-only` as the LAST argument skips the timing (the data recipe is seeded, so the arrays are the ones of the timed runs).
template <class T> static void emit_rowlen(const char* name, const T* ptr, std::size_t nrows) {
    const auto s = logds::AGREE::hw::RowLengthSketch::of(ptr, nrows);
    std::fprintf(stderr, "rowlen %s %zu %zu %.17g %.17g %.17g\n", name, s.rows, s.np, s.mean, s.std, s.max);
}
static void emit_array(const char* name, std::size_t bytes) { std::fprintf(stderr, "array %s %zu\n", name, bytes); }
static bool g_sketch_only = false;
// share of the aligned blocks of `w` consecutive entries whose entries are all equal: the frequency of a guard of the form `p[e+1] == p[e] && ...` (DotRowsBlocked's shared-A path)
template <class T> static void emit_blockeq(const char* name, const T* p, std::size_t n, std::size_t w) {
    std::size_t eq = 0, blocks = n / w; for (std::size_t b = 0; b < blocks; ++b) { bool same = true; for (std::size_t q = 1; q < w; ++q) same = same && p[b * w + q] == p[b * w]; eq += same; }
    std::fprintf(stderr, "blockeq %s %zu %.6f\n", name, w, blocks ? double(eq) / double(blocks) : 0.0); }
template <class T> static void emit_sketch(const char* name, const T* p, std::size_t n) {
    const auto s = logds::AGREE::hw::IndexSketch::of(p, n);
    std::fprintf(stderr, "sketch %s %zu %lld %lld %zu", name, s.n, static_cast<long long>(s.min), static_cast<long long>(s.max), s.np);
    for (std::size_t i = 0; i < s.np; ++i) std::fprintf(stderr, " %lld", static_cast<long long>(s.delta[i]));
    std::fprintf(stderr, "\n");
}
// PROBE_HUGE=1: allocate the big arrays 2 MiB aligned with MADV_HUGEPAGE (like the hardware probes do) instead of the default allocator; to test whether the gap between the probes and the kernels is TLB misses.
template <class T> struct HugeAlloc {
    using value_type = T; HugeAlloc() = default; template <class U> HugeAlloc(const HugeAlloc<U>&) {}
    T* allocate(std::size_t n) { static const bool huge = std::getenv("PROBE_HUGE") != nullptr; if (!(huge || logds::AGREE::detail::hugepages_enabled()) || n * sizeof(T) < (std::size_t(1) << 20)) return logds::AGREE::AlignedAllocator<T>().allocate(n);   // as the library's tensors (float_buf, aligned.hpp): 64-byte aligned; index arrays and scratch are plain std::vector there and here
        void* p = nullptr; const std::size_t sz = ((n * sizeof(T) + (std::size_t(2) << 20) - 1) / (std::size_t(2) << 20)) * (std::size_t(2) << 20); if (posix_memalign(&p, std::size_t(2) << 20, sz) != 0) throw std::bad_alloc(); madvise(p, sz, MADV_HUGEPAGE); return static_cast<T*>(p); }
    void deallocate(T* p, std::size_t) { std::free(p); }
    template <class U> bool operator==(const HugeAlloc<U>&) const { return true; } template <class U> bool operator!=(const HugeAlloc<U>&) const { return false; }
};
template <class F> static double min_ns(F f) {
    if (const char* c = std::getenv("LOGDS_PROBE_CALLS")) { for (int i = 0, n = std::atoi(c); i < n; ++i) f(); return 0.0; }       // trace mode (callgrind / DynamoRIO): exactly N calls, no timing
    // the timing protocol is defined by the simulated machine (machine_sim/hw.py, ProbeProtocol), which passes it here; the defaults are the same, for runs by hand
    const auto knob = [](const char* name, double v) { const char* c = std::getenv(name); return c ? std::atof(c) : v; };
    const int warmup = int(knob("LOGDS_PROBE_WARMUP", 2)), trials = std::max(1, int(knob("LOGDS_PROBE_TRIALS", 9))); const double trial_ns = knob("LOGDS_PROBE_MIN_TRIAL_NS", 2e6);
    for (int i = 0; i < warmup; ++i) f();
    // a trial must last >= 2 ms (hypervisor / timer jitter dominates below ~50 us): short calls are repeated k times inside one trial and the trial is divided by k
    const auto c0 = Clock::now(); f(); const double one = std::max(1.0, std::chrono::duration<double, std::nano>(Clock::now() - c0).count());
    const int k = int(std::clamp(trial_ns / one, 1.0, 4096.0)); double best = 1e30;
    for (int i = 0; i < trials; ++i) { const auto t0 = Clock::now(); for (int j = 0; j < k; ++j) f(); const auto t1 = Clock::now(); best = std::min(best, std::chrono::duration<double, std::nano>(t1 - t0).count() / k); }
    return best;
}
static std::vector<float, HugeAlloc<float>> rnd(std::size_t n, std::mt19937& g) { std::vector<float, HugeAlloc<float>> v(n); std::uniform_real_distribution<float> u(-1.f, 1.f); for (auto& x : v) x = u(g); return v; }

int main(int argc, char** argv) {
    if (logds_probe_image()) return 0;
    if (argc < 5) { std::fprintf(stderr, "usage: see the header of probe_kernel_cost.cpp\n"); return 2; }
    if (std::getenv("LOGDS_PROBE_NO_AVX512"))      // trace protocol (as probes.cpp): valgrind emulates AVX2 at most, and the timed run must dispatch to the same target as the traced one
        hwy::SetSupportedTargetsForTest(hwy::SupportedTargets() & ~static_cast<int64_t>(HWY_AVX3 | HWY_AVX3_DL | HWY_AVX3_ZEN4 | HWY_AVX3_SPR));
    const std::string k = argv[1]; std::mt19937 g(7); g_sketch_only = std::string(argv[argc - 1]) == "--sketch-only";
    if (k == "profile_lat_ext") {  // the 12-chain latency curve beyond the 64 MiB end of the profile: spans 2^27..2^29 on 4 KiB pages (and huge pages), with the machine's own chain count; argv[2] = chains
        const int chains = argc > 2 ? int(std::atoi(argv[2])) : 12;
        for (int lg = 27; lg <= 29; ++lg) { const std::size_t b = std::size_t(1) << lg; std::printf("param latp4k_ns_%d %.6g\nparam latp_ns_%d %.6g\n", lg, logds::AGREE::coo::machine::chase_parallel_ns(b, 600000, chains, 3, false), lg, logds::AGREE::coo::machine::chase_parallel_ns(b, 600000, chains, 3, true)); }
        return 0;
    }
    if (k == "fingerprint") {      // probe_kernel_cost fingerprint x x x [--write <file>] [--pending <stages>]: print the hardware fingerprint and the status against the stored one (exit 0 match, 2 no fingerprint, 3 hardware differs, 4 conditions drifted, 5 stages pending); --write stores THIS machine as the profiled one
        namespace M = logds::AGREE::coo::machine; const auto fp = M::hardware_fingerprint(); const std::string path = M::fingerprint_path(M::config_path());
        std::string wr, pend; for (int i = 1; i + 1 < argc; ++i) { if (std::string(argv[i]) == "--write") wr = argv[i + 1]; if (std::string(argv[i]) == "--pending") pend = argv[i + 1]; }
        std::printf("hard %llu\ncpu_hash %llu\npage %ld\nline %ld\nl1d %ld\nl2 %ld\nl3 %ld\nncpu %ld\nthp %d\ncpu_desc %s\n", (unsigned long long)fp.hard, (unsigned long long)fp.cpu_hash, fp.page, fp.line, fp.l1d, fp.l2, fp.l3, fp.ncpu, fp.thp, fp.cpu_desc.c_str());
        if (!wr.empty()) { const auto r = M::sample_soft_range(); std::printf("wrote %s: %d  clock %.4f..%.4f ns/FMA  dram %.1f..%.1f ns\n", wr.c_str(), int(M::write_fingerprint(wr, fp, r, pend)), r.clock_lo, r.clock_hi, r.dram_lo, r.dram_hi); return 0; }
        std::string why; const auto st = M::check_fingerprint(path, &why); std::printf("status %s\nwhy %s\n", std::string(magic_enum::enum_name(st)).c_str(), why.c_str());
        return st == M::MachineStatus::Match ? 0 : st == M::MachineStatus::NoFingerprint ? 2 : st == M::MachineStatus::HardMismatch ? 3 : st == M::MachineStatus::SoftDrift ? 4 : 5;
    }
    if (k == "clock_ref") {        // the core's current speed state, in the profile's own unit: ns per vector FMA (op_VFmaTp, 8 independent chains), median of 5 x ~3 ms. The VM alternates between two clock states (~1.3x apart, switching within seconds); L1 / L2-resident timings scale with it exactly, so every timed case is bracketed by this reference and rescaled to the state the profile was measured in
        namespace S = logds::AGREE::csf::simd; std::vector<double> v; for (int r = 0; r < 5; ++r) v.push_back(S::op_ns(4, 2'000'000)); std::sort(v.begin(), v.end()); std::printf("clock_ref %.6g\n", v[2]); return 0;
    }
    if (k == "profile_red") {      // ReduceSum cost of this machine: throughput (independent reductions, the vadd baseline subtracted) and latency (dependent chain); median of 5
        namespace S = logds::AGREE::csf::simd; auto med = [](std::vector<double> v) { std::sort(v.begin(), v.end()); return v[v.size() / 2]; };
        std::vector<double> a, b, c; for (int r = 0; r < 5; ++r) { a.push_back(S::op_ns(19, 8'000'000)); b.push_back(S::op_ns(20, 8'000'000)); c.push_back(S::op_ns(21, 8'000'000)); }
        std::printf("param op_VReduceTp %.6g\nparam op_VReduceLat %.6g\n", std::max(0.0, med(a) - med(b)), med(c)); return 0;
    }
    if (k == "profile_wr") {       // only the store-only stream curve (append to machine.conf of an older profile)
        namespace M = logds::AGREE::coo::machine; namespace S = logds::AGREE::csf::simd;
        for (int i = 0; i < M::Machine::kBwN; ++i) { const std::size_t b = std::size_t(1) << (M::Machine::kBwMinLog2 + i); std::vector<double> v; for (int r = 0; r < 5; ++r) v.push_back(S::stream_gbs(2, b)); std::sort(v.begin(), v.end()); std::printf("param bw_wr_%d %.6g\n", M::Machine::kBwMinLog2 + i, v[2]); }
        return 0;
    }
    if (k == "profile") {
        namespace M = logds::AGREE::coo::machine; namespace S = logds::AGREE::csf::simd;
        auto med = [](std::vector<double> v) { std::sort(v.begin(), v.end()); return v[v.size() / 2]; };
        for (int i = 0; i < M::kOpN; ++i) { std::vector<double> v; for (int r = 0; r < 5; ++r) v.push_back(S::op_ns(i, 2000000)); std::printf("param op_%s %.6g\n", std::string(magic_enum::enum_name(static_cast<M::OpKind>(i))).c_str(), med(v)); }
        for (int i = 0; i < M::Machine::kBwN; ++i) { const std::size_t b = std::size_t(1) << (M::Machine::kBwMinLog2 + i);
            std::vector<double> a, c, wv; for (int r = 0; r < 5; ++r) { a.push_back(S::stream_gbs(0, b)); c.push_back(S::stream_gbs(1, b)); wv.push_back(S::stream_gbs(2, b)); }
            std::printf("param bw_rd_%d %.6g\nparam bw_rw_%d %.6g\nparam bw_wr_%d %.6g\n", M::Machine::kBwMinLog2 + i, med(a), M::Machine::kBwMinLog2 + i, med(c), M::Machine::kBwMinLog2 + i, med(wv)); }
        for (int i = 0; i < M::Machine::kSpanN; ++i) for (int j = 0; j < M::Machine::kRunN; ++j) { const std::size_t sp = std::size_t(1) << (M::Machine::kSpanMinLog2 + i), rn = std::size_t(1) << M::Machine::kRunLog2[j]; std::printf("param bw2_rd_%d_%d %.6g\nparam bw2_rw_%d_%d %.6g\n", M::Machine::kSpanMinLog2 + i, M::Machine::kRunLog2[j], S::chunk_gbs(0, sp, rn), M::Machine::kSpanMinLog2 + i, M::Machine::kRunLog2[j], S::chunk_gbs(1, sp, rn)); }
        for (int i = 0; i < M::Machine::kTouchN; ++i) for (int j = 0; j < M::Machine::kRatioN; ++j) for (int k = 0; k < M::Machine::kRunN; ++k) { const std::size_t t = std::size_t(1) << (M::Machine::kTouchMinLog2 + 2 * i), sp = std::min<std::size_t>(t << M::Machine::kRatioLog2[j], std::size_t(1) << 28); std::printf("param bw3_%d_%d_%d %.6g\n", M::Machine::kTouchMinLog2 + 2 * i, M::Machine::kRatioLog2[j], M::Machine::kRunLog2[k], S::span_gbs(t, sp, std::size_t(1) << M::Machine::kRunLog2[k])); }
        const auto mp = logds::AGREE::coo::machine::probe_mlp(); { for (const auto& q : mp.curve) std::printf("# mlp chains=%zu  %.3f ns/hop\n", q.bytes, q.ns); std::printf("param mlp_chains %d\n", mp.chains);
          const auto rp = logds::AGREE::coo::machine::probe_rob(); for (const auto& q : rp.curve) std::printf("# rob K=%zu  %.2f ns/round\n", q.bytes, q.ns); std::printf("param rob_uops %d\n", rp.rob_uops); }
        for (int i = 0; i < M::Machine::kLatN; ++i) { const std::size_t b = std::size_t(1) << (M::Machine::kLatMinLog2 + i); std::vector<double> v; for (int r = 0; r < 5; ++r) v.push_back(logds::AGREE::coo::machine::chase_parallel_ns(b, b > (std::size_t(8) << 20) ? 600000 : 3000000, mp.chains, 3)); std::printf("param latp_ns_%d %.6g\n", M::Machine::kLatMinLog2 + i, med(v)); std::vector<double> w; for (int r = 0; r < 5; ++r) w.push_back(logds::AGREE::coo::machine::chase_parallel_ns(b, b > (std::size_t(8) << 20) ? 600000 : 3000000, mp.chains, 3, false)); std::printf("param latp4k_ns_%d %.6g\n", M::Machine::kLatMinLog2 + i, med(w)); }
        { M::Machine mm; for (int i = 0; i < M::kOpN; ++i) { std::vector<double> v; for (int r = 0; r < 5; ++r) v.push_back(S::op_ns(i, 2000000)); mm.op_ns[i] = med(v); } std::printf("param overlap_p %.3g\n", M::fit_overlap_exponent(mm)); }
        return 0;
    }
    auto arg = [&](int i) { return static_cast<std::size_t>(std::strtoull(argv[i], nullptr, 10)); };
    if (k == "dot_rows") {
        const std::size_t nnz = arg(2), n = arg(3), rows = arg(4); const bool arand = argc > 5 && arg(5) == 1;
        const auto A = rnd(rows * n, g), B = rnd(rows * n, g); std::vector<std::uint64_t> oa(nnz), ob(nnz); std::vector<float> out(nnz);
        for (std::size_t e = 0; e < nnz; ++e) { oa[e] = (arand ? g() % rows : e % rows) * n; ob[e] = (g() % rows) * n; }
        emit_sketch("offA", oa.data(), nnz); emit_sketch("offB", ob.data(), nnz); emit_array("A", A.size() * 4); emit_array("B", B.size() * 4); emit_array("offA", nnz * 8); emit_array("offB", nnz * 8); emit_array("out", nnz * 4); if (g_sketch_only) return 0;
        const double ns = min_ns([&] { logds::AGREE::coo::sddmm_simd::dot_rows(oa.data(), ob.data(), nnz, A.data(), B.data(), n, out.data()); });
        std::printf("dot_rows,%zu,%zu,%zu,%.1f,%.0f,%zu\n", nnz, n, rows, ns, 2.0 * nnz * n, 2 * rows * n * 4);
    } else if (k == "csc") {
        const std::size_t nrows = arg(2), rnnz = arg(3), N = arg(4), grows = arg(5), nnz = nrows * rnnz; const bool srand_ = argc > 6 && arg(6) == 1;
        const auto G = rnd(grows * N, g), val = rnd(nnz, g); std::vector<std::uint32_t> grow(nnz), src(nnz), optr(nrows + 1); std::vector<std::uint64_t> orow(nrows); logds::AGREE::AlignedVec<float> out(nrows * N);
        for (std::size_t e = 0; e < nnz; ++e) { grow[e] = static_cast<std::uint32_t>(g() % grows); src[e] = static_cast<std::uint32_t>(e); }
        if (srand_) std::shuffle(src.begin(), src.end(), g);
        for (std::size_t j = 0; j <= nrows; ++j) optr[j] = static_cast<std::uint32_t>(j * rnnz); for (std::size_t j = 0; j < nrows; ++j) orow[j] = j;
        emit_sketch("grow", grow.data(), nnz); emit_sketch("src", src.data(), nnz); emit_sketch("orow", orow.data(), nrows); emit_rowlen("optr", optr.data(), nrows); emit_array("G", grows * N * 4); emit_array("val", nnz * 4); emit_array("src", nnz * 4); emit_array("grow", nnz * 4); emit_array("orow", nrows * 8); emit_array("optr", (nrows + 1) * 4); emit_array("out", nrows * N * 4); if (g_sketch_only) return 0;
        const double ns = min_ns([&] { logds::AGREE::coo::tspmm_simd::csc(orow.data(), optr.data(), nrows, grow.data(), src.data(), val.data(), G.data(), N, out.data()); });
        std::printf("csc,%zu,%zu,%zu,%zu,%.1f,%.0f,%zu\n", nrows, rnnz, N, grows, ns, 2.0 * nnz * N, grows * N * 4);
    } else if (k == "axpy") {
        const std::size_t R = arg(2), N = arg(3), C = arg(4);
        const auto G = rnd(C * N, g), vr = rnd(R, g); const std::vector<float> val(vr.begin(), vr.end()); std::vector<std::uint32_t> grow(R), ccol(R); std::vector<float> W(C * N); logds::AGREE::AlignedVec<float> out(C * N); const std::size_t bptr[2] = {0, R};
        for (std::size_t i = 0; i < R; ++i) { grow[i] = static_cast<std::uint32_t>(g() % C); ccol[i] = static_cast<std::uint32_t>(g() % C); }
        emit_sketch("grow", grow.data(), R); emit_sketch("ccol", ccol.data(), R); emit_array("G", C * N * 4); emit_array("W", C * N * 4); emit_array("out", C * N * 4); emit_array("val", R * 4); emit_array("grow", R * 4); emit_array("ccol", R * 4); if (g_sketch_only) return 0;
        const double ns = min_ns([&] { logds::AGREE::coo::tspmm_simd::l1_workspace(grow.data(), ccol.data(), val.data(), bptr, 1, G.data(), N, C, W.data(), out.data()); });
        std::printf("axpy,%zu,%zu,%zu,%.1f,%.0f,%zu\n", R, N, C, ns, 2.0 * R * N, 2 * C * N * 4);
    } else if (k == "dot_blocked") {
        const std::size_t nnz = arg(2), n = arg(3), rows = arg(4), share = std::max<std::size_t>(1, arg(5));
        const auto A = rnd(rows * n, g), B = rnd(rows * n, g); std::vector<std::uint64_t> oa(nnz), ob(nnz); std::vector<float> out(nnz);
        for (std::size_t e = 0; e < nnz; ++e) { oa[e] = ((e / share) % rows) * n; ob[e] = (g() % rows) * n; }
        emit_sketch("offA", oa.data(), nnz); emit_sketch("offB", ob.data(), nnz); emit_blockeq("offA", oa.data(), nnz, 4); emit_array("A", A.size() * 4); emit_array("B", B.size() * 4); emit_array("offA", nnz * 8); emit_array("offB", nnz * 8); emit_array("out", nnz * 4); if (g_sketch_only) return 0;
        const double ns = min_ns([&] { logds::AGREE::coo::sddmm_simd::dot_rows_blocked(oa.data(), ob.data(), nnz, A.data(), B.data(), n, out.data()); });
        std::printf("dot_blocked,%zu,%zu,%zu,%zu,%.1f,%.0f,%zu\n", nnz, n, rows, share, ns, 2.0 * nnz * n, 2 * rows * n * 4);
    } else if (k == "xcore") {      // cross-core coherence: xcore <coreA> <coreB>; run with an affinity mask that holds both cores (taskset -c A,B). Prints: pingpong_ns (one-way hand-off of a modified line), shared_ns (two threads incrementing counters on ONE line), private_ns (same, separate lines), per increment
        const int ca = int(arg(2)), cb = int(arg(3));
        auto pin = [](int c) { cpu_set_t cs; CPU_ZERO(&cs); CPU_SET(c, &cs); pthread_setaffinity_np(pthread_self(), sizeof(cs), &cs); };
        alignas(128) static std::atomic<std::uint64_t> flag{0}; const std::uint64_t rounds = 2000000; double pp = 0;
        { std::thread t([&] { pin(cb); for (std::uint64_t i = 0; i < rounds; ++i) { while (flag.load(std::memory_order_acquire) != 2 * i + 1) {} flag.store(2 * i + 2, std::memory_order_release); } });
          pin(ca); const auto t0 = std::chrono::steady_clock::now(); for (std::uint64_t i = 0; i < rounds; ++i) { flag.store(2 * i + 1, std::memory_order_release); while (flag.load(std::memory_order_acquire) != 2 * i + 2) {} }
          const auto t1 = std::chrono::steady_clock::now(); t.join(); pp = std::chrono::duration<double, std::nano>(t1 - t0).count() / (2.0 * double(rounds)); }
        auto incr = [&](std::size_t gap) { alignas(128) static std::atomic<std::uint64_t> c[64]; c[0] = 0; c[gap] = 0; const std::uint64_t n = 20000000;
            std::thread t([&] { pin(cb); for (std::uint64_t i = 0; i < n; ++i) c[gap].fetch_add(1, std::memory_order_relaxed); });
            pin(ca); const auto t0 = std::chrono::steady_clock::now(); for (std::uint64_t i = 0; i < n; ++i) c[0].fetch_add(1, std::memory_order_relaxed); t.join(); const auto t1 = std::chrono::steady_clock::now();
            return std::chrono::duration<double, std::nano>(t1 - t0).count() / double(n); };
        const double sh = incr(1), pv = incr(32);
        std::printf("xcore,%d,%d,%.3f,%.3f,%.3f\n", ca, cb, pp, sh, pv);
    } else if (k == "runwalk") {
        std::printf("runwalk,%zu,%zu,%zu,%zu,%zu,%.3f\n", arg(2), arg(3), arg(4), arg(5), arg(6), logds::AGREE::csf::simd::runwalk_ns(int(arg(2)), arg(3), arg(4), arg(5), int(arg(6))));
    } else if (k == "cells_variant") {
        std::printf("cells_variant,%zu,%zu,%zu,%zu,%.3f\n", arg(2), arg(3), arg(4), arg(5), logds::AGREE::csf::simd::cells_variant_ns(int(arg(2)), arg(3), arg(4), arg(5)));
    } else if (k == "vgather_span") {
        std::printf("vgather_span,%zu,%zu,%zu,%.3f\n", arg(2), arg(3) > 1 ? arg(3) : 0, arg(4) > 1 ? arg(4) : 0, logds::AGREE::csf::simd::vgather_span_ns(arg(2), arg(3) > 1 ? arg(3) : 0, arg(4) > 1 ? arg(4) : 0));
    } else if (k == "dot_cells") {
        const std::size_t nnz = arg(2), n = arg(3), W = arg(4); const bool arand = argc > 5 && arg(5) == 1;
        const auto A = rnd(n * W, g), B = rnd(n * W, g); std::vector<std::uint64_t> oa(nnz), ob(nnz); std::vector<float> out(nnz);
        for (std::size_t e = 0; e < nnz; ++e) { oa[e] = arand ? g() % W : e % W; ob[e] = g() % W; }
        emit_sketch("offA", oa.data(), nnz); emit_sketch("offB", ob.data(), nnz); emit_array("A", A.size() * 4); emit_array("B", B.size() * 4); emit_array("offA", nnz * 8); emit_array("offB", nnz * 8); emit_array("out", nnz * 4); if (g_sketch_only) return 0;
        const double ns = min_ns([&] { logds::AGREE::coo::sddmm_simd::dot_cells_vec(oa.data(), ob.data(), nnz, A.data(), B.data(), n, W, W, out.data()); });
        std::printf("dot_cells,%zu,%zu,%zu,%.1f,%.0f,%zu\n", nnz, n, W, ns, 2.0 * nnz * n, 2 * n * W * 4);
    } else if (k == "star_bwd") {
        const std::size_t m = arg(2), S = arg(3), B = arg(4), ny = arg(5); std::vector<std::vector<float, HugeAlloc<float>>> r; const float* rp[4]; for (std::size_t j = 0; j < m; ++j) { r.push_back(rnd(S * B, g)); rp[j] = r.back().data(); }
        const auto gg = rnd(S, g), v = rnd(ny, g); std::vector<float, HugeAlloc<float>> out(S * B * ny);
        emit_array("r", m * S * B * 4); emit_array("g", S * 4); emit_array("v", ny * 4); emit_array("out", S * B * ny * 4); if (g_sketch_only) return 0;
        const double ns = min_ns([&] { logds::AGREE::dense_fused::simd::star_bwd_rs(int(m), S, B, ny, rp, gg.data(), v.data(), out.data()); });
        std::printf("star_bwd,%zu,%zu,%zu,%zu,%.1f,%.0f,%zu\n", m, S, B, ny, ns, double(S) * B * ny, (m * S * B + S * B * ny) * 4);
    } else if (k == "chain_tile") {
        const std::size_t A = arg(2), B = arg(3), C = arg(4), D = arg(5), zp = (argc > 6 && std::string(argv[6]) != "--sketch-only") ? arg(6) : 0;
        auto X = rnd(A * B, g); const auto W1 = rnd(B * C, g), W2 = rnd(C * D, g); std::vector<float, HugeAlloc<float>> Y(A * D);
        for (std::size_t i = 0; i < X.size(); ++i) if (g() % 100 < zp) X[i] = 0.f;
        emit_array("X", A * B * 4); emit_array("W1", B * C * 4); emit_array("W2", C * D * 4); emit_array("Y", A * D * 4); if (g_sketch_only) return 0;
        const double ns = min_ns([&] { logds::AGREE::dense_fused::simd::chain_tile(A, B, C, D, X.data(), W1.data(), W2.data(), Y.data()); });
        std::printf("chain_tile,%zu,%zu,%zu,%zu,%zu,%.1f,%.0f,%zu\n", A, B, C, D, zp, ns, 2.0 * A * B * C + 2.0 * A * C * D, (A * B + B * C + C * D + A * D) * 4);
    } else if (k == "sdd") {
        // ALTERNATIVE SDDMM kernels on IDENTICAL operands (to compare algorithms with each other): sdd <dot|blocked|cells|colsorted> nnz n rows. The pattern is in row order (as a CSR pattern is);
        // colsorted reads it in B-row order, prepared outside the timed call. The seed is fixed: every variant gets the same numbers.
        const std::string v = argv[2]; const std::size_t nnz = arg(3), n = arg(4), rows = arg(5);
        const auto A = rnd(rows * n, g), B = rnd(rows * n, g); std::vector<std::uint64_t> offA(nnz), offB(nnz); std::vector<float> out(nnz);
        for (std::size_t e = 0; e < nnz; ++e) { offA[e] = (e * rows / nnz) * n; offB[e] = (g() % rows) * n; }
        if (v == "colsorted") {
            std::vector<std::pair<std::uint64_t, std::uint64_t>> c(nnz); for (std::size_t e = 0; e < nnz; ++e) c[e] = {offB[e], offA[e]};
            std::sort(c.begin(), c.end()); for (std::size_t e = 0; e < nnz; ++e) { offB[e] = c[e].first; offA[e] = c[e].second; }
        }
        emit_sketch("offA", offA.data(), nnz); emit_sketch("offB", offB.data(), nnz); emit_array("A", A.size() * 4); emit_array("B", B.size() * 4); emit_array("offA", nnz * 8); emit_array("offB", nnz * 8); emit_array("out", nnz * 4); if (g_sketch_only) return 0;
        namespace K = logds::AGREE::coo::sddmm_simd; double ns = 0;
        if (v == "dot") ns = min_ns([&] { K::dot_rows(offA.data(), offB.data(), nnz, A.data(), B.data(), n, out.data()); });
        else if (v == "blocked") ns = min_ns([&] { K::dot_rows_blocked(offA.data(), offB.data(), nnz, A.data(), B.data(), n, out.data()); });
        else if (v == "colsorted") ns = min_ns([&] { K::dot_rows_blocked(offB.data(), offA.data(), nnz, B.data(), A.data(), n, out.data()); });
        else if (v == "cells") ns = min_ns([&] { K::dot_cells_vec(offA.data(), offB.data(), nnz, A.data(), B.data(), n, 1, 1, out.data()); });
        else { std::fprintf(stderr, "unknown sdd variant %s\n", v.c_str()); return 2; }
        std::printf("sdd,%zu,%zu,%zu,%.1f,%.0f,%zu\n", nnz, n, rows, ns, 2.0 * nnz * n, 2 * rows * n * 4);
    } else if (k == "outer") {
        const std::size_t nA = arg(2), nB = arg(3); const auto ar = rnd(nA, g), br = rnd(nB, g); const std::vector<float> a(ar.begin(), ar.end()), b(br.begin(), br.end()); std::vector<float, HugeAlloc<float>> out(nA * nB);
        emit_array("a", nA * 4); emit_array("b", nB * 4); emit_array("out", nA * nB * 4); if (g_sketch_only) return 0;
        const double ns = min_ns([&] { logds::AGREE::coo::outer_simd::outer_rows(a.data(), nA, b.data(), nB, out.data()); });
        std::printf("outer,%zu,%zu,%.1f,%.0f,%zu\n", nA, nB, ns, double(nA) * nB, (nA + nB + nA * nB) * 4);
    } else { std::fprintf(stderr, "unknown kernel %s\n", k.c_str()); return 2; }
    return 0;
}
