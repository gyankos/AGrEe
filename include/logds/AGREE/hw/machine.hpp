// machine.hpp - the constants of the machine the library runs on (cache size, cost of first-touching a page), kept in ONE configuration file instead of in the code.
//
// Machine() - the default constructor - starts from the built-in defaults and then reads the file, so every field is always what the file says, wherever it is read (the route parameters llc_cells / hp4_us /
// hp2_us, batched::prefer_huge, the sparse-dispatch default): no call site passes them around. `tune_routes measure` (and cover, add-eq, conversions) creates the file the first time it runs, by measuring them
// (calibrate_machine); `--recalibrate-machine 1` measures again, `--machine <path>` (or $LOGDS_MACHINE) picks another file. They are properties of the machine, not of an experiment, so they are not columns of table.csv.
//
// File: one "param <name> <value>" line per constant (the format of the models file), '#' starts a comment. Default path: $LOGDS_MACHINE, else <project>/config/machine.conf.
#pragma once
#include <string>

namespace logds::AGREE::coo::machine {

// Arithmetic op costs of the active SIMD target (ns per ONE op; V = one full vector of the target, S = scalar; Lat = dependent chain, Tp = reciprocal throughput with 8 independent chains).
// The file keys are "op_" + the enumerator's name (magic_enum): op_VFmaTp, op_SDivLat ...  T_compute = flops / lanes * op cost; compare with the memory terms (latency_ns).
enum class OpKind : int { VAddLat, VAddTp, VMulTp, VFmaLat, VFmaTp, VDivLat, VDivTp, VSqrtTp, VFma64Tp, VDiv64Tp, SAddLat, SMulLat, SDivLat, SDiv64Lat, VLoadTp, VStoreTp, VGatherL1, VRmwAligned, VRmwUnaligned, Count };   // VLoadTp / VStoreTp: one vector load / store, L1-resident; VGatherL1: one gather instruction (index load included), L1-resident table
constexpr int kOpN = static_cast<int>(OpKind::Count);

double fit_overlap_exponent(const struct Machine& m);   // see machine.cpp
struct Machine {
    double llc_cells = 8e6;     // last-level cache, in 4-byte cells: above this size a dense image is written "far" (out_far); from sysconf, or the compiled-in guess
    double hp4_us = 2.2;        // microseconds to first-touch one 4 KiB page of a lazily-zeroed buffer
    double hp2_us = 500.0;      // ... one 2 MiB transparent huge page (the kernel zeroes all of it)
    double min_dflops = 1e7;    // size tier (routes.min_dflops): below this many dense flops the registry is not consulted and the default path runs (its decision costs more than the best route saves); fitted by `tune_routes tier`; 0 = always decide
    // memory hierarchy and SIMD (cache_probe.hpp; Highway): inputs of the cost model's cache-ratio and vector-width features. Effective capacities in bytes, latencies in ns, lanes of the active target.
    double l1_bytes = 32.0 * 1024, l2_bytes = 512.0 * 1024, l3_bytes = 16.0 * 1024 * 1024;
    double l3_knee_bytes = 8.0 * 1024 * 1024, l3_sat_bytes = 32.0 * 1024 * 1024;   // the L3 window (spill starts / ends); l3_bytes is its geometric mean
    double l1_ns = 1.5, dram_ns = 80.0;
    double simd_f32_lanes = 4, simd_f64_lanes = 2;
    // The last-level cache is a WINDOW [l3_knee_bytes, l3_sat_bytes] (where a working set starts / finishes spilling to DRAM), not a wall; llc_eff_cells = its geometric mean in 4-byte cells.
    // llc_cells (sysconf, the whole host's L3) is NOT replaced: the shipped models and the planner were fitted with it, and nothing on the decision path reads llc_eff_cells until the new cost model is trained and validated.
    double llc_eff_cells = 4.0e6;
    // Bytes above which the plan search prices an intermediate as written to DRAM (plan_program.hpp, HwFeatures::l3_bytes). 0 = not in the file: the value its coefficients were fitted with (16 MiB) stays. Written only on
    // request (file key plan.l3_bytes): the editor's Hardware tab puts the last-level cache size of a refined machine here.
    double plan_l3_bytes = 0;
    // latency curve of the memory hierarchy: ns per dependent load at working sets 2^kLatMinLog2 .. 2^(kLatMinLog2+kLatN-1) bytes (0 = not measured); latency_ns() interpolates linearly in log2(bytes) (log-log in ns), flat outside.
    static constexpr int kLatMinLog2 = 12, kLatN = 15;   // 4 KiB .. 64 MiB
    double lat_ns[kLatN] = {};
    double latp_ns[kLatN] = {};                 // the same curve walked by 12 independent chains: ns per hop under memory-level parallelism (file keys latp_ns_<k>); latency_par_ns() interpolates it
    double latp4k_ns[kLatN] = {};               // the 12-chain curve on ordinary 4 KiB pages (file keys latp4k_ns_<k>): includes the TLB-miss / page-walk cost of random jumps; use for default-allocated tensors
    double latency_par_ns(double bytes) const;
    double latency_par4k_ns(double bytes) const;
    double mlp_chains = 0;                      // chains at which the parallel chase saturates the core's line-fill buffers (file key mlp_chains; 0 = not measured -> latp curves used 12); the latp curves are walked with this many
    double rob_uops = 0;                        // reorder-buffer size in micro-ops from the two-miss NOP-filler probe (file key rob_uops; 0 = not measured): how many iterations of an outer loop can be in flight
    double overlap_p = 0;                       // exponent of T = (T_core^p + T_stream^p)^(1/p) fitted on the FMA-per-load sweep (file key overlap_p); 0 = not measured
    // streaming bandwidth (GB/s per core) at working sets 2^kBwMinLog2 .. 2^(kBwMinLog2+kBwN-1) bytes: bw_rd = read-only sum, bw_rw = y += a*x (2 reads + 1 write); 0 = not measured. File keys bw_rd_<k> / bw_rw_<k>.
    static constexpr int kBwMinLog2 = 12, kBwN = 16;   // 4 KiB .. 128 MiB
    double bw_rd[kBwN] = {}, bw_rw[kBwN] = {};
    // chunked bandwidth grid: GB/s of logical bytes for random contiguous runs of 2^(kRunMinLog2 + 2*j) bytes (64 B, 256 B, 1 KB, 4 KB, 64 KB at j = 0..3, 5 -> see kRunLog2) over spans 2^kSpanMinLog2 .. (4 KiB .. 128 MiB), default pages;
    // bw2_rd = read, bw2_rw = read-modify-write of the chunk. File keys bw2_rd_<log2 span>_<log2 run> / bw2_rw_...; 0 = not measured.
    static constexpr int kSpanMinLog2 = 12, kSpanN = 16, kRunN = 5;
    static constexpr int kRunLog2[kRunN] = {6, 8, 10, 12, 16};
    double bw2_rd[kSpanN][kRunN] = {}, bw2_rw[kSpanN][kRunN] = {};
    // footprint-vs-span grid (read): GB/s for `touched` bytes of random runs scattered over touched << ratio bytes; axes 2^kTouchMinLog2 + 2*i (i < kTouchN), ratio 2^kRatioLog2[j], run 2^kRunLog2[k]. Keys bw3_<log2 touched>_<log2 ratio>_<log2 run>.
    static constexpr int kTouchMinLog2 = 15, kTouchN = 7, kRatioN = 4;
    static constexpr int kRatioLog2[kRatioN] = {0, 2, 4, 6};
    double bw3[kTouchN][kRatioN][kRunN] = {};
    double span_gbs(double touched_bytes, double span_bytes, double run_bytes) const;   // trilinear in (log2 touched, log2 span/touched, log2 run), flat outside; 0 when nothing is measured
    double chunk_gbs(bool rw, double span_bytes, double run_bytes) const;   // bilinear in (log2 span, log2 run), flat outside the grid; 0 when nothing is measured
    double stream_gbs(bool rw, double bytes) const;     // interpolated log-log, flat outside; 0 when nothing is measured
    double op_ns[kOpN] = {};                    // 0 = not measured
    double op(OpKind k) const { return op_ns[static_cast<int>(k)]; }
    double latency_ns(double bytes) const;
    double llc_spill(double bytes) const;        // fraction of the working set that misses the last level: 0 up to the knee, 1 from the saturation, linear in log2(bytes) between (continuous: no cliff in the cost)
    double llc_utilization(double bytes) const { return bytes / (llc_eff_cells * 4.0); }   // working set / effective capacity (a cache-ratio feature)
    Machine();                  // defaults, then the configuration file when it exists
    bool from_file = false;     // true when the values were read from the configuration file
};

std::string config_path();                                   // $LOGDS_MACHINE, else <project>/config/machine.conf
void set_config_path(const std::string& path);               // before the first use of current(): another file (the --machine option)
const Machine& current();                                    // the process-wide machine, read once
bool is_machine_param(const std::string& name);              // llc_cells, hp4_us, hp2_us, routes.min_dflops: owned by the configuration file, never taken from a models file
// Sets one "param <name> <value>" line of the file (adds it when missing, keeps every other line), atomically; false when the file cannot be written. Takes effect in the next process (current() is read once).
bool store(const std::string& path, const std::string& name, double value);
bool parse_text(const std::string& text, Machine& m);       // the file format, from memory
bool load(const std::string& path, Machine& m);              // false when the file does not exist
// Measures the constants on this machine (pin the process to one core first, as for any timing) and writes `path` atomically; returns the values. `note` receives a one-line account (what was measured, what fell back to the default).
Machine calibrate_machine(const std::string& path, std::string* note = nullptr);
// Makes sure the file exists (measuring when it does not, or when `force`), and returns it; prints nothing.
Machine ensure_machine(bool force = false, std::string* note = nullptr);

}  // namespace logds::AGREE::coo::machine
