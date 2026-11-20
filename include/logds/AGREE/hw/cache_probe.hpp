// cache_probe.hpp - empirical memory-hierarchy profile of this machine, measured by a dependent pointer chase over working sets of growing size.
//
// The latency of a random cyclic walk (no prefetching, no overlap) is flat inside a cache level and jumps when the working set outgrows it: the jumps are the EFFECTIVE cache capacities (what a VM or a shared
// last-level cache really gives this process), which sysconf does not report. The values feed machine.hpp (machine.conf) and from there the cost model's cache-ratio features (working set / cache size).
// Pin the process to one core before measuring (as for any timing).
#pragma once
#include <cstddef>
#include <vector>

namespace logds::AGREE::coo::machine {

struct CachePoint { std::size_t bytes; double ns; };      // one sample of the sweep: working set, average ns per dependent load

struct CacheProfile {
    double l1_bytes = 32.0 * 1024, l2_bytes = 512.0 * 1024, l3_bytes = 16.0 * 1024 * 1024;   // effective capacities (cliff positions)
    double l1_ns = 1.5, dram_ns = 80.0;                                                       // latency inside L1 / at the largest working set
    double l3_knee_bytes = 8.0 * 1024 * 1024, l3_sat_bytes = 32.0 * 1024 * 1024;               // L3 window: where the spill to DRAM starts / ends (hinge fit); l3_bytes is their geometric mean
    int cliffs_found = 0;                                                                     // how many of the three came from the sweep (the others fell back to sysconf / the defaults)
    std::vector<CachePoint> curve;                                                            // the whole sweep (for the report)
};

// Latency (ns per load) of a random single-cycle walk over `bytes` (cache-line nodes, Sattolo permutation).
// The walk is built once and timed `trials` times; the minimum is returned (interference only adds latency).
double chase_latency_ns(std::size_t bytes, std::size_t hops, int trials = 1);
// The same single random cycle walked by `chains` independent cursors (evenly spaced along it) in lock step: ns per HOP (total time / total hops) = latency under memory-level parallelism, i.e. the throughput
// of random accesses. latency / this = the number of misses the core overlaps. chains <= 32.
double chase_parallel_ns(std::size_t bytes, std::size_t hops, int chains = 12, int trials = 1, bool huge_pages = true);   // huge_pages = false: ordinary 4 KiB pages (what std::vector / malloc buffers get): random jumps pay TLB misses and page walks
// Memory-level parallelism of the core: ns per hop of chase_parallel_ns at `bytes` (4 KiB pages) for growing chain counts; `chains` = the smallest count within 5% of the best time (where the line-fill buffers saturate).
struct MlpProfile { int chains = 12; double ns_per_hop = 0; std::vector<CachePoint> curve; /* bytes field = chain count */ };
MlpProfile probe_mlp(std::size_t bytes = std::size_t(64) << 20, int trials = 3);
// Reorder-buffer size in micro-ops: two independent dependent-load chains in a DRAM-sized ring with K filler NOPs between their loads. While K + 2 fits in the ROB the two misses overlap (time per round ~ 1 miss); beyond it the second
// load cannot enter the window before the first retires and the round time jumps toward 2 misses. Returns the K of the largest step in the round time (mean of 4 rounds before vs from K on, accepted above +6%; on the VM measured here the step is ~+12-18%, not the textbook 2x, because the later miss is partly overlapped anyway; 0 = no step); `curve` (bytes = K, ns = per round) if given.
struct RobProfile { int rob_uops = 0; std::vector<CachePoint> curve; };
RobProfile probe_rob(int trials = 3);
// L3 window from a hinge fit y = c + m*max(0, log2(W) - k) over the samples past L2 (>= max(2 MiB, 2*l2_bytes)) and below 92% of the largest latency: the knee is the fitted k (insensitive to how gradual the ramp is and to the DRAM latency),
// the saturation is where the fitted ramp reaches the DRAM latency (mean of the last three samples), capped at twice the largest working set. `ok` = false (defaults returned) when there are too few samples.
struct L3Estimate { double knee_bytes, saturation_bytes, midpoint_bytes; bool ok; };
L3Estimate estimate_l3_hinge(const std::vector<CachePoint>& curve, double l2_bytes);
// Cliff positions of a latency curve: the working-set size just before each rise of at least `jump` (a ratio) over the plateau before it; consecutive rising samples are one transition. At most `max_n`, in increasing size.
std::vector<std::size_t> find_cliffs(const std::vector<CachePoint>& curve, double jump = 1.45, std::size_t max_n = 3);
// Runs the sweep (4 KiB .. `max_bytes`; factor 1.35, then 1.10 from 4 MiB where L3 spills; the calling thread is pinned to its current CPU meanwhile) and fills the profile; levels without a visible cliff fall back to sysconf (L1d, L2, L3) and then to the defaults above.
CacheProfile profile_caches(std::size_t max_bytes = std::size_t(64) << 20);

}  // namespace logds::AGREE::coo::machine
