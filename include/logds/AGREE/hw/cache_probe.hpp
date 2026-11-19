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
    int cliffs_found = 0;                                                                     // how many of the three came from the sweep (the others fell back to sysconf / the defaults)
    std::vector<CachePoint> curve;                                                            // the whole sweep (for the report)
};

// Latency (ns per load) of a random single-cycle walk over `bytes` (cache-line nodes, Sattolo permutation).
double chase_latency_ns(std::size_t bytes, std::size_t hops);
// Cliff positions of a latency curve: the working-set size just before each rise of at least `jump` (a ratio) over the plateau before it; consecutive rising samples are one transition. At most `max_n`, in increasing size.
std::vector<std::size_t> find_cliffs(const std::vector<CachePoint>& curve, double jump = 1.45, std::size_t max_n = 3);
// Runs the sweep (4 KiB .. `max_bytes`, factor 1.35) and fills the profile; levels without a visible cliff fall back to sysconf (L1d, L2, L3) and then to the defaults above.
CacheProfile profile_caches(std::size_t max_bytes = std::size_t(64) << 20);

}  // namespace logds::AGREE::coo::machine
