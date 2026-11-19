#include "logds/AGREE/hw/cache_probe.hpp"

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <memory>
#include <numeric>
#include <random>

#include <sys/mman.h>
#include <unistd.h>

namespace logds::AGREE::coo::machine {
namespace {
struct alignas(64) Node { Node* next; std::uint8_t pad[56]; };
struct FreeDeleter { void operator()(void* p) const { std::free(p); } };
}  // namespace

double chase_latency_ns(std::size_t bytes, std::size_t hops) {
    const std::size_t n = std::max<std::size_t>(2, bytes / sizeof(Node));
    const std::size_t huge = std::size_t(2) << 20;
    // 2 MiB aligned + MADV_HUGEPAGE: the walk is then limited by the caches, not by TLB misses (4 KiB pages make the TLB walks look like cache misses well below the real cliff)
    void* raw = nullptr;
    if (posix_memalign(&raw, huge, ((n * sizeof(Node) + huge - 1) / huge) * huge) != 0) return 0.0;
    std::unique_ptr<void, FreeDeleter> own(raw);
#ifdef MADV_HUGEPAGE
    madvise(raw, n * sizeof(Node), MADV_HUGEPAGE);
#endif
    Node* buf = static_cast<Node*>(raw);
    std::vector<std::size_t> idx(n); std::iota(idx.begin(), idx.end(), 0);
    std::mt19937_64 rng(42);
    for (std::size_t i = n - 1; i > 0; --i) std::swap(idx[i], idx[std::uniform_int_distribution<std::size_t>(0, i - 1)(rng)]);   // Sattolo: ONE cycle through all nodes
    for (std::size_t i = 0; i < n; ++i) buf[idx[i]].next = &buf[idx[(i + 1) % n]];
    Node* cur = &buf[0];
    for (std::size_t i = 0; i < 2 * n; ++i) cur = cur->next;                                                                       // warm-up: every line touched twice
    const std::size_t iters = std::max<std::size_t>(1, hops / 8);
    const auto t0 = std::chrono::steady_clock::now();
    for (std::size_t i = 0; i < iters; ++i) { cur = cur->next; cur = cur->next; cur = cur->next; cur = cur->next; cur = cur->next; cur = cur->next; cur = cur->next; cur = cur->next; }
    const auto t1 = std::chrono::steady_clock::now();
    asm volatile("" : : "r"(cur) : "memory");                                                                                      // keep the walk
    return std::chrono::duration<double, std::nano>(t1 - t0).count() / static_cast<double>(iters * 8);
}

// Step plateaus: the L1 / L2 / L3 capacity is the last working set whose latency is still below a level between two plateaus (2.5x the L1 latency, 8x, half the largest-set latency). A threshold on the LEVEL is robust to one noisy sample, unlike a jump between neighbours.
std::vector<std::size_t> find_cliffs(const std::vector<CachePoint>& c, double /*unused*/, std::size_t max_n) {
    std::vector<std::size_t> out;
    if (c.size() < 2) return out;
    double floor_ns = c[0].ns; for (const CachePoint& p : c) floor_ns = std::min(floor_ns, p.ns);
    const double thr[3] = {2.5 * floor_ns, 8.0 * floor_ns, 0.5 * c.back().ns};
    std::size_t from = 0;
    for (std::size_t t = 0; t < 3 && out.size() < max_n; ++t) {
        std::size_t i = from; while (i < c.size() && c[i].ns < thr[t]) ++i;               // first sample at or above the level (monotone envelope: noise below does not matter)
        if (i == c.size() || i == 0) break;                                                  // the level is never reached (or at the first sample): no cliff
        if (!out.empty() && c[i - 1].bytes <= out.back()) break;                             // levels must be increasing in size
        out.push_back(c[i - 1].bytes); from = i;
    }
    return out;
}

CacheProfile profile_caches(std::size_t max_bytes) {
    CacheProfile r;
    for (std::size_t kb = 4; kb * 1024 <= max_bytes; kb = std::max(kb + 1, static_cast<std::size_t>(kb * 1.35))) {
        const std::size_t bytes = kb * 1024;
        const std::size_t hops = bytes > (8u << 20) ? 1'000'000 : 4'000'000;
        double best = 1e18;                                                                      // interference (hypervisor, neighbours) only adds latency: the minimum of 5 trials
        for (int k = 0; k < 5; ++k) { const double x = chase_latency_ns(bytes, hops); if (x > 0) best = std::min(best, x); }
        if (best < 1e17) r.curve.push_back({bytes, best});
    }
    if (r.curve.empty()) return r;
    r.l1_ns = r.curve.front().ns; for (const CachePoint& p : r.curve) r.l1_ns = std::min(r.l1_ns, p.ns);
    r.dram_ns = r.curve.back().ns;
    const auto cl = find_cliffs(r.curve);
    r.cliffs_found = static_cast<int>(cl.size());
    double sys[3] = {0, 0, 0};                                                                   // sysconf only when a level could not be measured (it reports the host, not this VM's share)
#ifdef _SC_LEVEL1_DCACHE_SIZE
    sys[0] = static_cast<double>(sysconf(_SC_LEVEL1_DCACHE_SIZE));
#endif
#ifdef _SC_LEVEL2_CACHE_SIZE
    sys[1] = static_cast<double>(sysconf(_SC_LEVEL2_CACHE_SIZE));
#endif
#ifdef _SC_LEVEL3_CACHE_SIZE
    sys[2] = static_cast<double>(sysconf(_SC_LEVEL3_CACHE_SIZE));
#endif
    double* dst[3] = {&r.l1_bytes, &r.l2_bytes, &r.l3_bytes};
    for (int i = 0; i < 3; ++i) {
        if (static_cast<std::size_t>(i) < cl.size()) *dst[i] = static_cast<double>(cl[i]);
        else if (sys[i] > 0) *dst[i] = sys[i];
    }
    return r;
}

}  // namespace logds::AGREE::coo::machine
