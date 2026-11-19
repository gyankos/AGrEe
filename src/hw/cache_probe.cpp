#include "logds/AGREE/hw/cache_probe.hpp"

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <numeric>
#include <random>

#include <unistd.h>

namespace logds::AGREE::coo::machine {
namespace {
struct alignas(64) Node { Node* next; std::uint8_t pad[56]; };
}  // namespace

double chase_latency_ns(std::size_t bytes, std::size_t hops) {
    const std::size_t n = std::max<std::size_t>(2, bytes / sizeof(Node));
    std::vector<Node> buf(n);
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

std::vector<std::size_t> find_cliffs(const std::vector<CachePoint>& c, double jump, std::size_t max_n) {
    std::vector<std::size_t> out;
    if (c.size() < 2) return out;
    std::size_t base = 0;                                   // start of the current plateau; its level is the lowest latency seen since the last cliff
    double level = c[0].ns;
    for (std::size_t i = 1; i < c.size() && out.size() < max_n; ++i) {
        level = std::min(level, c[i].ns);
        if (c[i].ns > level * jump) {                       // the walk left the plateau: follow the rise until it stops, the cliff is the last size still on the plateau
            std::size_t j = i;
            while (j + 1 < c.size() && c[j + 1].ns > c[j].ns * 1.05) ++j;
            std::size_t p = i; while (p > base && c[p - 1].ns > level * 1.10) --p;     // last sample within 10% of the plateau
            out.push_back(c[p > 0 ? p - 1 : 0].bytes);
            base = j; level = c[j].ns; i = j;
        }
    }
    return out;
}

CacheProfile profile_caches(std::size_t max_bytes) {
    CacheProfile r;
    for (std::size_t kb = 4; kb * 1024 <= max_bytes; kb = std::max(kb + 1, static_cast<std::size_t>(kb * 1.35))) {
        const std::size_t bytes = kb * 1024;
        const std::size_t hops = bytes > (8u << 20) ? 2'000'000 : 8'000'000;
        std::vector<double> rep; for (int k = 0; k < 3; ++k) rep.push_back(chase_latency_ns(bytes, hops));     // minimum of 3: timing noise is upward
        r.curve.push_back({bytes, *std::min_element(rep.begin(), rep.end())});
    }
    if (r.curve.empty()) return r;
    r.l1_ns = r.curve.front().ns; r.dram_ns = r.curve.back().ns;
    const auto cl = find_cliffs(r.curve);
    r.cliffs_found = static_cast<int>(cl.size());
    double sys[3] = {0, 0, 0};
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
