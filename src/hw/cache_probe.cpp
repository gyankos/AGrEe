#include "logds/AGREE/hw/cache_probe.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <sched.h>
#include <cstdint>
#include <cstdlib>
#include <memory>
#include <numeric>
#include <utility>
#include <random>

#include <sys/mman.h>
#include <unistd.h>

namespace logds::AGREE::coo::machine {
namespace {
struct alignas(64) Node { Node* next; std::uint8_t pad[56]; };
struct FreeDeleter { void operator()(void* p) const { std::free(p); } };
std::size_t os_page() { static const std::size_t p = sysconf(_SC_PAGESIZE) > 0 ? static_cast<std::size_t>(sysconf(_SC_PAGESIZE)) : 4096; return p; }   // the OS base page: probes step and align by it (16/64 KiB on some ARM64)
}  // namespace

double chase_latency_ns(std::size_t bytes, std::size_t hops, int trials) {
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
    double best = 1e18;
    for (int t = 0; t < std::max(1, trials); ++t) {
        const auto t0 = std::chrono::steady_clock::now();
        for (std::size_t i = 0; i < iters; ++i) { cur = cur->next; cur = cur->next; cur = cur->next; cur = cur->next; cur = cur->next; cur = cur->next; cur = cur->next; cur = cur->next; }
        const auto t1 = std::chrono::steady_clock::now();
        asm volatile("" : : "r"(cur) : "memory");                                                                                  // keep the walk
        best = std::min(best, std::chrono::duration<double, std::nano>(t1 - t0).count() / static_cast<double>(iters * 8));
    }
    return best;
}

double chase_parallel_ns(std::size_t bytes, std::size_t hops, int chains, int trials, bool huge_pages) {
    chains = std::clamp(chains, 1, 64);        // the profile sweeps the chain count up to 64 (machine.cpp): a wide core must not be capped here
    const std::size_t n = std::max<std::size_t>(static_cast<std::size_t>(chains) * 2, bytes / sizeof(Node));
    const std::size_t huge = huge_pages ? (std::size_t(2) << 20) : os_page();       // 4 KiB aligned and NOT advised: the default page backing of ordinary allocations
    void* raw = nullptr;
    if (posix_memalign(&raw, huge, ((n * sizeof(Node) + huge - 1) / huge) * huge) != 0) return 0.0;
    std::unique_ptr<void, FreeDeleter> own(raw);
#ifdef MADV_HUGEPAGE
    if (huge_pages) madvise(raw, n * sizeof(Node), MADV_HUGEPAGE);
    else madvise(raw, n * sizeof(Node), MADV_NOHUGEPAGE);
#endif
    Node* buf = static_cast<Node*>(raw);
    std::vector<std::size_t> idx(n); std::iota(idx.begin(), idx.end(), 0);
    std::mt19937_64 rng(42);
    for (std::size_t i = n - 1; i > 0; --i) std::swap(idx[i], idx[std::uniform_int_distribution<std::size_t>(0, i - 1)(rng)]);
    for (std::size_t i = 0; i < n; ++i) buf[idx[i]].next = &buf[idx[(i + 1) % n]];
    Node* cur[32]; for (int c = 0; c < 32; ++c) cur[c] = &buf[idx[(static_cast<std::size_t>(c % chains) * n) / static_cast<std::size_t>(chains)]];
    for (std::size_t i = 0; i < 2 * n / static_cast<std::size_t>(chains) + 1; ++i) for (int c = 0; c < chains; ++c) cur[c] = cur[c]->next;   // warm-up: every line touched about twice
    const std::size_t iters = std::max<std::size_t>(1, hops / static_cast<std::size_t>(chains));
    double best = 1e18;
    for (int t = 0; t < std::max(1, trials); ++t) {
        const auto t0 = std::chrono::steady_clock::now();
        for (std::size_t i = 0; i < iters; ++i) for (int c = 0; c < chains; ++c) cur[c] = cur[c]->next;                     // `chains` independent loads per round: the loop over c is fully unrolled for a constant chains
        const auto t1 = std::chrono::steady_clock::now();
        Node* sink = cur[0]; for (int c = 1; c < chains; ++c) sink = reinterpret_cast<Node*>(reinterpret_cast<std::uintptr_t>(sink) ^ reinterpret_cast<std::uintptr_t>(cur[c]));
        asm volatile("" : : "r"(sink) : "memory");
        best = std::min(best, std::chrono::duration<double, std::nano>(t1 - t0).count() / static_cast<double>(iters * static_cast<std::size_t>(chains)));
    }
    return best;
}

MlpProfile probe_mlp(std::size_t bytes, int trials) {
    MlpProfile p; const int cs[] = {1, 2, 4, 6, 8, 10, 12, 14, 16, 20, 24, 28, 32};
    double best = 1e18;
    for (int c : cs) { const double ns = chase_parallel_ns(bytes, 600000, c, std::max(1, trials), false); p.curve.push_back({static_cast<std::size_t>(c), ns}); best = std::min(best, ns); }
    p.ns_per_hop = best;
    for (const CachePoint& q : p.curve) if (q.ns <= 1.05 * best) { p.chains = static_cast<int>(q.bytes); break; }
    return p;
}

namespace {
// K NOPs between the loads of two independent chains (each chain is itself dependent from round to round).
template <int K>
double rob_round_ns(Node*& p0, Node*& p1, std::size_t iters) {
    Node *a = p0, *b = p1;
    const auto t0 = std::chrono::steady_clock::now();
    for (std::size_t i = 0; i < iters; ++i) {
        a = a->next;
        if constexpr (K > 0) asm volatile(".rept %c0\n\tnop\n\t.endr\n\t" : : "i"(K) : "memory");
        b = b->next;
    }
    const auto t1 = std::chrono::steady_clock::now();
    p0 = a; p1 = b;
    return std::chrono::duration<double, std::nano>(t1 - t0).count() / static_cast<double>(iters);
}
template <int... I>
double rob_dispatch(int idx, Node*& p0, Node*& p1, std::size_t iters, std::integer_sequence<int, I...>) {
    double r = 0; ((idx == I ? (r = rob_round_ns<(I == 0 ? 0 : 16 * I)>(p0, p1, iters), 0) : 0), ...); return r;
}
}  // namespace

RobProfile probe_rob(int trials) {
    RobProfile out;
    constexpr int kSteps = 53;                                                                                              // K = 0, 16, 32, ... 832
    const std::size_t n = (std::size_t(64) << 20) / sizeof(Node);
    void* raw = nullptr; if (posix_memalign(&raw, os_page(), n * sizeof(Node)) != 0) return out;
    std::unique_ptr<void, FreeDeleter> own(raw);
#ifdef MADV_HUGEPAGE
    madvise(raw, n * sizeof(Node), MADV_NOHUGEPAGE);
#endif
    Node* buf = static_cast<Node*>(raw);
    std::vector<std::size_t> idx(n); std::iota(idx.begin(), idx.end(), 0);
    std::mt19937_64 rng(99);
    for (std::size_t i = n - 1; i > 0; --i) std::swap(idx[i], idx[std::uniform_int_distribution<std::size_t>(0, i - 1)(rng)]);
    for (std::size_t i = 0; i < n; ++i) buf[idx[i]].next = &buf[idx[(i + 1) % n]];
    Node* p0 = &buf[idx[0]]; Node* p1 = &buf[idx[n / 2]];
    const std::size_t iters = 40000;
    std::vector<double> ns(kSteps, 1e18);
    for (int t = 0; t < std::max(1, trials); ++t)
        for (int s = 0; s < kSteps; ++s) ns[s] = std::min(ns[s], rob_dispatch(s, p0, p1, iters, std::make_integer_sequence<int, kSteps>{}));
    for (int s = 0; s < kSteps; ++s) out.curve.push_back({static_cast<std::size_t>(16 * s), ns[s]});
    {   // step detector: the largest rise from the mean of the 4 rounds before K to the mean of the 4 rounds from K on (robust to the slow drift of the plateau); accepted when it is above 6%
        double best_d = 0, best_rel = 0; int best_s = 0;
        for (int s = 4; s + 4 <= kSteps; ++s) {
            double b = 0, a = 0; for (int u = 0; u < 4; ++u) { b += ns[s - 1 - u]; a += ns[s + u]; } b /= 4; a /= 4;
            if (a - b > best_d) { best_d = a - b; best_rel = (a - b) / b; best_s = s; }
        }
        if (best_rel > 0.06) out.rob_uops = 16 * best_s;
    }
    asm volatile("" : : "r"(p0), "r"(p1) : "memory");
    return out;
}

L3Estimate estimate_l3_hinge(const std::vector<CachePoint>& curve, double l2_bytes) {
    L3Estimate d{8.0 * 1024 * 1024, 32.0 * 1024 * 1024, 16.0 * 1024 * 1024, false};
    if (curve.size() < 4) return d;
    const double max_ns = curve.back().ns, start = std::max(2.0 * 1024 * 1024, 2.0 * l2_bytes);
    double dram = 0; { const std::size_t k = std::min<std::size_t>(3, curve.size()); for (std::size_t i = curve.size() - k; i < curve.size(); ++i) dram += curve[i].ns; dram /= static_cast<double>(k); }
    std::vector<double> x, y;
    for (const CachePoint& s : curve) if (static_cast<double>(s.bytes) >= start && s.ns <= 0.92 * max_ns) { x.push_back(std::log2(static_cast<double>(s.bytes))); y.push_back(s.ns); }
    if (x.size() < 4) return d;
    double best_sse = 1e18, best_k = x[x.size() / 2], best_c = y[0], best_m = 0;
    for (std::size_t k = 1; k + 1 < x.size(); ++k) {
        const double knot = x[k]; double c = 0; for (std::size_t i = 0; i <= k; ++i) c += y[i]; c /= static_cast<double>(k + 1);   // flat L3 plateau
        double num = 0, den = 0; for (std::size_t i = k + 1; i < x.size(); ++i) { const double dx = x[i] - knot; num += dx * (y[i] - c); den += dx * dx; }
        const double m = den > 0 ? std::max(0.0, num / den) : 0.0;                                                                    // ramp through (knot, c)
        double sse = 0; for (std::size_t i = 0; i < x.size(); ++i) { const double e = y[i] - (c + m * std::max(0.0, x[i] - knot)); sse += e * e; }
        if (sse < best_sse) { best_sse = sse; best_k = knot; best_c = c; best_m = m; }
    }
    const double knee = std::pow(2.0, best_k);
    double sat_x = best_m > 0 ? best_k + (dram - best_c) / best_m : x.back();
    sat_x = std::clamp(sat_x, best_k, std::log2(static_cast<double>(curve.back().bytes)) + 1.0);
    const double sat = std::pow(2.0, sat_x);
    return {knee, sat, std::sqrt(knee * sat), true};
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
    cpu_set_t old; const bool pinned = sched_getaffinity(0, sizeof old, &old) == 0;       // pin the thread to the CPU it runs on (no migration between L3 slices / vCPUs mid-sweep), restored at the end
    if (const int cpu = sched_getcpu(); pinned && cpu >= 0) { cpu_set_t one; CPU_ZERO(&one); CPU_SET(cpu, &one); sched_setaffinity(0, sizeof one, &one); }
    const std::size_t dense_from = std::size_t(4) << 20;                                  // L3 spills here: steps of 1.10 instead of 1.35
    for (std::size_t bytes = os_page(); bytes <= max_bytes; bytes = std::max(bytes + os_page(), static_cast<std::size_t>(bytes * (bytes >= dense_from ? 1.10 : 1.35)))) {
        bytes &= ~std::size_t(63);
        const std::size_t hops = bytes > (8u << 20) ? 400'000 : 4'000'000;
        const double best = chase_latency_ns(bytes, hops, 5);                              // interference (hypervisor, neighbours) only adds latency: the minimum of 5 trials
        if (best > 0 && best < 1e17) r.curve.push_back({bytes, best});
    }
    if (pinned) sched_setaffinity(0, sizeof old, &old);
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
    // L3 is not a wall but a ramp: the hinge fit gives its window; the capacity is the geometric mean of the window
    const L3Estimate e = estimate_l3_hinge(r.curve, r.l2_bytes);
    if (e.ok) { r.l3_knee_bytes = e.knee_bytes; r.l3_sat_bytes = e.saturation_bytes; r.l3_bytes = e.midpoint_bytes; if (r.cliffs_found < 3) r.cliffs_found = 3; }
    return r;
}

}  // namespace logds::AGREE::coo::machine
