// probe_window.cpp - cost of one run start as a function of the forward GAP between the end of the previous run and the start of the next one (monotone sequence), against random starts.
// usage: probe_window <span bytes>   (the buffer the starts are spread over: L1-resident ... far beyond the last-level cache; a start sequence that outruns the buffer wraps)
// Run pinned (taskset -c 0). Prints `gap <bytes> <ns per run>` and `random 0 <ns per run>`; calibrate_window.py turns the curve into machine.conf `seq_window_bytes`.
// Each run reads kRun bytes (every cache line once, independent loads like the gather kernels); the buffer is far larger than the last-level cache; the start sequence is precomputed so every case runs the same loop.
#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>
int main(int argc, char** argv) {
    const std::size_t kBuf = argc > 1 ? std::strtoull(argv[1], nullptr, 10) : (std::size_t(512) << 20); constexpr std::size_t kRun = 256, kK = 1 << 17; std::mt19937_64 g(5);
    std::uint64_t* buf = static_cast<std::uint64_t*>(std::aligned_alloc(4096, (kBuf + 4095) / 4096 * 4096)); for (std::size_t i = 0; i < kBuf / 8; ++i) buf[i] = g();
    auto run = [&](const std::vector<std::uint32_t>& st) {
        double best = 1e30;
        for (int r = 0; r < 15; ++r) {
            std::uint64_t acc = 0; const auto t0 = std::chrono::steady_clock::now();
            for (const std::uint32_t s : st) { const std::uint64_t* p = reinterpret_cast<const std::uint64_t*>(reinterpret_cast<const char*>(buf) + s); for (std::size_t o = 0; o < kRun / 8; o += 8) acc += p[o]; }
            const auto t1 = std::chrono::steady_clock::now(); asm volatile("" ::"r"(acc)); best = std::min(best, std::chrono::duration<double, std::nano>(t1 - t0).count() / double(st.size()));
        }
        return best;
    };
    std::vector<std::uint32_t> st(kK); const std::size_t span = kBuf - kRun;
    const std::size_t gaps[] = {0, 64, 128, 256, 512, 1024, 2048, 4096, 8192, 16384, 65536}; constexpr int kG = 11, kRounds = 3;
    double best[kG + 1]; std::fill(best, best + kG + 1, 1e30);
    for (int round = 0; round < kRounds; ++round) {                                  // interleaved rounds, minimum per point: a frequency / thermal drift hits every point alike
        for (int i = 0; i < kG; ++i) {
            std::size_t pos = 0; for (auto& s : st) { s = static_cast<std::uint32_t>(pos); pos = (pos + kRun + gaps[i]) % span; pos &= ~std::size_t(63); }
            best[i] = std::min(best[i], run(st));
        }
        for (auto& s : st) s = static_cast<std::uint32_t>((g() % (span / 64)) * 64);
        best[kG] = std::min(best[kG], run(st));
    }
    for (int i = 0; i < kG; ++i) std::printf("gap %zu %.3f\n", gaps[i], best[i]);
    std::printf("random 0 %.3f\n", best[kG]);
}
