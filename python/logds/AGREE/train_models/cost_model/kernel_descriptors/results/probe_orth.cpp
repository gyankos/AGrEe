// Orthogonal micro-probes for the Gustavson model: each holds everything else at zero work and varies ONE dimension, so the constants are identified directly instead of regressed from collinear grid runs.
//   rowword W   : ns per ROW of {set one bit, scan W 64-bit words counting set bits (ctz-free popcount loop), clear them}   -> bitmap teardown curve over W (W=0 is the bare row loop)
//   acc    N    : ns per FLOP of random `acc[col] += 1` (accumulate only), acc = N floats                                              -> accumulator curve over its size (bitmap rows)
//   mispred     : ns per mispredicted branch (data-dependent p=0.5 vs p=0)
//   acc2   N    : ns per FLOP of random `if (mark[col] != stamp) {mark[col] = stamp; list.push(col); acc[col] = v;} else acc[col] += v` on acc[N] + mark[N]  -> workspace curve of list rows
// usage: probe_orth <rowword|acc|acc2>   prints "<kind> <size> <ns>" lines
#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>
using clk = std::chrono::steady_clock;
template <class F> double med(F f, int reps = 7) { std::vector<double> t; for (int r = 0; r < reps; ++r) t.push_back(f()); std::sort(t.begin(), t.end()); return t[reps / 2]; }
int main(int, char** argv) {
    std::string k = argv[1];
    if (k == "mispred") {   // ns per branch MISPREDICT: a data-dependent branch taken with probability p (p=0.5: mispredicts ~half the time) minus the same loop at p=0, divided by the mispredict count (0.5/iteration)
        const size_t n = size_t(1) << 20; std::vector<std::uint8_t> r(n), z(n, 0); std::mt19937 g(5); for (auto& x : r) x = g() & 1; std::vector<float> a(256, 0.f);
        auto pass = [&](const std::vector<std::uint8_t>& p) { return med([&] { auto t0 = clk::now(); float s = 0; for (size_t i = 0; i < n; ++i) { if (p[i]) s += a[i & 255] * 1.0001f + 1.f; else s -= 1.f; a[(i * 7) & 255] = s; } asm volatile("" ::"m"(a) : "memory"); return std::chrono::duration<double, std::nano>(clk::now() - t0).count() / n; }, 9); };
        std::printf("mispred 1 %.3f\n", std::max(0.0, (pass(r) - pass(z)) / 0.5)); return 0;
    }
    if (k == "rowword") {
        for (size_t W : {0, 4, 16, 64, 256, 1024, 4096, 16384, 65536}) {
            const size_t M = std::max<size_t>(200, (size_t(1) << 24) / (W + 16)); std::vector<std::uint64_t> bm(std::max<size_t>(W, 1), 0); std::vector<std::int32_t> orp(M + 1, 0);
            double ns = med([&] { auto t0 = clk::now(); for (size_t i = 0; i < M; ++i) { if (W) bm[(i * 7) % W] |= 1ULL << (i & 63); std::size_t c = 0; for (size_t w = 0; w < W; ++w) { std::uint64_t b = bm[w]; while (b) { ++c; b &= b - 1; } bm[w] = 0; } orp[i + 1] = orp[i] + int(c); } asm volatile("" ::"m"(orp) : "memory"); return std::chrono::duration<double, std::nano>(clk::now() - t0).count() / M; });
            std::printf("rowword %zu %.2f\n", W, ns);
        }
    } else {
        const bool two = k == "acc2";
        for (int lg = 8; lg <= 24; lg += 2) {
            const size_t N = size_t(1) << lg, F = 200, M = std::max<size_t>(200, (size_t(1) << 22) / F); std::vector<float> acc(N, 0.f); std::vector<std::int32_t> mark(two ? N : 1, 0), list(F); std::vector<std::int32_t> cols(M * F); std::mt19937 g(42);
            for (auto& c : cols) c = g() % N;
            std::int32_t stamp = 0;
            double ns = med([&] {
                auto t0 = clk::now();
                for (size_t i = 0; i < M; ++i) {
                    const std::int32_t* rc = cols.data() + i * F; ++stamp; size_t cnt = 0;
                    if (!two) { for (size_t f = 0; f < F; ++f) acc[rc[f]] += 1.f; }      // accumulate only: the clear / extraction is per DISTINCT output entry in the kernel (the out coefficient), not per flop
                    else { for (size_t f = 0; f < F; ++f) { const std::int32_t j = rc[f]; if (mark[j] != stamp) { mark[j] = stamp; list[cnt++] = j; acc[j] = 1.f; } else acc[j] += 1.f; } for (size_t q = 0; q < cnt; ++q) acc[list[q]] = 0.f; }
                }
                asm volatile("" ::"m"(acc) : "memory"); return std::chrono::duration<double, std::nano>(clk::now() - t0).count() / double(M * F); }, 5);
            std::printf("%s %zu %.3f\n", k.c_str(), N, ns);
        }
    }
}
