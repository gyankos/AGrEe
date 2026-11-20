// ns per std::sort of a list made of `ra` ascending runs of length `rb` (the touched-column list of one Gustavson list row: one sorted CSR row of B per A non-zero), copy cost subtracted.
// prints "rb ra ns" for rb in {2,8,32,128,512}, ra in 1,2,4,.. with ra*rb <= 16384
#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <random>
#include <vector>
using clk = std::chrono::steady_clock;
int main(int argc, char** argv) {
    std::uint32_t range = argc > 1 ? std::strtoul(argv[1], nullptr, 10) : (1u << 22); std::mt19937 g(7);
    for (int rb : {2, 8, 32, 128, 512}) for (int ra = 1; ra * rb <= 16384; ra *= 2) {
        const int n = ra * rb, sets = std::max(8, (1 << 18) / n); std::vector<std::vector<std::uint32_t>> src(sets, std::vector<std::uint32_t>(n)); std::vector<std::uint32_t> w(n);
        for (auto& v : src) for (int r = 0; r < ra; ++r) { for (int i = 0; i < rb; ++i) v[r * rb + i] = g() % range; std::sort(v.begin() + r * rb, v.begin() + (r + 1) * rb); }
        auto pass = [&](bool sort) { auto t0 = clk::now(); for (auto& v : src) { std::copy(v.begin(), v.end(), w.begin()); if (sort) std::sort(w.begin(), w.end()); asm volatile("" ::"r"(w.data()) : "memory"); } return std::chrono::duration<double, std::nano>(clk::now() - t0).count() / sets; };
        std::vector<double> d; for (int r = 0; r < 7; ++r) { double a = pass(true), b = pass(false); d.push_back(std::max(0.0, a - b)); }
        std::sort(d.begin(), d.end()); std::printf("%d %d %.1f\n", rb, ra, d[3]);
    }
}
