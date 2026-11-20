// Clone of spgemm::multiply's BITMAP numeric rows (spgemm.cpp numeric_row, use_bitmap branch) on synthetic CSR inputs, with the real loop's pieces switched on cumulatively so each one's cost is a DIFFERENCE:
//   V0 row_flops pre-pass only (walks the A row and brp[k+1]-brp[k], as the real numeric loop does for every row)
//   V1 + accumulate loop      (acc[j] += a*bv[q]; bits[j>>6] |= 1<<(j&63), branch-free)
//   V2 + word scan, clear bits only (no extraction)
//   V3 + extraction           (per word: if(!word) continue; per set bit: ctz, ok[c]=base+j, ov[c]=acc[j], acc[j]=0) into a PRE-ALLOCATED, already-touched output buffer
//   V4 same as V3 but the output buffer is freshly allocated (malloc -> mmap, first-touch page faults) per repetition, like Coo::uninitialised inside the timed region
// usage: probe_bitmap_clone M K N ra rb   -> prints one line: ns per row for each variant + flops, nnzC
#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>
using clk = std::chrono::steady_clock;
int main(int, char** a) {
    const std::int64_t M = atoll(a[1]), K = atoll(a[2]), N = atoll(a[3]), ra = atoll(a[4]), rb = atoll(a[5]); std::mt19937_64 g(3);
    auto csr = [&](std::int64_t R, std::int64_t C, std::int64_t per, std::vector<std::uint32_t>& rp, std::vector<std::uint32_t>& col, std::vector<float>& val) {
        rp.assign(R + 1, 0); std::vector<std::uint32_t> row;
        for (std::int64_t r = 0; r < R; ++r) { row.resize(per); for (auto& x : row) x = g() % C; std::sort(row.begin(), row.end()); row.erase(std::unique(row.begin(), row.end()), row.end()); for (auto c : row) { col.push_back(c); val.push_back(1.f); } rp[r + 1] = col.size(); }
    };
    std::vector<std::uint32_t> arp, acol, brp, bcol; std::vector<float> av, bv; csr(M, K, ra, arp, acol, av); csr(K, N, rb, brp, bcol, bv);
    const std::size_t W = (N + 63) >> 6; std::vector<std::uint64_t> bits(W, 0); std::vector<float> acc(N, 0.f);
    std::size_t flops = 0; for (std::int64_t i = 0; i < M; ++i) for (auto p = arp[i]; p < arp[i + 1]; ++p) flops += brp[acol[p] + 1] - brp[acol[p]];
    std::size_t nnzC = 0; { std::vector<std::uint64_t> b2(W, 0); for (std::int64_t i = 0; i < M; ++i) { for (auto p = arp[i]; p < arp[i + 1]; ++p) for (auto q = brp[acol[p]]; q < brp[acol[p] + 1]; ++q) b2[bcol[q] >> 6] |= 1ULL << (bcol[q] & 63); for (auto& w : b2) { nnzC += __builtin_popcountll(w); w = 0; } } }
    std::vector<std::uint64_t> ok0(nnzC + 1); std::vector<float> ov0(nnzC + 1); std::memset(ok0.data(), 1, ok0.size() * 8); std::memset(ov0.data(), 1, ov0.size() * 4);
    auto run = [&](int variant) {
        std::uint64_t* ok = ok0.data(); float* ov = ov0.data(); std::uint64_t* fk = nullptr; float* fv = nullptr;
        if (variant == 4) { fk = (std::uint64_t*)std::malloc(nnzC * 8 + 8); fv = (float*)std::malloc(nnzC * 4 + 8); ok = fk; ov = fv; }
        auto t0 = clk::now(); std::size_t sink = 0, off = 0;
        for (std::int64_t i = 0; i < M; ++i) {
            std::size_t f = 0; for (auto p = arp[i]; p < arp[i + 1]; ++p) f += brp[acol[p] + 1] - brp[acol[p]]; sink += f;
            if (variant == 0) continue;
            for (auto p = arp[i]; p < arp[i + 1]; ++p) { const std::uint32_t k = acol[p]; const float x = av[p]; for (auto q = brp[k]; q < brp[k + 1]; ++q) { const std::uint32_t j = bcol[q]; acc[j] += x * bv[q]; bits[j >> 6] |= std::uint64_t{1} << (j & 63); } }
            if (variant == 1) { std::fill(bits.begin(), bits.end(), 0); std::fill(acc.begin(), acc.end(), 0.f); continue; }   // V1 keeps the invariant (bits, acc zero) without extraction cost: bulk clear
            std::size_t c = 0;
            for (std::size_t w = 0; w < W; ++w) {
                std::uint64_t word = bits[w];
                if (variant == 2) { c += __builtin_popcountll(word); bits[w] = 0; continue; }
                if (!word) continue; bits[w] = 0;
                while (word) { const std::uint32_t j = (w << 6) + __builtin_ctzll(word); word &= word - 1; ok[off + c] = (std::uint64_t)i * N + j; ov[off + c] = acc[j]; acc[j] = 0.f; ++c; }
            }
            if (variant == 2) std::fill(acc.begin(), acc.end(), 0.f);
            off += c; sink += c;
        }
        double ns = std::chrono::duration<double, std::nano>(clk::now() - t0).count(); asm volatile("" ::"r"(sink) : "memory"); std::free(fk); std::free(fv); return ns / M;
    };
    double r[5]; for (int v = 0; v < 5; ++v) { std::vector<double> t; for (int rep = 0; rep < 7; ++rep) t.push_back(run(v)); std::sort(t.begin(), t.end()); r[v] = t[3]; }
    std::printf("M=%ld N=%ld ra=%ld rb=%ld flops/row=%.0f nnzC/row=%.0f | ns/row V0 %.0f V1 %.0f V2 %.0f V3 %.0f V4 %.0f\n", M, N, ra, rb, double(flops) / M, double(nnzC) / M, r[0], r[1], r[2], r[3], r[4]);
}
