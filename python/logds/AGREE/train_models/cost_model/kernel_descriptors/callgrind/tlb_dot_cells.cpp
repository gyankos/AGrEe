// exact data-TLB miss count of one DotCellsVec call: replays the kernel's gather address stream (A and B element loads,
// L cells x n contraction steps per block) through a two-level set-associative LRU TLB. Page size, entries, ways are arguments.
// usage: tlb_dot_cells nnz n W arand [page=4096 l1_entries=64 l1_ways=4 l2_entries=2048 l2_ways=16 lanes=8]
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>
struct Tlb { std::size_t sets, ways; std::vector<uint64_t> tag; std::vector<uint64_t> age; uint64_t clk = 0;
  Tlb(std::size_t entries, std::size_t w) : sets(entries / w), ways(w), tag(entries, ~0ull), age(entries, 0) {}
  bool access(uint64_t page) { const std::size_t s = page % sets; uint64_t* t = &tag[s * ways]; uint64_t* a = &age[s * ways]; ++clk; std::size_t victim = 0;
    for (std::size_t i = 0; i < ways; ++i) { if (t[i] == page) { a[i] = clk; return true; } if (a[i] < a[victim]) victim = i; } t[victim] = page; a[victim] = clk; return false; } };
int main(int argc, char** argv) {
  const std::size_t nnz = std::atol(argv[1]), n = std::atol(argv[2]), W = std::atol(argv[3]); const bool arand = std::atoi(argv[4]) == 1;
  const uint64_t page = argc > 5 ? std::atol(argv[5]) : 4096; const std::size_t e1 = argc > 6 ? std::atol(argv[6]) : 64, w1 = argc > 7 ? std::atol(argv[7]) : 4, e2 = argc > 8 ? std::atol(argv[8]) : 2048, w2 = argc > 9 ? std::atol(argv[9]) : 16, L = argc > 10 ? std::atol(argv[10]) : 8;
  std::mt19937 g(1); std::vector<uint64_t> oa(nnz), ob(nnz); for (std::size_t e = 0; e < nnz; ++e) { oa[e] = arand ? g() % W : e % W; ob[e] = g() % W; }
  const uint64_t baseB = ((n * W * 4 + page - 1) / page + 1) * page; Tlb t1(e1, w1), t2(e2, w2); uint64_t acc = 0, m1 = 0, m2 = 0;
  auto touch = [&](uint64_t addr) { const uint64_t p = addr / page; ++acc; if (!t1.access(p)) { ++m1; if (!t2.access(p)) ++m2; } };
  for (std::size_t e = 0; e + L <= nnz; e += L)
    for (std::size_t t = 0; t < n; ++t) for (std::size_t q = 0; q < L; ++q) { touch((oa[e + q] + t * W) * 4); touch(baseB + (ob[e + q] + t * W) * 4); }
  std::printf("%llu %llu %llu\n", (unsigned long long)acc, (unsigned long long)m1, (unsigned long long)m2);
}
