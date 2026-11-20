// 3-point probe of l1_workspace / outer_rows / dense_reduce / sum_run: L1 (16 KB), DRAM long rows (64 MB), DRAM short rows (64 MB). prints kernel,point,params,ns_per_call,ws_bytes
#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <random>
#include <string>
#include <vector>
#include "logds/AGREE/computation_graph/components/nodes/ForeSum/kernels/tspmm/tspmm_simd.hpp"
#include "logds/AGREE/computation_graph/components/nodes/ForeSum/kernels/outer/outer_simd.hpp"
#include "logds/AGREE/computation_graph/components/nodes/ForeSum/kernels/star/star_simd.hpp"
using namespace logds::AGREE::coo;
using clk = std::chrono::steady_clock;
template <class F> double best(F f, int reps, double min_s) {   // median of reps, each repeating f until >= min_s
    std::vector<double> t;
    for (int r = 0; r < reps; ++r) { int n = 0; auto t0 = clk::now(); double el; do { f(); ++n; el = std::chrono::duration<double>(clk::now() - t0).count(); } while (el < min_s); t.push_back(el / n * 1e9); }
    std::sort(t.begin(), t.end()); return t[t.size() / 2];
}
static void* big(size_t b) { void* p = std::aligned_alloc(4096, (b + 4095) & ~size_t(4095)); std::memset(p, 1, b); return p; }
int main(int argc, char** argv) {
    std::string k = argv[1]; size_t a1 = atoll(argv[2]), a2 = argc > 3 ? atoll(argv[3]) : 0, a3 = argc > 4 ? atoll(argv[4]) : 0; double ns = 0, ws = 0;
    if (k == "outer") {   // nA rows of nB floats: out = nA*nB*4 B
        float* a = (float*)big(a1 * 4); float* b = (float*)big(a2 * 4); float* out = (float*)big(a1 * a2 * 4);
        ns = best([&] { outer_simd::outer_rows(a, a1, b, a2, out); asm volatile("" ::: "memory"); }, 7, 0.05); ws = double(a1 * a2 * 4);
    } else if (k == "dense_reduce") {   // ngroups runs of stride floats
        float* v = (float*)big(a1 * a2 * 4); double* o = (double*)big(a1 * 8);
        ns = best([&] { star_simd::dense_reduce(v, a1, a2, o); asm volatile("" ::: "memory"); }, 7, 0.05); ws = double(a1 * a2 * 4);
    } else if (k == "sum_run") {
        float* v = (float*)big(a1 * 4); volatile double s = 0;
        ns = best([&] { s = star_simd::sum_run(v, a1); }, 7, 0.05); ws = double(a1 * 4);
    } else if (k == "l1ws") {   // R entries, rows of N floats in G (C rows) and W (C rows), random
        size_t R = a1, N = a2, C = a3; std::mt19937 g(1);
        std::vector<uint32_t> grow(R), ccol(R); std::vector<float> val(R, 1.f); for (size_t i = 0; i < R; ++i) { grow[i] = g() % C; ccol[i] = g() % C; }
        std::vector<size_t> bptr = {0, R}; float* G = (float*)big(C * N * 4); float* W = (float*)big(C * N * 4); float* out = (float*)big(C * N * 4);
        ns = best([&] { tspmm_simd::l1_workspace(grow.data(), ccol.data(), val.data(), bptr.data(), 1, G, N, C, W, out); asm volatile("" ::: "memory"); }, 7, 0.05); ws = double(2 * C * N * 4);
    } else return 2;
    std::printf("%s,%zu %zu %zu,%.1f,%.0f\n", k.c_str(), a1, a2, a3, ns, ws);
}
