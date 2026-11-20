// probe_kernel_cost.cpp - times ONE case of a SIMD kernel (one process per timed case; run it pinned: taskset -c 0) and prints a CSV line:
//   kernel,params...,ns_per_call,useful_flops,working_set_bytes
// usage: probe_kernel_cost dot_rows <nnz> <n> <rows>          cells each dotting an A row with a random B row of length n (A, B: `rows` x n)
//        probe_kernel_cost csc <nrows> <row_nnz> <N> <grows>   output rows, each the sum of row_nnz scaled rows (length N) of G (`grows` rows) gathered through grow[]
//        probe_kernel_cost profile x x x                        prints the machine.conf lines of the op costs and the streaming-bandwidth curves (median of 5 runs each; run pinned), to append to config/machine.conf
//        probe_kernel_cost axpy <R> <N> <C>                    l1_workspace with one batch of R entries: W[ccol] += val * G[grow] over rows of length N (C distinct rows)
// The time is the minimum of 9 calls after 2 warm-up calls (the data stay in whatever cache level they fit). Compared with the model in python/.../kernel_descriptors/validate_costs.py.
#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

#include "logds/AGREE/computation_graph/components/nodes/ForeSum/kernels/csf_simd.hpp"
#include "logds/AGREE/hw/machine.hpp"
#include "logds/AGREE/computation_graph/components/nodes/ForeSum/kernels/sddmm/sddmm_simd.hpp"
#include <magic_enum/magic_enum.hpp>
#include "logds/AGREE/computation_graph/components/nodes/ForeSum/kernels/tspmm/tspmm_simd.hpp"

using Clock = std::chrono::steady_clock;
template <class F> static double min_ns(F f) {
    f(); f(); double best = 1e30;
    for (int i = 0; i < 9; ++i) { const auto t0 = Clock::now(); f(); const auto t1 = Clock::now(); best = std::min(best, std::chrono::duration<double, std::nano>(t1 - t0).count()); }
    return best;
}
static std::vector<float> rnd(std::size_t n, std::mt19937& g) { std::vector<float> v(n); std::uniform_real_distribution<float> u(-1.f, 1.f); for (auto& x : v) x = u(g); return v; }

int main(int argc, char** argv) {
    if (argc < 5) { std::fprintf(stderr, "usage: see the header of probe_kernel_cost.cpp\n"); return 2; }
    const std::string k = argv[1]; std::mt19937 g(7);
    if (k == "profile") {
        namespace M = logds::AGREE::coo::machine; namespace S = logds::AGREE::csf::simd;
        auto med = [](std::vector<double> v) { std::sort(v.begin(), v.end()); return v[v.size() / 2]; };
        for (int i = 0; i < M::kOpN; ++i) { std::vector<double> v; for (int r = 0; r < 5; ++r) v.push_back(S::op_ns(i, 2000000)); std::printf("param op_%s %.6g\n", std::string(magic_enum::enum_name(static_cast<M::OpKind>(i))).c_str(), med(v)); }
        for (int i = 0; i < M::Machine::kBwN; ++i) { const std::size_t b = std::size_t(1) << (M::Machine::kBwMinLog2 + i);
            std::vector<double> a, c; for (int r = 0; r < 5; ++r) { a.push_back(S::stream_gbs(0, b)); c.push_back(S::stream_gbs(1, b)); }
            std::printf("param bw_rd_%d %.6g\nparam bw_rw_%d %.6g\n", M::Machine::kBwMinLog2 + i, med(a), M::Machine::kBwMinLog2 + i, med(c)); }
        return 0;
    }
    auto arg = [&](int i) { return static_cast<std::size_t>(std::strtoull(argv[i], nullptr, 10)); };
    if (k == "dot_rows") {
        const std::size_t nnz = arg(2), n = arg(3), rows = arg(4);
        const auto A = rnd(rows * n, g), B = rnd(rows * n, g); std::vector<std::uint64_t> oa(nnz), ob(nnz); std::vector<float> out(nnz);
        for (std::size_t e = 0; e < nnz; ++e) { oa[e] = (e % rows) * n; ob[e] = (g() % rows) * n; }
        const double ns = min_ns([&] { logds::AGREE::coo::sddmm_simd::dot_rows(oa.data(), ob.data(), nnz, A.data(), B.data(), n, out.data()); });
        std::printf("dot_rows,%zu,%zu,%zu,%.1f,%.0f,%zu\n", nnz, n, rows, ns, 2.0 * nnz * n, 2 * rows * n * 4);
    } else if (k == "csc") {
        const std::size_t nrows = arg(2), rnnz = arg(3), N = arg(4), grows = arg(5), nnz = nrows * rnnz;
        const auto G = rnd(grows * N, g), val = rnd(nnz, g); std::vector<std::uint32_t> grow(nnz), src(nnz), optr(nrows + 1); std::vector<std::uint64_t> orow(nrows); std::vector<float> out(nrows * N);
        for (std::size_t e = 0; e < nnz; ++e) { grow[e] = static_cast<std::uint32_t>(g() % grows); src[e] = static_cast<std::uint32_t>(e); }
        for (std::size_t j = 0; j <= nrows; ++j) optr[j] = static_cast<std::uint32_t>(j * rnnz); for (std::size_t j = 0; j < nrows; ++j) orow[j] = j;
        const double ns = min_ns([&] { logds::AGREE::coo::tspmm_simd::csc(orow.data(), optr.data(), nrows, grow.data(), src.data(), val.data(), G.data(), N, out.data()); });
        std::printf("csc,%zu,%zu,%zu,%zu,%.1f,%.0f,%zu\n", nrows, rnnz, N, grows, ns, 2.0 * nnz * N, grows * N * 4);
    } else if (k == "axpy") {
        const std::size_t R = arg(2), N = arg(3), C = arg(4);
        const auto G = rnd(C * N, g), val = rnd(R, g); std::vector<std::uint32_t> grow(R), ccol(R); std::vector<float> W(C * N), out(C * N); const std::size_t bptr[2] = {0, R};
        for (std::size_t i = 0; i < R; ++i) { grow[i] = static_cast<std::uint32_t>(g() % C); ccol[i] = static_cast<std::uint32_t>(g() % C); }
        const double ns = min_ns([&] { logds::AGREE::coo::tspmm_simd::l1_workspace(grow.data(), ccol.data(), val.data(), bptr, 1, G.data(), N, C, W.data(), out.data()); });
        std::printf("axpy,%zu,%zu,%zu,%.1f,%.0f,%zu\n", R, N, C, ns, 2.0 * R * N, 2 * C * N * 4);
    } else { std::fprintf(stderr, "unknown kernel %s\n", k.c_str()); return 2; }
    return 0;
}
