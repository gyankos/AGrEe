// probe_dense_direct.cpp - NdVec::einsum on random dense tensors vs the bare sgemm calls it should reduce to. Usage: probe_dense_direct <M> <g> <R>   (A: M x g, P1: g x R, P2: R x R)
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>
#include "logds/AGREE/computation_graph/components/nodes/maths/dense_kernels.hpp"
#include "logds/AGREE/computation_graph/operands/backends/std/nd_vec_tensor.hpp"
using namespace logds::AGREE;
using clk = std::chrono::steady_clock;
template <class F> static double med_ms(F&& f, int reps = 5) { f(); std::vector<double> t; for (int i = 0; i < reps; ++i) { auto a = clk::now(); f(); t.push_back(std::chrono::duration<double, std::milli>(clk::now() - a).count()); } std::sort(t.begin(), t.end()); return t[t.size() / 2]; }
int main(int argc, char** argv) {
    const long M = std::atol(argv[1]), g = std::atol(argv[2]), R = std::atol(argv[3]);
    std::mt19937 rng(1); std::uniform_real_distribution<float> u(-1, 1);
    NdVec A(IntShape{M, g}), P1(IntShape{g, R}), P2(IntShape{R, R});
    for (long i = 0; i < M * g; ++i) A.values().data()[i] = u(rng);
    for (long i = 0; i < g * R; ++i) P1.values().data()[i] = u(rng);
    for (long i = 0; i < R * R; ++i) P2.values().data()[i] = u(rng);
    std::vector<float> P12(static_cast<std::size_t>(g * R));
    std::vector<float> C(static_cast<std::size_t>(M * R));
    std::printf("M=%ld g=%ld R=%ld  provider=%s\n", M, g, R, kernels::gemm_provider());
    std::printf("  NdVec::einsum(\"ag,gy,yz->az\", sparse mask 0)       %.2f ms\n", med_ms([&] { NdVec y = NdVec::einsum("ag,gy,yz->az", {A, P1, P2}, 0u); (void)y; }));
    {   // interleaved A/B of the cached compiled program vs the interpreted path, several rounds (the host is noisy: only same-process alternation is comparable)
        std::vector<double> ta, tb;
        for (int round = 0; round < 15; ++round) for (int mode = 0; mode < 2; ++mode) {
            NdVec::set_dense_program(mode == 1);
            const int N = 2000; const auto a = clk::now();
            for (int i = 0; i < N; ++i) { NdVec y = NdVec::einsum("ag,gy,yz->az", {A, P1, P2}, 0u); (void)y; }
            (mode ? tb : ta).push_back(std::chrono::duration<double, std::micro>(clk::now() - a).count() / N);
        }
        std::sort(ta.begin(), ta.end()); std::sort(tb.begin(), tb.end());
        std::printf("  interpreted %.2f us | compiled %.2f us  (median of 15 interleaved rounds x 2000 calls; min %.2f vs %.2f)\n", ta[7], tb[7], ta[0], tb[0]);
        NdVec::set_dense_program(true);
    }
    std::printf("  bare: sgemm(P1,P2) + sgemm(A,P12) into a reused C     %.2f ms\n", med_ms([&] { kernels::sgemm(false, false, g, R, R, P1.values().data(), P2.values().data(), P12.data(), 0.f); kernels::sgemm(false, false, M, R, g, A.values().data(), P12.data(), C.data(), 0.f); }));
    std::printf("  bare + fresh output allocation each call              %.2f ms\n", med_ms([&] { std::vector<float> Cn(static_cast<std::size_t>(M * R)); kernels::sgemm(false, false, g, R, R, P1.values().data(), P2.values().data(), P12.data(), 0.f); kernels::sgemm(false, false, M, R, g, A.values().data(), P12.data(), Cn.data(), 0.f); }));
    std::printf("  bare, left-to-right (A P1) P2, fresh buffers          %.2f ms\n", med_ms([&] { std::vector<float> T(static_cast<std::size_t>(M * R)), Cn(static_cast<std::size_t>(M * R)); kernels::sgemm(false, false, M, R, g, A.values().data(), P1.values().data(), T.data(), 0.f); kernels::sgemm(false, false, M, R, R, T.data(), P2.values().data(), Cn.data(), 0.f); }));
}
