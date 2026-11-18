// probe_gated.cpp - does a row-panel ("blocked") gated block pay?  One layer of the gated MLP, std kernels only (no tape):
//     u = a.Wu + bu ; su = sigmoid(u) ; v = a.Wv + bv ; sv = tanh(v) ; x1 = x0 + su * sv * a
// BASELINE = what the JIT graph executes today: chain(Linear+Sigmoid) | chain(Linear+Tanh) | SumProd, each a pass over whole [B, H] arrays
//            (GEMM into a shared scratch, epilogue sweep, then the n-ary x + s*t*a sweep; backward: prod grads, act grads, 4 GEMMs).
// BLOCKED  = the same kernels run per row panel of P rows (scratch of P x H floats, L2-hot): GEMM, epilogue, product and sum while the panel is in cache.
// Prints forward and forward+backward medians (single thread) and the max relative difference between the two paths.
//   probe_gated [B=8192] [H=128] [panels="64,128,256,512,1024"] [min_time=0.5]
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <sstream>
#include <vector>

#include "logds/AGREE/computation_graph/components/nodes/maths/dense_kernels.hpp"
#include "logds/AGREE/computation_graph/components/nodes/maths/simd_kernels.hpp"

using namespace logds::AGREE;
using clk = std::chrono::steady_clock;
using Vec = std::vector<float>;

struct Layer {
    std::size_t B, H;
    Vec a, x0, Wu, Wv, bu, bv;
    // forward results
    Vec S, T, out, scratch;
    // backward
    Vec up, gs, gt, dU, dV, da, dx0, dWu, dWv, dbu, dbv;
};

static void colsum_acc(const float* x, std::size_t rows, std::size_t cols, float* out, bool first) {
    if (first) std::fill(out, out + cols, 0.f);
    for (std::size_t r = 0; r < rows; ++r) for (std::size_t c = 0; c < cols; ++c) out[c] += x[r * cols + c];
}

static void forward_base(Layer& L) {
    const std::size_t B = L.B, H = L.H;
    kernels::sgemm(false, false, B, H, H, L.a.data(), L.Wu.data(), L.scratch.data(), 0.f);
    simd::sigmoid_bias_range(L.scratch.data(), L.bu.data(), L.S.data(), B, H);
    kernels::sgemm(false, false, B, H, H, L.a.data(), L.Wv.data(), L.scratch.data(), 0.f);
    simd::tanh_bias_range(L.scratch.data(), L.bv.data(), L.T.data(), B, H);
    const float* f[3] = {L.S.data(), L.T.data(), L.a.data()};
    simd::sum_prod_range(L.x0.data(), f, 3, L.out.data(), B * H);
}

static void forward_panels(Layer& L, std::size_t P) {
    const std::size_t B = L.B, H = L.H;
    for (std::size_t r0 = 0; r0 < B; r0 += P) {
        const std::size_t m = std::min(P, B - r0); const std::size_t o = r0 * H;
        kernels::sgemm(false, false, m, H, H, L.a.data() + o, L.Wu.data(), L.scratch.data(), 0.f);
        simd::sigmoid_bias_range(L.scratch.data(), L.bu.data(), L.S.data() + o, m, H);
        kernels::sgemm(false, false, m, H, H, L.a.data() + o, L.Wv.data(), L.scratch.data(), 0.f);
        simd::tanh_bias_range(L.scratch.data(), L.bv.data(), L.T.data() + o, m, H);
        const float* f[3] = {L.S.data() + o, L.T.data() + o, L.a.data() + o};
        simd::sum_prod_range(L.x0.data() + o, f, 3, L.out.data() + o, m * H);
    }
}

static void backward_base(Layer& L) {
    const std::size_t B = L.B, H = L.H, n = B * H;
    const float* in[3] = {L.S.data(), L.T.data(), L.a.data()}; float* gr[3] = {L.gs.data(), L.gt.data(), L.da.data()}; const bool ow[3] = {true, true, true};
    simd::prod_grad_acc_all_range(L.up.data(), in, 3, gr, ow, n, 0.f, false);
    std::copy(L.up.begin(), L.up.end(), L.dx0.begin());
    simd::sigmoid_grad_acc_range(L.S.data(), L.gs.data(), L.dU.data(), n, 0.f, false, true);
    kernels::sgemm(true, false, H, H, B, L.a.data(), L.dU.data(), L.dWu.data(), 0.f); colsum_acc(L.dU.data(), B, H, L.dbu.data(), true);
    kernels::sgemm(false, true, B, H, H, L.dU.data(), L.Wu.data(), L.da.data(), 1.f);
    simd::tanh_grad_acc_range(L.T.data(), L.gt.data(), L.dV.data(), n, 0.f, false, true);
    kernels::sgemm(true, false, H, H, B, L.a.data(), L.dV.data(), L.dWv.data(), 0.f); colsum_acc(L.dV.data(), B, H, L.dbv.data(), true);
    kernels::sgemm(false, true, B, H, H, L.dV.data(), L.Wv.data(), L.da.data(), 1.f);
}

static void backward_panels(Layer& L, std::size_t P) {
    const std::size_t B = L.B, H = L.H;
    for (std::size_t r0 = 0; r0 < B; r0 += P) {
        const std::size_t m = std::min(P, B - r0), o = r0 * H, n = m * H; const bool first = r0 == 0;
        const float* in[3] = {L.S.data() + o, L.T.data() + o, L.a.data() + o}; float* gr[3] = {L.gs.data(), L.gt.data(), L.da.data() + o}; const bool ow[3] = {true, true, true};
        simd::prod_grad_acc_all_range(L.up.data() + o, in, 3, gr, ow, n, 0.f, false);                 // gs, gt: panel scratch (L2-hot); da: the direct term
        std::copy(L.up.begin() + o, L.up.begin() + o + n, L.dx0.begin() + o);
        simd::sigmoid_grad_acc_range(L.S.data() + o, L.gs.data(), L.dU.data(), n, 0.f, false, true);
        simd::tanh_grad_acc_range(L.T.data() + o, L.gt.data(), L.dV.data(), n, 0.f, false, true);
        kernels::sgemm(true, false, H, H, m, L.a.data() + o, L.dU.data(), L.dWu.data(), first ? 0.f : 1.f); colsum_acc(L.dU.data(), m, H, L.dbu.data(), first);
        kernels::sgemm(true, false, H, H, m, L.a.data() + o, L.dV.data(), L.dWv.data(), first ? 0.f : 1.f); colsum_acc(L.dV.data(), m, H, L.dbv.data(), first);
        kernels::sgemm(false, true, m, H, H, L.dU.data(), L.Wu.data(), L.da.data() + o, 1.f);
        kernels::sgemm(false, true, m, H, H, L.dV.data(), L.Wv.data(), L.da.data() + o, 1.f);
    }
}

template <class F> static double median_ms(F&& f, double min_time) {
    for (int i = 0; i < 3; ++i) f();
    std::vector<double> ts; double tot = 0;
    while (!(tot >= min_time && ts.size() >= 7) && ts.size() < 20000) { const auto t0 = clk::now(); f(); const double d = std::chrono::duration<double, std::milli>(clk::now() - t0).count(); ts.push_back(d); tot += d / 1e3; }
    std::sort(ts.begin(), ts.end()); return ts[ts.size() / 2];
}
// interleaved A/B timing (A, B, A, B, ...): drift and noise of the machine hit both paths alike. returns {median A, median B}
template <class FA, class FB> static std::pair<double, double> median_ab(FA&& fa, FB&& fb, double min_time) {
    for (int i = 0; i < 3; ++i) { fa(); fb(); }
    std::vector<double> ta, tb; double tot = 0;
    while (!(tot >= min_time && ta.size() >= 15) && ta.size() < 20000) {
        auto t0 = clk::now(); fa(); const double a = std::chrono::duration<double, std::milli>(clk::now() - t0).count();
        t0 = clk::now(); fb(); const double b = std::chrono::duration<double, std::milli>(clk::now() - t0).count();
        ta.push_back(a); tb.push_back(b); tot += (a + b) / 1e3;
    }
    std::sort(ta.begin(), ta.end()); std::sort(tb.begin(), tb.end()); return {ta[ta.size() / 2], tb[tb.size() / 2]};
}
static double maxrel(const Vec& a, const Vec& b) { double m = 0, s = 0; for (std::size_t i = 0; i < a.size(); ++i) { m = std::max(m, (double)std::fabs(a[i] - b[i])); s = std::max(s, (double)std::fabs(a[i])); } return m / std::max(s, 1e-30); }

int main(int argc, char** argv) {
    const std::size_t B = argc > 1 ? std::atol(argv[1]) : 8192, H = argc > 2 ? std::atol(argv[2]) : 128; const double mt = argc > 4 ? std::atof(argv[4]) : 0.5;
    std::vector<std::size_t> Ps; { std::stringstream ss(argc > 3 ? argv[3] : "64,128,256,512,1024"); std::string t; while (std::getline(ss, t, ',')) Ps.push_back(std::stoul(t)); }
    std::mt19937 g(1); std::normal_distribution<float> N(0.f, 1.f);
    Layer L; L.B = B; L.H = H; auto fill = [&](Vec& v, std::size_t n, float s) { v.resize(n); for (auto& x : v) x = N(g) * s; };
    fill(L.a, B * H, 0.5f); fill(L.x0, B * H, 0.5f); fill(L.Wu, H * H, 1.f / std::sqrt((float)H)); fill(L.Wv, H * H, 1.f / std::sqrt((float)H)); fill(L.bu, H, 0.1f); fill(L.bv, H, 0.1f); fill(L.up, B * H, 0.1f);
    for (Vec* v : {&L.S, &L.T, &L.out, &L.gs, &L.gt, &L.dU, &L.dV, &L.da, &L.dx0}) v->assign(B * H, 0.f);
    L.scratch.assign(B * H, 0.f); for (Vec* v : {&L.dWu, &L.dWv}) v->assign(H * H, 0.f); for (Vec* v : {&L.dbu, &L.dbv}) v->assign(H, 0.f);
    std::printf("gated block B=%zu H=%zu  (gemm: %s)  forward %.2f MFLOP, backward %.2f MFLOP\n", B, H, kernels::gemm_provider(), 4.0 * B * H * H / 1e6, 8.0 * B * H * H / 1e6);
    forward_base(L); backward_base(L); const Vec out0 = L.out, da0 = L.da, dWu0 = L.dWu, dbv0 = L.dbv;
    std::printf("(medians of interleaved baseline / panel runs, single thread)\n");
    for (auto P : Ps) {
        if (P > B) continue;
        std::fill(L.da.begin(), L.da.end(), 0.f);
        forward_panels(L, P); backward_panels(L, P);
        const double df = maxrel(L.out, out0), dd = std::max({maxrel(L.da, da0), maxrel(L.dWu, dWu0), maxrel(L.dbv, dbv0)});
        const auto [fb, fp] = median_ab([&] { forward_base(L); }, [&] { forward_panels(L, P); }, mt);
        const auto [bb, bp] = median_ab([&] { backward_base(L); }, [&] { backward_panels(L, P); }, mt);
        std::printf("panel %-6zu fwd %8.4f -> %8.4f ms (%5.2fx)  bwd %8.4f -> %8.4f ms (%5.2fx)  fwd+bwd %5.2fx   max rel diff fwd %.1e bwd %.1e\n", P, fb, fp, fb / fp, bb, bp, bb / bp, (fb + bb) / (fp + bp), df, dd);
    }
}
