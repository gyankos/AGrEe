// bench_equation_ab.cpp - A/B timing of the einsum entry points: text API (compiles/looks up the equation per call) vs the pre-compiled Equation API (new tree only: -DAB_EQ).
// Warm calls (plan cache on); per case the minimum of 25 batches of N calls, microseconds per call. Build the same file against the old and the new tree.
// Usage: bench_equation_ab [N]   (run pinned: taskset -c 0)
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <string>
#include <vector>
#include "logds/AGREE/computation_graph/operands/intermediate/sparse_coo.hpp"
#include "logds/AGREE/computation_graph/components/nodes/ForeSum/kernels/sparse_coo_kernels.hpp"
#include "logds/AGREE/computation_graph/components/nodes/ForeSum/sparse_dispatch.hpp"
#include "logds/AGREE/computation_graph/operands/backends/std/nd_vec_tensor.hpp"
using namespace logds::AGREE;
using clk = std::chrono::steady_clock;

template <class F> static double per_call_us(int N, F&& f) {
    for (int i = 0; i < 20; ++i) f();   // warm: plan cache, program cache, CSF index
    std::vector<double> t;
    for (int b = 0; b < 25; ++b) {
        const auto a = clk::now();
        for (int i = 0; i < N; ++i) f();
        t.push_back(std::chrono::duration<double, std::micro>(clk::now() - a).count() / N);
    }
    std::sort(t.begin(), t.end());
    return t[0];   // the minimum over batches: scheduler / VM noise only ever adds time
}
static coo::Coo rand_coo(const coo::Dims& dims, std::size_t nnz, std::mt19937& g) {
    std::uint64_t numel = 1;
    for (auto d : dims) numel *= static_cast<std::uint64_t>(d);
    std::vector<std::uint64_t> k(nnz);
    std::vector<float> v(nnz);
    std::uniform_real_distribution<float> U(0.5f, 1.5f);
    for (std::size_t i = 0; i < nnz; ++i) { k[i] = g() % numel; v[i] = U(g); }
    return coo::Coo::from_keys(dims, k, v);
}
static std::vector<float> rand_dense(std::size_t n, std::mt19937& g) { std::vector<float> d(n); std::uniform_real_distribution<float> U(-1.f, 1.f); for (auto& x : d) x = U(g); return d; }

struct Case { std::string name, eq; std::vector<coo::Arg> args; };

int main(int argc, char** argv) {
    const int N = argc > 1 ? std::atoi(argv[1]) : 300;
    std::mt19937 g(11);
    // operands (kept alive for the whole run)
    coo::Coo X = rand_coo({64, 64}, 256, g), Y = rand_coo({64, 64}, 256, g);
    coo::Coo T = rand_coo({16, 16, 16}, 300, g);
    coo::Coo Big = rand_coo({512, 512}, 8192, g);
    auto W = rand_dense(64 * 16, g), A = rand_dense(16 * 8, g), B = rand_dense(16 * 8, g), D1 = rand_dense(16 * 16, g), D2 = rand_dense(16 * 16, g), M1 = rand_dense(32 * 32, g), M2 = rand_dense(32 * 32, g), WB = rand_dense(512 * 32, g);
    auto sp = [](const coo::Coo& c) { coo::Arg a; a.sparse = &c; return a; };
    auto dn = [](const std::vector<float>& v, coo::Dims d) { coo::Arg a; a.dense = v.data(); a.dense_dims = std::move(d); return a; };
    std::vector<Case> cases = {
        {"spmm small", "bi,ij->bj", {sp(X), dn(W, {64, 16})}},
        {"spmm 8k nnz", "bi,ij->bj", {sp(Big), dn(WB, {512, 32})}},
        {"spgemm", "ij,jk->ik", {sp(X), sp(Y)}},
        {"mttkrp", "abc,bj,cj->aj", {sp(T), dn(A, {16, 8}), dn(B, {16, 8})}},
        {"chain sp,d,d", "ij,jk,kl->il", {sp(X), dn(W, {64, 16}), dn(D1, {16, 16})}},
        {"private label", "abc,bd->ad", {sp(T), dn(A, {16, 8})}},
        {"4-op pairwise", "ij,jk,kl,lm->im", {sp(X), sp(Y), dn(W, {64, 16}), dn(D1, {16, 16})}},
    };
    std::printf("%-16s %-18s %12s %12s %12s %12s %12s\n", "case", "equation", "auto", "auto_noroute", "auto_dense", "join(einsum)", "plan_einsum");
    for (auto& c : cases) {
        coo::AutoOptions plain; plain.routes = false;
#ifdef AB_EQ
        const coo::Equation* E = coo::compile_equation(c.eq);
        #define EQ (*E)
#else
        #define EQ c.eq
#endif
        double t_auto = per_call_us(N, [&] { (void)coo::einsum_auto(EQ, c.args); });
        double t_nr = per_call_us(N, [&] { (void)coo::einsum_auto(EQ, c.args, nullptr, plain); });
        double t_ad = per_call_us(N, [&] { (void)coo::einsum_auto_dense(EQ, c.args); });
        double t_j = per_call_us(N, [&] { (void)coo::einsum(EQ, c.args); });
        double t_p = per_call_us(N, [&] { (void)coo::plan_einsum(EQ, c.args); });
        std::printf("%-16s %-18s %12.2f %12.2f %12.2f %12.2f %12.2f\n", c.name.c_str(), c.eq.c_str(), t_auto, t_nr, t_ad, t_j, t_p);
    }
    // dense einsum engine: warm program-cache hit
    {
        std::vector<NdVec> ops;
        ops.emplace_back(IntShape{32, 32}); ops.emplace_back(IntShape{32, 32});
        std::copy(M1.begin(), M1.end(), ops[0].values().data()); std::copy(M2.begin(), M2.end(), ops[1].values().data());
        const std::string eq = "ij,jk->ik";
#ifdef AB_EQ
        const coo::Equation* E = coo::compile_equation(eq);
        double t = per_call_us(N, [&] { (void)NdVec::einsum(*E, ops, 0u); });
#else
        double t = per_call_us(N, [&] { (void)NdVec::einsum(eq, ops, 0u); });
#endif
        std::printf("%-16s %-18s %12s %12s %12s %12.2f %12s\n", "dense NdVec", eq.c_str(), "-", "-", "-", t, "-");
    }
    return 0;
}
