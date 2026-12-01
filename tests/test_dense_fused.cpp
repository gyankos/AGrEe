// Fused dense star / chain3 kernels against a float64 reference (and the NdVec engine), random shapes including ragged ones.
#include <catch2/catch_test_macros.hpp>
#include <random>
#include "logds/AGREE/computation_graph/components/nodes/ForeSum/kernels/dense/dense_fused.hpp"
#include "logds/AGREE/computation_graph/operands/backends/std/nd_vec_tensor.hpp"
#include "logds/AGREE/computation_graph/components/nodes/ForeSum/einsum_engine.hpp"
#include "logds/AGREE/computation_graph/components/nodes/ForeSum/equation/einsum_equation.hpp"
using namespace logds::AGREE;
namespace df = logds::AGREE::dense_fused;
namespace {
std::vector<float> rnd(std::size_t n, unsigned seed, double zeros = 0.0) {
    std::mt19937 g(seed); std::uniform_real_distribution<float> u(-1.f, 1.f); std::uniform_real_distribution<double> z(0, 1);
    std::vector<float> v(n); for (auto& x : v) x = z(g) < zeros ? 0.f : u(g); return v;
}
double rel(const std::vector<float>& got, const std::vector<double>& ref) {
    double m = 0, e = 0; for (double r : ref) m = std::max(m, std::abs(r)); for (std::size_t i = 0; i < ref.size(); ++i) e = std::max(e, std::abs(got[i] - ref[i]));
    return e / std::max(m, 1e-6);
}
}
TEST_CASE("dense_fused: star kernels match the float64 reference", "[dense_fused]") {
    struct Cs { int k; std::size_t S, B, n[4]; };
    for (Cs c : {Cs{3, 7, 8, {16, 16, 16, 0}}, Cs{3, 64, 8, {16, 16, 16, 0}}, Cs{2, 5, 3, {5, 33, 0, 0}}, Cs{4, 3, 70000 / 100, {1, 17, 64, 130}}, Cs{3, 2, 100000, {3, 3, 3, 0}}, Cs{3, 1, 1, {1, 1, 1, 0}}}) {
        std::string eq; const char* pv = "xyzw"; for (int j = 0; j < c.k; ++j) { if (j) eq += ','; eq += std::string("sb") + pv[j]; } eq += "->s";
        std::vector<std::vector<float>> data; std::vector<std::vector<std::int64_t>> shapes; std::vector<const float*> op;
        for (int j = 0; j < c.k; ++j) { data.push_back(rnd(c.S * c.B * c.n[j], 10 + j)); shapes.push_back({(std::int64_t)c.S, (std::int64_t)c.B, (std::int64_t)c.n[j]}); }
        for (auto& d : data) op.push_back(d.data());
        std::vector<double> ref(c.S, 0.0);
        for (std::size_t s = 0; s < c.S; ++s) for (std::size_t b = 0; b < c.B; ++b) { double p = 1; for (int j = 0; j < c.k; ++j) { double r = 0; for (std::size_t x = 0; x < c.n[j]; ++x) r += data[j][(s * c.B + b) * c.n[j] + x]; p *= r; } ref[s] += p; }
        for (df::Kernel k : {df::Kernel::StarFused, df::Kernel::StarPresum}) {
            std::vector<float> out; std::vector<std::int64_t> os;
            REQUIRE(df::run_kernel(k, eq, shapes, op.data(), out, os));
            REQUIRE(os.size() == 1); REQUIRE(rel(out, ref) < 1e-5);
        }
        std::vector<float> out; std::vector<std::int64_t> os; df::Kernel used;
        REQUIRE(df::try_run(eq, shapes, op.data(), out, os, &used)); REQUIRE(rel(out, ref) < 1e-5);
    }
}
TEST_CASE("dense_fused: chain3 kernels match the float64 reference", "[dense_fused]") {
    struct Cs { std::size_t A, B, C, D; double zeros; };
    for (Cs c : {Cs{37, 50, 64, 32, 0.0}, Cs{1024, 256, 64, 32, 0.0}, Cs{1024, 512, 64, 32, 0.99}, Cs{5, 7, 3, 2, 0.0}, Cs{9, 130, 100, 17, 0.5}, Cs{4, 4, 4, 4, 0.0}, Cs{300, 1000, 65, 33, 0.9}, Cs{1, 9, 70, 5, 0.0}}) {
        const auto X = rnd(c.A * c.B, 1, c.zeros), W1 = rnd(c.B * c.C, 2), W2 = rnd(c.C * c.D, 3);
        std::vector<double> ref(c.A * c.D, 0.0);
        for (std::size_t a = 0; a < c.A; ++a) for (std::size_t h = 0; h < c.C; ++h) { double t = 0; for (std::size_t b = 0; b < c.B; ++b) t += (double)X[a * c.B + b] * W1[b * c.C + h]; for (std::size_t d = 0; d < c.D; ++d) ref[a * c.D + d] += t * W2[h * c.D + d]; }
        const std::vector<std::vector<std::int64_t>> shapes = {{(std::int64_t)c.A, (std::int64_t)c.B}, {(std::int64_t)c.B, (std::int64_t)c.C}, {(std::int64_t)c.C, (std::int64_t)c.D}};
        const float* op[3] = {X.data(), W1.data(), W2.data()};
        for (df::Kernel k : {df::Kernel::ChainRowblock, df::Kernel::ChainAssoc, df::Kernel::ChainTile}) {
            std::vector<float> out; std::vector<std::int64_t> os;
            REQUIRE(df::run_kernel(k, "ab,bc,cd->ad", shapes, op, out, os));
            INFO(df::kernel_name(k) << " A=" << c.A << " B=" << c.B << " C=" << c.C << " D=" << c.D);
            REQUIRE(os == std::vector<std::int64_t>{(std::int64_t)c.A, (std::int64_t)c.D}); REQUIRE(rel(out, ref) < 2e-5);
        }
    }
}
TEST_CASE("dense_fused: equations that are not a dense star / chain3 are refused", "[dense_fused]") {
    df::StarShape s; df::ChainShape c;
    REQUIRE_FALSE(df::parse_star("sbx,sby->b", {{2, 3, 4}, {2, 3, 4}}, s));
    REQUIRE_FALSE(df::parse_star("sbx,sby,sbz->s", {{2, 3, 4}, {2, 4, 4}, {2, 3, 4}}, s));
    REQUIRE_FALSE(df::parse_chain3("ab,bc,cd->da", {{2, 3}, {3, 4}, {4, 5}}, c));
    REQUIRE_FALSE(df::parse_chain3("ab,bc,cd->ad", {{2, 3}, {4, 4}, {4, 5}}, c));
    REQUIRE(df::parse_chain3("ij,jk,kl->il", {{2, 3}, {3, 4}, {4, 5}}, c));
    REQUIRE(c.A == 2); REQUIRE(c.D == 5);
}

TEST_CASE("dense_fused: the auto engine runs dense star through the fused kernel and agrees with the library path", "[dense_fused][engine]") {
    const std::int64_t S = 300, B = 8, X = 16;
    std::vector<NdVec> ops;
    for (int j = 0; j < 3; ++j) { auto v = rnd(S * B * X, 20 + j); ops.emplace_back(IntShape{S, B, X}, FloatBuf::copy_of(v.data(), v.size())); }
    const NdVec ref = NdVec::einsum("sbx,sby,sbz->s", ops);
    reset_einsum_engine_stats();
    EinsumEngineScope scope(EinsumEngine::Auto);
    const NdVec got = einsum_engine_run("sbx,sby,sbz->s", ops, 0, nullptr);
#ifdef LOGDS_PLAN_FALLBACK
    REQUIRE(einsum_engine_stats().dense_fused == 0);   // the plan fallback (plan.general) took the query: the fused-star counter belongs to the old path
#else
    REQUIRE(einsum_engine_stats().dense_fused == 1);
#endif
    REQUIRE(got.shape() == ref.shape());
    double m = 0, e = 0; for (std::size_t i = 0; i < ref.size(); ++i) { m = std::max(m, (double)std::abs(ref.values().data()[i])); e = std::max(e, (double)std::abs(got.values().data()[i] - ref.values().data()[i])); }
    REQUIRE(e / m < 1e-5);
    einsum_engine_params().dense_fused = false; reset_einsum_engine_stats();
    (void)einsum_engine_run("sbx,sby,sbz->s", ops, 0, nullptr);
    REQUIRE(einsum_engine_stats().dense_fused == 0);
    einsum_engine_params().dense_fused = true;
}

TEST_CASE("dense_fused: the gradient einsum of a star input (up, other star operands, ones) matches the library path", "[dense_fused][star_bwd]") {
    for (int k : {2, 3, 4}) for (std::int64_t S : {5, 64, 301}) {
        const std::int64_t B = 7; const char* pv = "xyzw"; std::string eq; for (int j = 0; j < k; ++j) { if (j) eq += ','; eq += std::string("sb") + pv[j]; } eq += "->s";
        const auto spec = EinsumSpec::parse(eq, static_cast<std::size_t>(k));
        std::vector<NdVec> in; for (int j = 0; j < k; ++j) { const std::int64_t n = 5 + 11 * j; auto v = rnd(S * B * n, 40 + j); in.emplace_back(IntShape{S, B, n}, FloatBuf::copy_of(v.data(), v.size())); }
        auto up = rnd(S, 99);
        for (int i = 0; i < k; ++i) {
            const auto plan = spec.grad_plan(static_cast<std::size_t>(i));
            std::vector<NdVec> ops; ops.emplace_back(IntShape{S}, FloatBuf::copy_of(up.data(), up.size()));
            for (int j = 0; j < k; ++j) if (j != i) ops.push_back(in[static_cast<std::size_t>(j)]);
            const std::int64_t ny = in[static_cast<std::size_t>(i)].shape()[2];
            ops.emplace_back(IntShape{ny}, FloatBuf::filled(static_cast<std::size_t>(ny), 1.f));
            const NdVec ref = NdVec::einsum(plan.equation, ops);
            std::vector<std::vector<std::int64_t>> shapes; std::vector<const float*> p;
            for (const auto& o : ops) { shapes.emplace_back(o.shape().begin(), o.shape().end()); p.push_back(o.values().data()); }
            df::Kernel kk; std::vector<std::int64_t> os;
            INFO("equation " << plan.equation);
            REQUIRE(df::plan(plan.equation, shapes, kk, os)); REQUIRE(kk == df::Kernel::StarBwd);
            REQUIRE(os == std::vector<std::int64_t>{S, B, ny});
            std::vector<float> out(static_cast<std::size_t>(S * B * ny));
            df::run_into(kk, plan.equation, shapes, p.data(), out.data());
            double m = 0, e = 0; for (std::size_t q = 0; q < out.size(); ++q) { m = std::max(m, (double)std::abs(ref.values().data()[q])); e = std::max(e, (double)std::abs(out[q] - ref.values().data()[q])); }
            REQUIRE(e / std::max(m, 1e-6) < 1e-5);
        }
    }
}
