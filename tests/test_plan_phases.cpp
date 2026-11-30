// plan_*.hpp (P1-P5 of the generalised fallback), SEPARATE from the engine: nothing here is registered and no decision path uses it.
//   P1  plan.tape       : the tape as a plan; BIT-identical to tape::compile + tape::run, same step kinds
//   P2  plan.star       : the fused dense star as a one-step plan; BIT-identical to dense_fused::run_into
//   P3  plan.dense_program (Selinger + GEMM), P4 policies (tape greedy, cost rules), the generalised fallback: equal to NdVec::einsum_reference within 16 eps scaled by the magnitude
//   cache per signature (hits, declines cached, different dims / layouts are different signatures), memory budget (OutOfBudget, never a crash), generic cost input (coefficients move the choice)
// Run-time measurements are hidden tests ([timing][.]): they are taken by the pinned harness, never here.
#include <catch2/catch_test_macros.hpp>
#include <chrono>
#include <cfloat>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include "logds/AGREE/computation_graph/components/nodes/ForeSum/routes/plan_general.hpp"
#include "logds/AGREE/computation_graph/components/nodes/ForeSum/routes/plan_coeffs_io.hpp"
#include "logds/AGREE/computation_graph/operands/backends/std/nd_vec_tensor.hpp"
#include "logds/AGREE/computation_graph/operands/intermediate/sparse_coo.hpp"
#include "logds/AGREE/hw/memory_budget.hpp"
using namespace logds::AGREE;
namespace rt = logds::AGREE::coo::routes;
namespace pl = logds::AGREE::coo::routes::plan;

namespace {
struct Dense { std::vector<NdVec> ops; std::vector<coo::Arg> args; std::vector<coo::Coo> sp; };
Dense make_args(std::mt19937& g, const std::vector<std::vector<std::int64_t>>& shapes, bool sparse_twin = false) {
    Dense d; std::uniform_real_distribution<float> u(-1.f, 1.f), z(0.f, 1.f);
    for (const auto& sh : shapes) { IntShape s(sh.begin(), sh.end()); std::size_t n = 1; for (auto e : sh) n *= static_cast<std::size_t>(e); std::vector<float> v(n); for (auto& x : v) x = z(g) < 0.3f ? 0.f : u(g); d.ops.push_back(NdVec(s, std::move(v))); }
    for (const NdVec& o : d.ops) { coo::Arg a; a.dense = o.values().data(); a.dense_dims.assign(o.shape().begin(), o.shape().end()); d.args.push_back(a); }
    (void)sparse_twin;
    return d;
}
// the `near` pattern: 16 machine epsilons scaled by the magnitude of the reference
bool near_ref(const coo::routes::Output& o, const NdVec& ref) {
    if (o.dense.size() != ref.size()) return false;
    double m = 1.0; for (std::size_t i = 0; i < ref.size(); ++i) m = std::max(m, std::abs(static_cast<double>(ref.values()[i])));
    for (std::size_t i = 0; i < ref.size(); ++i) if (std::abs(static_cast<double>(o.dense.data()[i]) - ref.values()[i]) > 16.0 * FLT_EPSILON * m) return false;
    return true;
}
struct Q { const char* eq; std::vector<std::vector<std::int64_t>> shapes; };
// the five experiment classes and equations OUTSIDE them (the fallback must take every one); contraction depth stays small so the tolerance holds
const std::vector<Q>& queries() {
    static const std::vector<Q> qs = {
        {"ij,jk->ik", {{5, 4}, {4, 6}}},                         // matmul
        {"bij,bjk->bik", {{3, 4, 5}, {3, 5, 2}}},                // batched
        {"ab,cd->abcd", {{2, 3}, {3, 2}}},                       // outer
        {"sa,sb,sc->s", {{6, 3}, {6, 2}, {6, 4}}},               // star
        {"sbx,sby->s", {{4, 3, 5}, {4, 3, 2}}},                  // fused-star shape
        {"bi,ia,ac->bc", {{3, 4}, {4, 5}, {5, 2}}},              // chain3
        {"ij,jk,ki->", {{3, 4}, {4, 5}, {5, 3}}},                // triangle
        {"ijk->ki", {{2, 3, 4}}}, {"abc->cab", {{2, 3, 4}}},
        {"a,a,a,a,a->a", {{5}, {5}, {5}, {5}, {5}}},
        {"ij,jk->ik", {{3, 1}, {1, 4}}},
        // outside the five classes
        {"ij,jk,kl,lm->im", {{3, 4}, {4, 5}, {5, 3}, {3, 2}}},   // chain of four
        {"ij,kl,jl->ik", {{3, 4}, {2, 5}, {4, 5}}},              // mixed, no shared first label
        {"abc,cd,db->a", {{2, 3, 4}, {4, 3}, {3, 3}}},           // tensor chain with a ring
        {"ab,bc,cd,da->", {{3, 4}, {4, 2}, {2, 5}, {5, 3}}},     // four-ring, scalar
        {"ai,bi,ci->abc", {{2, 3}, {3, 3}, {2, 3}}},             // CP reconstruction
        {"bij,bkj,bik->b", {{2, 3, 4}, {2, 5, 4}, {2, 3, 5}}},   // batched triple
        {"ab,ab->ab", {{3, 4}, {3, 4}}},                         // Hadamard
        {"ab,ab->", {{3, 4}, {3, 4}}},                           // full dot
        {"i,j,k->ijk", {{2}, {3}, {2}}},                         // outer of three
        {"ijk,jl,km->ilm", {{2, 3, 4}, {3, 3}, {4, 2}}},         // Tucker-like
        {"ij,ij,ij->i", {{4, 3}, {4, 3}, {4, 3}}},               // Hadamard-reduce
    };
    return qs;
}
}  // namespace

TEST_CASE("plan P1: the tape as a plan is bit-identical to tape::run and has the tape's steps", "[plan][plan_phases][tape]") {
    std::mt19937 g(21);
    for (const Q& q : queries()) {
        INFO(q.eq);
        Dense d = make_args(g, q.shapes);
        const coo::Equation E = coo::parse_equation(q.eq); REQUIRE(E.valid);
        std::vector<std::vector<std::int64_t>> dims; std::vector<const float*> p;
        for (const NdVec& o : d.ops) { dims.emplace_back(o.shape().begin(), o.shape().end()); p.push_back(o.values().data()); }
        tape::Tape T; const bool tape_ok = tape::compile(E, dims, tape::Options{}, T);
        coo::routes::Output o; const bool plan_ok = pl::TapePlan::run(E, d.args, o);
        REQUIRE(plan_ok == tape_ok);
        if (!tape_ok) continue;
        std::vector<float> ref(static_cast<std::size_t>(T.out_numel)); tape::run(T, p.data(), ref.data());
        REQUIRE(o.dense.size() == ref.size());
        CHECK(std::memcmp(o.dense.data(), ref.data(), ref.size() * sizeof(float)) == 0);   // same operations, same order: equal bits
        const pl::Program* P = pl::TapePlan::plan_for([&] { pl::Ctx c; REQUIRE(pl::Ctx::make(E, d.args, c)); return c; }());
        REQUIRE(P != nullptr); REQUIRE(P->nsteps == T.nsteps);
        for (int i = 0; i < T.nsteps; ++i) {
            const tape::Kind k = T.steps[static_cast<std::size_t>(i)].kind;
            const pl::StepKind pk = P->steps[static_cast<std::size_t>(i)].kind;
            CHECK(((k == tape::Kind::RowReduce && pk == pl::StepKind::RowReduce) || (k == tape::Kind::Hadamard && pk == pl::StepKind::Hadamard) || (k == tape::Kind::Strided && pk == pl::StepKind::Strided) || (k == tape::Kind::TilePack && pk == pl::StepKind::TilePack)));
        }
    }
}

TEST_CASE("plan P2: the fused star is a one-step plan, bit-identical to the fused kernel", "[plan][plan_phases][star]") {
    std::mt19937 g(22);
    const std::vector<Q> stars = {{"sbx,sby->s", {{4, 3, 5}, {4, 3, 2}}}, {"sbx,sby,sbz->s", {{4, 3, 5}, {4, 3, 6}, {4, 3, 2}}}, {"sbx,sby,sbz,sbw->s", {{3, 2, 4}, {3, 2, 5}, {3, 2, 3}, {3, 2, 2}}}};
    for (const Q& q : stars) {
        INFO(q.eq);
        Dense d = make_args(g, q.shapes); const coo::Equation E = coo::parse_equation(q.eq); REQUIRE(E.valid);
        std::vector<std::vector<std::int64_t>> sh; std::vector<const float*> p;
        for (const NdVec& o : d.ops) { sh.emplace_back(o.shape().begin(), o.shape().end()); p.push_back(o.values().data()); }
        dense_fused::Kernel k; std::vector<std::int64_t> os; REQUIRE(dense_fused::plan(E, sh, k, os));
        std::int64_t n = 1; for (auto e : os) n *= e; std::vector<float> ref(static_cast<std::size_t>(n)); dense_fused::run_into(k, E, sh, p.data(), ref.data());
        coo::routes::Output o; REQUIRE(pl::StarPlan::run(E, d.args, o));
        REQUIRE(o.dense.size() == ref.size()); CHECK(std::memcmp(o.dense.data(), ref.data(), ref.size() * sizeof(float)) == 0);
        pl::Ctx c; REQUIRE(pl::Ctx::make(E, d.args, c)); const pl::Program* P = pl::StarPlan::plan_for(c);
        REQUIRE(P != nullptr); CHECK(P->nsteps == 1); CHECK(P->steps[0].kind == pl::StepKind::FusedStar);
    }
    // not a star: declined
    Dense d = make_args(g, {{3, 4}, {4, 5}}); const coo::Equation E = coo::parse_equation("ij,jk->ik"); coo::routes::Output o;
    CHECK_FALSE(pl::StarPlan::run(E, d.args, o)); CHECK(pl::StarPlan::estimate(E, d.args) == std::numeric_limits<double>::infinity());
}

TEST_CASE("plan P3/P4: every policy equals the reference (dense program, tape greedy, generalised fallback)", "[plan][plan_phases][einsum]") {
    std::mt19937 g(23);
    for (const Q& q : queries()) {
        INFO(q.eq);
        Dense d = make_args(g, q.shapes);
        const coo::Equation E = coo::parse_equation(q.eq); REQUIRE(E.valid);
        const NdVec ref = NdVec::einsum_reference(q.eq, d.ops);
        { coo::routes::Output o; REQUIRE(pl::GeneralPlan::run(E, d.args, o)); CHECK(near_ref(o, ref)); CHECK(o.dims.size() == E.nout); }
        { coo::routes::Output o; REQUIRE(pl::DenseProgramPlan::run(E, d.args, o)); CHECK(near_ref(o, ref)); }
        { coo::routes::Output o; REQUIRE(pl::TapeGreedyPlan::run(E, d.args, o)); CHECK(near_ref(o, ref)); }
        { coo::routes::Output o; REQUIRE(pl::TapePlan::run(E, d.args, o)); CHECK(near_ref(o, ref)); }
    }
}

TEST_CASE("plan P4: TapeGreedy reproduces the tape's steps (the policies are the planner)", "[plan][plan_phases][tape]") {
    std::mt19937 g(24);
    for (const Q& q : queries()) {
        INFO(q.eq);
        Dense d = make_args(g, q.shapes); const coo::Equation E = coo::parse_equation(q.eq); pl::Ctx c; REQUIRE(pl::Ctx::make(E, d.args, c));
        const pl::Program* a = pl::TapePlan::plan_for(c); const pl::Program* b = pl::TapeGreedyPlan::plan_for(c);
        if (!a || !b) continue;
        CHECK(a->nsteps == b->nsteps);
        if (a->nsteps == b->nsteps) for (int i = 0; i < a->nsteps; ++i) CHECK(a->steps[static_cast<std::size_t>(i)].kind == b->steps[static_cast<std::size_t>(i)].kind);
    }
}

TEST_CASE("plan: sparse operands with a dense twin run like their dense form", "[plan][plan_phases][layouts]") {
    std::mt19937 g(25);
    Dense d = make_args(g, {{4, 5}, {5, 3}});
    const coo::Coo sp = coo::Coo::from_sorted_unique(coo::Dims{4, 5}, {}, {});   // empty pattern + twin: zero operand
    const std::vector<float> zeros(20, 0.f);
    coo::Arg a; a.sparse = &sp; a.twin = zeros.data();
    const std::vector<coo::Arg> args{a, d.args[1]};
    const coo::Equation E = coo::parse_equation("ij,jk->ik"); coo::routes::Output o;
    REQUIRE(pl::GeneralPlan::run(E, args, o)); REQUIRE(o.dense.size() == 12); for (std::size_t i = 0; i < 12; ++i) CHECK(o.dense.data()[i] == 0.f);
    // the same equation with a sparse operand WITHOUT a twin: declined (not densified behind the caller's back)
    coo::Arg bare; bare.sparse = &sp; CHECK_FALSE(pl::GeneralPlan::run(E, std::vector<coo::Arg>{bare, d.args[1]}, o));
    CHECK(pl::GeneralPlan::estimate(E, std::vector<coo::Arg>{bare, d.args[1]}) == std::numeric_limits<double>::infinity());
    // the dense and the twinned signatures are different cache entries
    const std::vector<coo::Arg> a1{d.args[0], d.args[1]};   // the Ctx keeps a pointer to its arguments: they must outlive it
    pl::Ctx c1, c2; REQUIRE(pl::Ctx::make(E, a1, c1)); REQUIRE(pl::Ctx::make(E, args, c2));
    CHECK_FALSE(pl::signature(c1, 0, 0, 3) == pl::signature(c2, 0, 0, 3));
}

TEST_CASE("plan: the cache hits on the second query of a signature, declines are cached, dims and options change the key", "[plan][plan_phases][cache]") {
    std::mt19937 g(26);
    pl::GeneralPlan::cache().clear();
    Dense d = make_args(g, {{5, 4}, {4, 6}}); const coo::Equation E = coo::parse_equation("ij,jk->ik");
    coo::routes::Output o; REQUIRE(pl::GeneralPlan::run(E, d.args, o));
    CHECK(pl::GeneralPlan::cache().misses == 1); CHECK(pl::GeneralPlan::cache().hits == 0);
    const pl::Program* p1 = nullptr; { pl::Ctx c; REQUIRE(pl::Ctx::make(E, d.args, c)); p1 = pl::GeneralPlan::plan_for(c); }
    REQUIRE(pl::GeneralPlan::run(E, d.args, o)); REQUIRE(pl::GeneralPlan::run(E, d.args, o));
    CHECK(pl::GeneralPlan::cache().misses == 1); CHECK(pl::GeneralPlan::cache().hits >= 3);
    { pl::Ctx c; REQUIRE(pl::Ctx::make(E, d.args, c)); CHECK(pl::GeneralPlan::plan_for(c) == p1); }   // the same plan object: nothing rebuilt
    // other extents: a miss
    Dense d2 = make_args(g, {{5, 7}, {7, 6}}); const std::uint64_t m = pl::GeneralPlan::cache().misses; REQUIRE(pl::GeneralPlan::run(E, d2.args, o)); CHECK(pl::GeneralPlan::cache().misses == m + 1);
    // a declined query (a sparse operand without a dense twin) is cached as a decline; a diagonal is NOT declined (the tape policy takes repeated labels)
    const coo::Coo spz = coo::Coo::from_sorted_unique(coo::Dims{4, 5}, {}, {}); coo::Arg bare; bare.sparse = &spz; const std::vector<coo::Arg> bargs{bare, d.args[1]};
    const std::uint64_t m2 = pl::GeneralPlan::cache().misses; CHECK_FALSE(pl::GeneralPlan::run(E, bargs, o)); CHECK_FALSE(pl::GeneralPlan::run(E, bargs, o));
    CHECK(pl::GeneralPlan::cache().misses == m2 + 1);
    const coo::Equation diag = coo::parse_equation("ii->i"); Dense sq = make_args(g, {{3, 3}}); REQUIRE(pl::GeneralPlan::run(diag, sq.args, o));
    for (int i = 0; i < 3; ++i) CHECK(o.dense.data()[i] == sq.ops[0].values()[static_cast<std::size_t>(i * 3 + i)]);
    // option bits and the environment version are part of the key
    pl::Ctx c; REQUIRE(pl::Ctx::make(E, d.args, c));
    CHECK_FALSE(pl::signature(c, 1, 0, 3) == pl::signature(c, 0, 0, 3)); CHECK_FALSE(pl::signature(c, 0, 1, 3) == pl::signature(c, 0, 0, 3)); CHECK_FALSE(pl::signature(c, 0, 0, 4) == pl::signature(c, 0, 0, 3));
    CHECK(pl::signature(c, 0, 0, 3) == pl::signature(c, 0, 0, 3));
}

TEST_CASE("plan: a query whose arena exceeds the memory budget throws OutOfBudget instead of allocating", "[plan][plan_phases][memory]") {
    std::mt19937 g(27);
    Dense d = make_args(g, {{40, 30}, {30, 50}}); const coo::Equation E = coo::parse_equation("ij,jk->ik"); coo::routes::Output o;
    memory::set_budget_for_test(1024);   // 1 KiB: the 40x50 result alone is 8 KB
    CHECK_THROWS_AS(pl::GeneralPlan::run(E, d.args, o), memory::OutOfBudget);
    memory::set_budget_for_test(0);      // restore the probe
    REQUIRE(pl::GeneralPlan::run(E, d.args, o)); CHECK(o.dense.size() == 2000);
}

TEST_CASE("plan: the cost is generic (operands + einsum + hardware features) and its coefficients move the choice", "[plan][plan_phases][cost]") {
    std::mt19937 g(28);
    Dense d = make_args(g, {{8, 9}, {9, 10}, {10, 3}, {3, 7}}); const coo::Equation E = coo::parse_equation("ij,jk,kl,lm->im");
    pl::Ctx c; REQUIRE(pl::Ctx::make(E, d.args, c));
    const pl::CostEnv base = pl::ProgramEnv::get();
    const pl::Program* p = pl::GeneralPlan::plan_for(c); REQUIRE(p != nullptr);
    const double c0 = pl::ProgramCost::of(*p, c, base); CHECK(std::isfinite(c0)); CHECK(c0 > 0);
    // the estimate is the plan's cost under the environment, a pure function of its inputs
    CHECK(pl::GeneralPlan::estimate(E, d.args) == c0);
    pl::CostEnv slow = base; slow.k.gemm_mac_ns *= 100; slow.k.call_ns *= 2;
    CHECK(pl::ProgramCost::of(*p, c, slow) > c0);
    // a coefficient vector in a flat array (the form hw.py writes) round-trips
    std::array<double, pl::CostCoeffs::kCount> arr{}; for (std::size_t i = 0; i < arr.size(); ++i) arr[i] = 1.0 + static_cast<double>(i);
    const pl::CostCoeffs cc = pl::CostCoeffs::from_array(arr.data(), arr.size()); CHECK(cc.call_ns == 1.0); CHECK(cc.far_byte_ns == 9.0); CHECK(cc.run_ns == 11.0);
    // a larger operand costs more than a smaller one for the same equation
    Dense small = make_args(g, {{4, 5}, {5, 6}, {6, 3}, {3, 4}}); pl::Ctx cs; REQUIRE(pl::Ctx::make(E, small.args, cs));
    CHECK(pl::GeneralPlan::estimate(E, small.args) < c0);
}

TEST_CASE("plan: coefficients are a file (round trip, foreign machine refused, cost = features . coefficients)", "[plan][plan_phases][cost][coeffs]") {
    std::mt19937 g(31);
    Dense d = make_args(g, {{8, 9}, {9, 10}, {10, 3}, {3, 7}}); const coo::Equation E = coo::parse_equation("ij,jk,kl,lm->im");
    pl::Ctx c; REQUIRE(pl::Ctx::make(E, d.args, c));
    const pl::CostEnv base = pl::ProgramEnv::get(); const pl::Program* p = pl::GeneralPlan::plan_for(c); REQUIRE(p != nullptr);
    // the cost is the dot product of the features with the coefficients (what the fit regresses on)
    double f[pl::CostCoeffs::kCount]; pl::ProgramCost::features(*p, c, base, f);
    const auto kv = base.k.values();
    double dot = 0; for (std::size_t i = 0; i < pl::CostCoeffs::kCount; ++i) dot += f[i] * kv[i];
    CHECK(dot == pl::ProgramCost::of(*p, c, base));
    const std::string path = "/tmp/plan_coeffs_test.txt";
    pl::CostCoeffs w; w.call_ns = 11.5; w.gemm_mac_ns = 0.02; w.far_byte_ns = 1.25;
    REQUIRE(pl::save_coeffs(path, w)); pl::CostCoeffs r; REQUIRE(pl::load_coeffs(path, r) == pl::CoeffsError::Ok);
    CHECK(r.call_ns == 11.5); CHECK(r.gemm_mac_ns == 0.02); CHECK(r.far_byte_ns == 1.25); CHECK(r.tile_mac_ns == pl::CostCoeffs{}.tile_mac_ns);
    // another machine's file is refused unless allowed; a missing / malformed / negative one changes nothing
    REQUIRE(pl::save_coeffs(path, w, "some other machine")); pl::CostCoeffs o = w; o.call_ns = 3;
    CHECK(pl::load_coeffs(path, o) == pl::CoeffsError::Machine); CHECK(o.call_ns == 3);
    CHECK(pl::load_coeffs(path, o, true) == pl::CoeffsError::Ok); CHECK(o.call_ns == 11.5);
    CHECK(pl::load_coeffs("/tmp/does_not_exist_plan_coeffs", o) == pl::CoeffsError::Open);
    { std::FILE* fp = std::fopen(path.c_str(), "w"); std::fputs("format 1\nmachine x\ncall_ns -4\n", fp); std::fclose(fp); }
    CHECK(pl::load_coeffs(path, o, true) == pl::CoeffsError::Value);
    // installing bumps the environment version: a plan priced with other numbers is not reused from the cache
    REQUIRE(pl::save_coeffs(path, w)); const std::uint32_t v0 = pl::ProgramEnv::get().version;
    REQUIRE(pl::install_coeffs(path) == pl::CoeffsError::Ok); CHECK(pl::ProgramEnv::get().version == v0 + 1); CHECK(pl::ProgramEnv::get().k.call_ns == 11.5);
    pl::ProgramEnv::get() = base; pl::ProgramEnv::get().version = v0 + 2;   // restore the numbers (a fresh version: no stale plan)
    std::remove(path.c_str());
}

TEST_CASE("plan: the planned algorithms are Algorithms and building them registers nothing", "[plan][plan_phases][routes]") {
    const std::size_t before = rt::route_names().size();
    const rt::Route a = rt::make_route<pl::TapePlan>(), b = rt::make_route<pl::StarPlan>(), c = rt::make_route<pl::GeneralPlan>();
    CHECK(static_cast<bool>(a.run)); CHECK(static_cast<bool>(b.run)); CHECK(static_cast<bool>(c.run));
    CHECK(rt::route_names().size() == before);
}

// ---- hidden: run-time and decision-cost measurements (taken by the pinned harness, never by the default run) ----
TEST_CASE("plan: decision cost of a cached signature and of a miss; run time against the tape", "[plan_phases][timing][.]") {
    std::mt19937 g(29); Dense d = make_args(g, {{64, 64}, {64, 64}, {64, 64}}); const coo::Equation E = coo::parse_equation("ij,jk,kl->il");
    pl::Ctx c; REQUIRE(pl::Ctx::make(E, d.args, c));
    auto now = [] { return std::chrono::steady_clock::now(); };
    pl::GeneralPlan::cache().clear(); const auto t0 = now(); (void)pl::GeneralPlan::plan_for(c); const auto t1 = now();
    for (int i = 0; i < 100000; ++i) (void)pl::GeneralPlan::plan_for(c); const auto t2 = now();
    std::fprintf(stderr, "miss ns: %.0f  hit ns: %.1f\n", std::chrono::duration<double, std::nano>(t1 - t0).count(), std::chrono::duration<double, std::nano>(t2 - t1).count() / 1e5);
    coo::routes::Output o; for (int i = 0; i < 5; ++i) pl::GeneralPlan::run(E, d.args, o);
    const auto t3 = now(); for (int i = 0; i < 200; ++i) pl::GeneralPlan::run(E, d.args, o); const auto t4 = now();
    for (int i = 0; i < 200; ++i) { pl::TapePlan::run(E, d.args, o); }
    const auto t5 = now();
    std::fprintf(stderr, "general us: %.2f  tape-plan us: %.2f\n", std::chrono::duration<double, std::micro>(t4 - t3).count() / 200, std::chrono::duration<double, std::micro>(t5 - t4).count() / 200);
}

// ---- P5: the harness that compares each special exit's result with its plan's (the exits are NOT removed) ----
#include "logds/AGREE/computation_graph/components/nodes/ForeSum/routes/plan_exits.hpp"
TEST_CASE("plan P5: every exit's plan equals the reference; the bit-identical ones equal the exit's own kernel", "[plan][plan_phases][exits]") {
    std::mt19937 g(31);
    for (const pl::Exit e : magic_enum::enum_values<pl::Exit>()) {
        const pl::ExitPlan x = pl::exit_plan(e); INFO(magic_enum::enum_name(e));
        std::size_t ran = 0;
        for (const Q& q : queries()) {
            Dense d = make_args(g, q.shapes); const coo::Equation E = coo::parse_equation(q.eq); REQUIRE(E.valid);
            coo::routes::Output o; const bool ok = pl::run_exit_plan(e, E, d.args, o);
            if (!x.has_plan) { CHECK_FALSE(ok); continue; }
            if (!ok) continue;   // the policy declines this query (e.g. the fused star on a non-star): the exit is not taken either
            ++ran; INFO(q.eq);
            CHECK(near_ref(o, NdVec::einsum_reference(q.eq, d.ops)));
        }
        if (x.has_plan) CHECK(ran > 0);
    }
    // bit-identical exits: the fused star against its kernel, the tape fallback against tape::run (already covered per equation above: P1 / P2 cases)
    CHECK(pl::exit_plan(pl::Exit::DenseFusedStar).bit_identical); CHECK(pl::exit_plan(pl::Exit::TapeFallback).bit_identical);
    CHECK_FALSE(pl::exit_plan(pl::Exit::DenseChain3).default_on);   // disabled by default in the engine: documented, not changed
    CHECK_FALSE(magic_enum::enum_name(pl::Exit::TapeFallback).empty());   // text only for dumps
}
