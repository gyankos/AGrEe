// test_plan_mimic.cpp (Catch2) - can the templated plan (plan_*.hpp) mimic each of the four fallbacks of ForeSum? Each fallback is RUN (its own kernel, ForeSum untouched) and its result compared with the plan's:
//   F1 the default planner (CmpFS), one forced strategy at a time   F2 NdVec::einsum   F3 the fused dense star kernel   F4 the einsum tape
// Verdict per (fallback, query): BIT = equal bits to the plan policy meant to mimic it; EPS = equal within 16 FLT_EPSILON scaled by the magnitude (same mathematics, another summation order);
// N/A = the fallback does not take the query (the plan must then not claim it either, for the star and the tape whose applicability is exact). The matrix is printed (ctest -V / --success) and is
// the table of PLAN_PHASES.md "mimicry".
#include <catch2/catch_test_macros.hpp>
#include <cfloat>
#include <cstdio>
#include <cstring>
#include <map>
#include <random>
#include <string>
#include "logds/AGREE/computation_graph/components/nodes/ForeSum/routes/plan_general.hpp"
#include "logds/AGREE/computation_graph/components/nodes/ForeSum/kernels/dense/dense_fused.hpp"
#include "logds/AGREE/computation_graph/components/nodes/ForeSum/sparse_dispatch.hpp"
#include "logds/AGREE/computation_graph/components/nodes/ForeSum/einsum_engine.hpp"
#include "logds/AGREE/computation_graph/operands/backends/std/nd_vec_tensor.hpp"
#include "logds/AGREE/hw/memory_budget.hpp"
using namespace logds::AGREE;
namespace rt = logds::AGREE::coo::routes;
namespace pl = logds::AGREE::coo::routes::plan;

namespace {
struct Case { const char* eq; std::vector<std::vector<std::int64_t>> shapes; };
const std::vector<Case>& cases() {
    static const std::vector<Case> cs = {
        {"ij,jk->ik", {{5, 4}, {4, 6}}}, {"bij,bjk->bik", {{3, 4, 5}, {3, 5, 2}}}, {"ab,cd->abcd", {{2, 3}, {3, 2}}},
        {"sa,sb,sc->s", {{6, 3}, {6, 2}, {6, 4}}}, {"sbx,sby->s", {{4, 3, 5}, {4, 3, 2}}}, {"bi,ia,ac->bc", {{3, 4}, {4, 5}, {5, 2}}},
        {"ij,jk,ki->", {{3, 4}, {4, 5}, {5, 3}}}, {"ijk->ki", {{2, 3, 4}}}, {"ij,jk,kl,lm->im", {{3, 4}, {4, 5}, {5, 3}, {3, 2}}},
        {"ai,bi,ci->abc", {{2, 3}, {3, 3}, {2, 3}}}, {"ab,ab->ab", {{3, 4}, {3, 4}}}, {"ijk,jl,km->ilm", {{2, 3, 4}, {3, 3}, {4, 2}}},
    };
    return cs;
}
struct Data { std::vector<NdVec> ops; std::vector<coo::Arg> args; std::vector<std::vector<std::int64_t>> dims; std::vector<const float*> ptr; };
Data make(std::mt19937& g, const Case& c) {
    Data d; std::uniform_real_distribution<float> u(-1.f, 1.f);
    for (const auto& sh : c.shapes) { IntShape s(sh.begin(), sh.end()); std::size_t n = 1; for (auto e : sh) n *= static_cast<std::size_t>(e); std::vector<float> v(n); for (auto& x : v) x = u(g); d.ops.push_back(NdVec(s, std::move(v))); }
    for (const NdVec& o : d.ops) { coo::Arg a; a.dense = o.values().data(); a.dense_dims.assign(o.shape().begin(), o.shape().end()); d.args.push_back(a); d.dims.emplace_back(o.shape().begin(), o.shape().end()); d.ptr.push_back(o.values().data()); }
    return d;
}
enum class Verdict { Bit, Eps, NotApplicable, Differs };
const char* name(Verdict v) { switch (v) { case Verdict::Bit: return "BIT"; case Verdict::Eps: return "EPS"; case Verdict::NotApplicable: return "n/a"; default: return "DIFF"; } }
Verdict compare(const float* a, const float* b, std::size_t n) {
    if (std::memcmp(a, b, n * sizeof(float)) == 0) return Verdict::Bit;
    double m = 1.0; for (std::size_t i = 0; i < n; ++i) m = std::max(m, std::abs(static_cast<double>(b[i])));
    for (std::size_t i = 0; i < n; ++i) if (std::abs(static_cast<double>(a[i]) - b[i]) > 16.0 * FLT_EPSILON * m) return Verdict::Differs;
    return Verdict::Eps;
}
}  // namespace

TEST_CASE("plan mimics the four fallbacks: every query a fallback takes, a plan policy reproduces", "[plan][plan_mimic]") {
    memory::set_budget_for_test(0);
    std::mt19937 g(7);
    std::map<std::string, std::map<std::string, Verdict>> matrix;   // equation -> column -> verdict
    for (const Case& c : cases()) {
        INFO(c.eq);
        Data d = make(g, c);
        const coo::Equation E = coo::parse_equation(c.eq); REQUIRE(E.valid);
        rt::Output gen; REQUIRE(pl::GeneralPlan::run(E, d.args, gen));          // the generalised fallback (cheapest policy)
        const std::size_t n = gen.dense.size();
        auto& row = matrix[c.eq];
        // F4 tape <- TapePlan (the same steps in the same order)
        {
            tape::Tape T; if (tape::compile(E, d.dims, tape::Options{}, T)) {
                std::vector<float> ref(static_cast<std::size_t>(T.out_numel)); tape::run(T, d.ptr.data(), ref.data());
                rt::Output o; REQUIRE(pl::TapePlan::run(E, d.args, o)); REQUIRE(o.dense.size() == ref.size());
                row["tape/TapePlan"] = compare(o.dense.data(), ref.data(), ref.size()); CHECK(row["tape/TapePlan"] == Verdict::Bit);
                row["tape/General"] = compare(gen.dense.data(), ref.data(), ref.size()); CHECK(row["tape/General"] != Verdict::Differs);
            } else row["tape/TapePlan"] = Verdict::NotApplicable;
        }
        // F3 fused star <- StarPlan
        {
            dense_fused::Kernel k{}; std::vector<std::int64_t> osh;
            const bool kernel_takes = dense_fused::plan(E, d.dims, k, osh);
            rt::Output o; const bool plan_star = pl::StarPlan::run(E, d.args, o);
            if (kernel_takes) {
                std::int64_t on = 1; for (auto e : osh) on *= e;
                std::vector<float> ref(static_cast<std::size_t>(on)); dense_fused::run_into(k, E, d.dims, d.ptr.data(), ref.data());
                // the fused library also holds chain3 kernels (disabled by default): StarPlan is the star only, so a chain3 query is reproduced by the general policies (within eps), not bit for bit
                if (plan_star) { row["star/StarPlan"] = compare(o.dense.data(), ref.data(), ref.size()); CHECK(row["star/StarPlan"] == Verdict::Bit); }
                else row["star/StarPlan"] = Verdict::NotApplicable;
                row["star/General"] = compare(gen.dense.data(), ref.data(), ref.size()); CHECK(row["star/General"] != Verdict::Differs);
            } else { row["star/StarPlan"] = Verdict::NotApplicable; CHECK_FALSE(plan_star); }   // the plan declines exactly what the kernel declines
        }
        // F2 NdVec::einsum <- DenseProgramPlan (Selinger + batched GEMM) and General
        {
            const NdVec ref = NdVec::einsum(E, d.ops);
            REQUIRE(ref.size() == n);
            rt::Output o; REQUIRE(pl::DenseProgramPlan::run(E, d.args, o));
            row["ndvec/DenseProgram"] = compare(o.dense.data(), ref.values().data(), n); CHECK(row["ndvec/DenseProgram"] != Verdict::Differs);
            row["ndvec/General"] = compare(gen.dense.data(), ref.values().data(), n); CHECK(row["ndvec/General"] != Verdict::Differs);
        }
        // F1 the default planner, one forced strategy at a time (dense operands: the strategies that need a sparse operand decline or throw and are n/a)
        for (const coo::Strategy s : {coo::Strategy::DenseFull, coo::Strategy::DenseTiled, coo::Strategy::Gemm, coo::Strategy::PairwiseChain, coo::Strategy::MklSpmm, coo::Strategy::ChainFused, coo::Strategy::SparseJoin}) {
            const std::string col = std::string("planner/") + coo::strategy_name(s);
            try {
                coo::AutoOptions opt; opt.force = static_cast<int>(s); opt.routes = false; coo::PlanInfo info;
                const NdVec ref = coo::einsum_auto_dense(E, d.args, &info, opt);
                if (info.strategy != s || ref.size() != n) { row[col] = Verdict::NotApplicable; continue; }
                row[col] = compare(gen.dense.data(), ref.values().data(), n); CHECK(row[col] != Verdict::Differs);
            } catch (const std::exception&) { row[col] = Verdict::NotApplicable; }
        }
    }
    std::printf("\nmimicry matrix (BIT: equal bits, EPS: equal within 16 eps, n/a: the fallback does not take the query, DIFF: must not happen)\n");
    std::map<std::string, int> cols; for (auto& [e, r] : matrix) for (auto& [c, v] : r) cols[c]++;
    std::printf("%-22s", "equation"); for (auto& [c, k] : cols) std::printf(" %s", c.c_str()); std::printf("\n");
    for (auto& [e, r] : matrix) { std::printf("%-22s", e.c_str()); for (auto& [c, k] : cols) std::printf(" %*s", static_cast<int>(c.size()), r.count(c) ? name(r.at(c)) : "-"); std::printf("\n"); }
}

// A pair with a SPARSE original operand may be run by a registered route (StepKind::Kernel, PlanOptions::kernels): the plan must give the dense reference (within 16 eps) with the option on and off.
TEST_CASE("plan Kernel step: sparse twins run through registered routes, same result as the dense reference", "[plan][plan_kernel]") {
    memory::set_budget_for_test(0);
    std::mt19937 g(11); std::uniform_real_distribution<float> u(-1.f, 1.f), z(0.f, 1.f);
    struct Q { const char* eq; std::vector<std::vector<std::int64_t>> shapes; };
    const std::vector<Q> qs = {{"ij,jk->ik", {{12, 9}, {9, 7}}}, {"bij,bjk->bik", {{3, 6, 5}, {3, 5, 4}}}, {"bi,ia,ac->bc", {{6, 8}, {8, 7}, {7, 5}}}};
    const bool saved = pl::ProgramEnv::get().opt.kernels;
    for (const Q& q : qs) {
        INFO(q.eq);
        std::vector<NdVec> ops; std::vector<std::shared_ptr<coo::Coo>> coos; std::vector<coo::Arg> dense_args, args;
        for (std::size_t i = 0; i < q.shapes.size(); ++i) {
            IntShape s(q.shapes[i].begin(), q.shapes[i].end()); std::size_t n = 1; for (auto e : q.shapes[i]) n *= static_cast<std::size_t>(e);
            std::vector<float> v(n); for (auto& x : v) x = (i == 0 && z(g) < 0.8f) ? 0.f : u(g);   // operand 0 is ~80% zeros
            ops.push_back(NdVec(s, v));
        }
        const coo::Equation E = coo::parse_equation(q.eq); REQUIRE(E.valid);
        for (std::size_t i = 0; i < ops.size(); ++i) {
            coo::Arg a; a.dense = ops[i].values().data(); a.dense_dims.assign(ops[i].shape().begin(), ops[i].shape().end()); dense_args.push_back(a);
            if (i == 0) { coos.push_back(std::make_shared<coo::Coo>(coo::Coo::from_dense(a.dense, a.dense_dims))); coo::Arg s; s.sparse = coos.back().get(); s.twin = a.dense; args.push_back(s); }
            else args.push_back(a);
        }
        const NdVec ref = NdVec::einsum(E, ops);
        for (const bool on : {false, true}) {
            pl::ProgramEnv::get().opt.kernels = on;
            rt::Output o; if (!pl::GeneralPlan::run(E, args, o)) { CHECK(on); continue; }   // off: the plan may decline a sparse operand; on it must not be worse
            if (o.format != rt::Format::Dense) o.convert(rt::Format::Dense);
            REQUIRE(o.dense.size() == ref.size());
            CHECK(compare(o.dense.data(), ref.values().data(), ref.size()) != Verdict::Differs);
            pl::Ctx cx; REQUIRE(pl::Ctx::make(E, args, cx));
            const pl::Program* pr = pl::GeneralPlan::plan_for(cx); REQUIRE(pr);
            int nk = 0; for (int i = 0; i < pr->nsteps; ++i) nk += pr->steps[static_cast<std::size_t>(i)].kind == pl::StepKind::Kernel;
            if (on) CHECK(nk > 0); else CHECK(nk == 0);   // the step really is chosen when the option is on (and never when off)
        }
    }
    pl::ProgramEnv::get().opt.kernels = saved;
}

// The last three operands of a dense chain3 query become ONE Kernel step (a fused chain3 route of the registry): same result as the reference, the step present only with the option on.
TEST_CASE("plan Kernel step: chain3 fused kernel as a three-operand step", "[plan][plan_kernel][plan_chain3]") {
    memory::set_budget_for_test(0);
    std::mt19937 g(5); std::uniform_real_distribution<float> u(-1.f, 1.f);
    const std::vector<std::vector<std::int64_t>> shapes = {{16, 12}, {12, 10}, {10, 14}};
    std::vector<NdVec> ops; std::vector<coo::Arg> args;
    for (const auto& sh : shapes) { IntShape s(sh.begin(), sh.end()); std::size_t n = 1; for (auto e : sh) n *= static_cast<std::size_t>(e); std::vector<float> v(n); for (auto& x : v) x = u(g); ops.push_back(NdVec(s, v)); }
    for (const NdVec& o : ops) { coo::Arg a; a.dense = o.values().data(); a.dense_dims.assign(o.shape().begin(), o.shape().end()); args.push_back(a); }
    const coo::Equation E = coo::parse_equation("ab,bc,cd->ad"); REQUIRE(E.valid);
    const NdVec ref = NdVec::einsum(E, ops);
    const bool saved = pl::ProgramEnv::get().opt.kernels;
    for (const bool on : {false, true}) {
        pl::ProgramEnv::get().opt.kernels = on;
        rt::Output o; REQUIRE(pl::GeneralPlan::run(E, args, o)); REQUIRE(o.dense.size() == ref.size());
        CHECK(compare(o.dense.data(), ref.values().data(), ref.size()) != Verdict::Differs);
        pl::Ctx cx; REQUIRE(pl::Ctx::make(E, args, cx)); const pl::Program* pr = pl::GeneralPlan::plan_for(cx); REQUIRE(pr);
        int k3 = 0; for (int i = 0; i < pr->nsteps; ++i) k3 += pr->steps[static_cast<std::size_t>(i)].kind == pl::StepKind::Kernel && pr->steps[static_cast<std::size_t>(i)].nin == 3;
        if (on) CHECK(k3 == 1); else CHECK(k3 == 0);
    }
    pl::ProgramEnv::get().opt.kernels = saved;
}

// Randomised equivalence: many random einsum queries (1-4 operands, random label sharing, repeated-free, explicit outputs), dense operands. The fallbacks of the engine are the library path (NdVec::einsum) and the
// plan fallbacks (plan.general, plan.dense_program, plan.tape_greedy); every one must give the same result (16 eps scaled by the magnitude), with PlanOptions::kernels off and on.
TEST_CASE("plan fallbacks agree with NdVec::einsum on random dense queries", "[plan][plan_random]") {
    memory::set_budget_for_test(0);
    std::mt19937 g(2026); std::uniform_real_distribution<float> u(-1.f, 1.f);
    const bool saved = pl::ProgramEnv::get().opt.kernels;
    int ran = 0, declined = 0, dense_kernel = 0;
    for (int it = 0; it < 400; ++it) {
        const int nops = 1 + static_cast<int>(g() % 4), nlab = 2 + static_cast<int>(g() % 5);
        std::int64_t ext[8]; for (int l = 0; l < nlab; ++l) ext[l] = 1 + static_cast<std::int64_t>(g() % 5);
        std::string eq; std::vector<std::vector<std::int64_t>> shapes; std::uint32_t used = 0, cnt[8] = {};
        for (int k = 0; k < nops; ++k) {
            int r = 1 + static_cast<int>(g() % 3); std::uint32_t mine = 0; std::vector<std::int64_t> sh;
            for (int a = 0; a < r; ++a) { int l; int tries = 0; do l = static_cast<int>(g() % nlab); while ((mine >> l & 1u) && ++tries < 20); if (mine >> l & 1u) continue; mine |= 1u << l; eq += static_cast<char>('a' + l); sh.push_back(ext[l]); ++cnt[l]; }
            if (sh.empty()) { eq += 'a'; sh.push_back(ext[0]); ++cnt[0]; mine |= 1u; }
            used |= mine; shapes.push_back(sh); if (k + 1 < nops) eq += ',';
        }
        eq += "->"; for (int l = 0; l < nlab; ++l) if ((used >> l & 1u) && (g() % 2 == 0 || cnt[l] == 1)) eq += static_cast<char>('a' + l);
        INFO(eq);
        // a label used by several operands must have one extent: operands were built from ext[] so it does
        std::vector<NdVec> ops; std::vector<coo::Arg> args;
        for (const auto& sh : shapes) { IntShape s(sh.begin(), sh.end()); std::size_t n = 1; for (auto e : sh) n *= static_cast<std::size_t>(e); std::vector<float> v(n); for (auto& x : v) x = u(g); ops.push_back(NdVec(s, v)); }
        for (const NdVec& o : ops) { coo::Arg a; a.dense = o.values().data(); a.dense_dims.assign(o.shape().begin(), o.shape().end()); args.push_back(a); }
        const coo::Equation E = coo::parse_equation(eq); if (!E.valid) continue;
        NdVec ref; try { ref = NdVec::einsum(E, ops); } catch (const std::exception&) { continue; }
        for (const bool on : {false, true}) {
            pl::ProgramEnv::get().opt.kernels = on;
            const auto check = [&](bool ok, rt::Output& o, const char* who) {
                if (!ok) { ++declined; return; }
                ++ran; INFO(who); REQUIRE(o.dense.size() == ref.size());
                CHECK(compare(o.dense.data(), ref.values().data(), ref.size()) != Verdict::Differs);
            };
            { rt::Output o; const bool ok = pl::GeneralPlan::run(E, args, o); check(ok, o, "plan.general");
              if (on && ok) { pl::Ctx cx; if (pl::Ctx::make(E, args, cx)) if (const pl::Program* pr = pl::GeneralPlan::plan_for(cx)) for (int i = 0; i < pr->nsteps; ++i) if (pr->steps[static_cast<std::size_t>(i)].kind == pl::StepKind::Kernel) { ++dense_kernel; break; } } }
            { rt::Output o; const bool ok = pl::DenseProgramPlan::run(E, args, o); check(ok, o, "plan.dense_program"); }
            { rt::Output o; const bool ok = pl::TapeGreedyPlan::run(E, args, o); check(ok, o, "plan.tape_greedy"); }
        }
    }
    pl::ProgramEnv::get().opt.kernels = saved;
    std::printf("random plan equivalence: %d runs compared, %d declined, %d dense plans with a Kernel step\n", ran, declined, dense_kernel);
    CHECK(ran > 400);
}

// Randomised equivalence with SPARSE operands: every query of the dense random test, with one random operand replaced by its COO twin (about 70% zeros). The plan (kernels off and on) must give the dense result.
TEST_CASE("plan fallbacks agree with NdVec::einsum on random queries with a sparse operand", "[plan][plan_random_sparse]") {
    memory::set_budget_for_test(0);
    std::mt19937 g(4242); std::uniform_real_distribution<float> u(-1.f, 1.f), z(0.f, 1.f);
    const bool saved = pl::ProgramEnv::get().opt.kernels;
    int ran = 0, declined = 0, with_kernel = 0;
    for (int it = 0; it < 300; ++it) {
        const int nops = 2 + static_cast<int>(g() % 3), nlab = 2 + static_cast<int>(g() % 4);
        std::int64_t ext[8]; for (int l = 0; l < nlab; ++l) ext[l] = 2 + static_cast<std::int64_t>(g() % 4);
        std::string eq; std::vector<std::vector<std::int64_t>> shapes; std::uint32_t used = 0;
        for (int k = 0; k < nops; ++k) {
            std::uint32_t mine = 0; std::vector<std::int64_t> sh; const int r = 1 + static_cast<int>(g() % 3);
            for (int a = 0; a < r; ++a) { const int l = static_cast<int>(g() % nlab); if (mine >> l & 1u) continue; mine |= 1u << l; eq += static_cast<char>('a' + l); sh.push_back(ext[l]); }
            if (sh.empty()) { eq += 'a'; sh.push_back(ext[0]); mine |= 1u; }
            used |= mine; shapes.push_back(sh); if (k + 1 < nops) eq += ',';
        }
        eq += "->"; for (int l = 0; l < nlab; ++l) if ((used >> l & 1u) && g() % 2 == 0) eq += static_cast<char>('a' + l);
        INFO(eq);
        const coo::Equation E = coo::parse_equation(eq); if (!E.valid) continue;
        const std::size_t sp = g() % static_cast<std::size_t>(nops);
        std::vector<NdVec> ops; std::vector<std::shared_ptr<coo::Coo>> coos; std::vector<coo::Arg> args;
        for (std::size_t i = 0; i < shapes.size(); ++i) {
            IntShape s(shapes[i].begin(), shapes[i].end()); std::size_t n = 1; for (auto e : shapes[i]) n *= static_cast<std::size_t>(e);
            std::vector<float> v(n); for (auto& x : v) x = (i == sp && z(g) < 0.7f) ? 0.f : u(g); ops.push_back(NdVec(s, v));
        }
        for (std::size_t i = 0; i < ops.size(); ++i) {
            coo::Arg a; a.dense = ops[i].values().data(); a.dense_dims.assign(ops[i].shape().begin(), ops[i].shape().end());
            if (i == sp) { coos.push_back(std::make_shared<coo::Coo>(coo::Coo::from_dense(a.dense, a.dense_dims))); coo::Arg s; s.sparse = coos.back().get(); s.twin = a.dense; args.push_back(s); }
            else args.push_back(a);
        }
        NdVec ref; try { ref = NdVec::einsum(E, ops); } catch (const std::exception&) { continue; }
        for (const bool on : {false, true}) {
            pl::ProgramEnv::get().opt.kernels = on;
            rt::Output o; if (!pl::GeneralPlan::run(E, args, o)) { ++declined; continue; }
            if (o.format != rt::Format::Dense) o.convert(rt::Format::Dense);
            ++ran; REQUIRE(o.dense.size() == ref.size());
            CHECK(compare(o.dense.data(), ref.values().data(), ref.size()) != Verdict::Differs);
            if (on) { pl::Ctx cx; if (pl::Ctx::make(E, args, cx)) if (const pl::Program* pr = pl::GeneralPlan::plan_for(cx)) for (int i = 0; i < pr->nsteps; ++i) if (pr->steps[static_cast<std::size_t>(i)].kind == pl::StepKind::Kernel) { ++with_kernel; break; } }
        }
    }
    pl::ProgramEnv::get().opt.kernels = saved;
    std::printf("random sparse plan equivalence: %d runs compared, %d declined, %d plans with a Kernel step\n", ran, declined, with_kernel);
    CHECK(ran > 300);
}

// Dense pairs of realistic size: the registered route is used only when the ranking prices it below the plan's own step. Reported (not asserted: it depends on the fitted models), the result is checked.
TEST_CASE("plan Kernel step: dense pairs at size, route chosen only when priced below the plan's own step", "[plan][plan_kernel][plan_kernel_dense]") {
    memory::set_budget_for_test(0);
    std::mt19937 g(9); std::uniform_real_distribution<float> u(-1.f, 1.f);
    struct Q { const char* eq; std::vector<std::vector<std::int64_t>> shapes; };
    const std::vector<Q> qs = {{"ij,jk->ik", {{256, 256}, {256, 256}}}, {"bij,bjk->bik", {{8, 64, 64}, {8, 64, 64}}}, {"sa,sb,sc->s", {{4096, 16}, {4096, 16}, {4096, 16}}}, {"ab,bc,cd->ad", {{128, 128}, {128, 128}, {128, 128}}}};
    const bool saved = pl::ProgramEnv::get().opt.kernels;
    for (const Q& q : qs) {
        INFO(q.eq);
        std::vector<NdVec> ops; std::vector<coo::Arg> args;
        for (const auto& sh : q.shapes) { IntShape s(sh.begin(), sh.end()); std::size_t n = 1; for (auto e : sh) n *= static_cast<std::size_t>(e); std::vector<float> v(n); for (auto& x : v) x = u(g); ops.push_back(NdVec(s, v)); }
        for (const NdVec& o : ops) { coo::Arg a; a.dense = o.values().data(); a.dense_dims.assign(o.shape().begin(), o.shape().end()); args.push_back(a); }
        const coo::Equation E = coo::parse_equation(q.eq); REQUIRE(E.valid);
        const NdVec ref = NdVec::einsum(E, ops);
        pl::ProgramEnv::get().opt.kernels = true;
        rt::Output o; REQUIRE(pl::GeneralPlan::run(E, args, o)); REQUIRE(o.dense.size() == ref.size());
        CHECK(compare(o.dense.data(), ref.values().data(), ref.size()) != Verdict::Differs);
        pl::Ctx cx; REQUIRE(pl::Ctx::make(E, args, cx)); const pl::Program* pr = pl::GeneralPlan::plan_for(cx); REQUIRE(pr);
        int nk = 0; for (int i = 0; i < pr->nsteps; ++i) nk += pr->steps[static_cast<std::size_t>(i)].kind == pl::StepKind::Kernel;
        std::printf("dense %-14s steps=%d kernel steps=%d\n", q.eq, pr->nsteps, nk);
    }
    pl::ProgramEnv::get().opt.kernels = saved;
}

// The candidate-mask path: NdVec::einsum(E, ops, mask) (the legacy engine, mask = operands it may treat as sparse), the plan with the masked operands as COO views, and the engine entry
// (einsum_engine_run: the plan fallback when built with LOGDS_PLAN_FALLBACK, the legacy engine otherwise) must agree with the dense reference for every mask.
TEST_CASE("candidate-mask path: legacy engine, plan with sparse views and the engine entry agree", "[plan][plan_mask]") {
    memory::set_budget_for_test(0);
    std::mt19937 g(77); std::uniform_real_distribution<float> u(-1.f, 1.f), z(0.f, 1.f);
    const bool saved = pl::ProgramEnv::get().opt.kernels; pl::ProgramEnv::get().opt.kernels = true;
    int ran = 0;
    for (int it = 0; it < 200; ++it) {
        const int nops = 2 + static_cast<int>(g() % 3), nlab = 2 + static_cast<int>(g() % 4);
        std::int64_t ext[8]; for (int l = 0; l < nlab; ++l) ext[l] = 2 + static_cast<std::int64_t>(g() % 4);
        std::string eq; std::vector<std::vector<std::int64_t>> shapes; std::uint32_t used = 0;
        for (int k = 0; k < nops; ++k) {
            std::uint32_t mine = 0; std::vector<std::int64_t> sh; const int r = 1 + static_cast<int>(g() % 3);
            for (int a = 0; a < r; ++a) { const int l = static_cast<int>(g() % nlab); if (mine >> l & 1u) continue; mine |= 1u << l; eq += static_cast<char>('a' + l); sh.push_back(ext[l]); }
            if (sh.empty()) { eq += 'a'; sh.push_back(ext[0]); mine |= 1u; }
            used |= mine; shapes.push_back(sh); if (k + 1 < nops) eq += ',';
        }
        eq += "->"; for (int l = 0; l < nlab; ++l) if ((used >> l & 1u) && g() % 2 == 0) eq += static_cast<char>('a' + l);
        INFO(eq);
        const coo::Equation E = coo::parse_equation(eq); if (!E.valid) continue;
        const std::uint32_t mask = static_cast<std::uint32_t>(g() % (1u << nops));
        std::vector<NdVec> ops;
        for (std::size_t i = 0; i < shapes.size(); ++i) {
            IntShape s(shapes[i].begin(), shapes[i].end()); std::size_t n = 1; for (auto e : shapes[i]) n *= static_cast<std::size_t>(e);
            std::vector<float> v(n); for (auto& x : v) x = (((mask >> i) & 1u) && z(g) < 0.7f) ? 0.f : u(g); ops.push_back(NdVec(s, v));
        }
        NdVec ref; try { ref = NdVec::einsum(E, ops, 0u); } catch (const std::exception&) { continue; }
        {   // legacy engine with the mask
            const NdVec y = NdVec::einsum(E, ops, mask); REQUIRE(y.size() == ref.size());
            CHECK(compare(y.values().data(), ref.values().data(), ref.size()) != Verdict::Differs);
        }
        {   // the plan with the masked operands as COO views
            std::vector<coo::Coo> views; views.reserve(ops.size()); std::vector<coo::Arg> args;
            for (std::size_t i = 0; i < ops.size(); ++i) {
                coo::Arg a; a.dense_dims.assign(ops[i].shape().begin(), ops[i].shape().end());
                if ((mask >> i) & 1u) { views.push_back(coo::Coo::from_dense(ops[i].values().data(), a.dense_dims)); a.sparse = &views.back(); a.twin = ops[i].values().data(); } else a.dense = ops[i].values().data();
                args.push_back(std::move(a));
            }
            rt::Output o; if (pl::GeneralPlan::run(E, args, o)) { if (o.format != rt::Format::Dense) o.convert(rt::Format::Dense); REQUIRE(o.dense.size() == ref.size()); CHECK(compare(o.dense.data(), ref.values().data(), ref.size()) != Verdict::Differs); ++ran; }
        }
        {   // the engine entry
            EinsumEngineScope scope(EinsumEngine::Auto);
            const NdVec y = einsum_engine_run(eq, ops, mask, nullptr); REQUIRE(y.size() == ref.size());
            CHECK(compare(y.values().data(), ref.values().data(), ref.size()) != Verdict::Differs);
        }
    }
    pl::ProgramEnv::get().opt.kernels = saved;
    CHECK(ran > 100);
}
