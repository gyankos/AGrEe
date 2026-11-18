// The universal einsum tape (backends/tape.hpp): CORRECTNESS ONLY - random equations (repeated labels = diagonals, scalar outputs, permuted outputs, 1..4 operands) against NdVec::einsum_reference,
// every kernel exercised (default planner, strided iterator only, forced tile-and-pack, no Hadamard pass), the star decomposition, and the route entry with sparse operands (twin / densified).
// No timings, no table rows: the tape is outside the experiments (future work).
#include <catch2/catch_test_macros.hpp>
#include <random>
#include <string>
#include "logds/AGREE/computation_graph/components/nodes/ForeSum/compiled/tape.hpp"
#include "logds/AGREE/computation_graph/operands/backends/std/nd_vec_tensor.hpp"
#include "logds/AGREE/computation_graph/components/nodes/ForeSum/routes/routes.hpp"
#include "logds/AGREE/computation_graph/operands/intermediate/sparse_coo.hpp"
#include "logds/AGREE/computation_graph/components/nodes/ForeSum/kernels/sparse_coo_kernels.hpp"
using namespace logds::AGREE;
namespace {
struct Case { std::string eq; std::vector<NdVec> ops; };
Case random_case(std::mt19937& g, bool repeats) {
    auto pick = [&](int lo, int hi) { return std::uniform_int_distribution<int>(lo, hi)(g); };
    int ext[5]; for (int& e : ext) e = pick(1, 5);
    const int nin = pick(1, 4); std::string eq; std::string used; std::vector<std::string> ins;
    for (int k = 0; k < nin; ++k) {
        std::string s; const int rank = pick(1, 3);
        for (int a = 0; a < rank; ++a) { char c; do { c = static_cast<char>('a' + pick(0, 4)); } while (!repeats && s.find(c) != std::string::npos); s += c; if (used.find(c) == std::string::npos) used += c; }
        ins.push_back(s);
    }
    std::string out = used; std::shuffle(out.begin(), out.end(), g); out.resize(static_cast<std::size_t>(pick(0, static_cast<int>(out.size()))));
    for (std::size_t k = 0; k < ins.size(); ++k) eq += (k ? "," : "") + ins[k];
    eq += "->" + out;
    Case c; c.eq = eq; std::uniform_real_distribution<float> u(-1.f, 1.f), z(0.f, 1.f);
    for (const std::string& s : ins) { IntShape sh; for (char ch : s) sh.push_back(ext[ch - 'a']); std::size_t n = 1; for (auto d : sh) n *= static_cast<std::size_t>(d); std::vector<float> v(n); for (auto& x : v) x = z(g) < 0.3f ? 0.f : u(g); c.ops.push_back(NdVec(sh, std::move(v))); }
    return c;
}
// runs the tape; false when the tape declines the query (outside its scope), which is allowed
bool run_tape(const std::string& eq, const std::vector<NdVec>& ops, const tape::Options& opt, std::vector<float>& out, tape::Tape* keep = nullptr) {
    const coo::Equation E = coo::parse_equation(eq); if (!E.valid) return false;
    std::vector<std::vector<std::int64_t>> dims; std::vector<const float*> p;
    for (const NdVec& o : ops) { dims.emplace_back(o.shape().begin(), o.shape().end()); p.push_back(o.values().data()); }
    tape::Tape t; if (!tape::compile(E, dims, opt, t)) return false;
    out.assign(static_cast<std::size_t>(t.out_numel), 0.f); tape::run(t, p.data(), out.data()); if (keep) *keep = t; return true;
}
double rel_err(const std::vector<float>& got, const NdVec& ref) {
    REQUIRE(got.size() == ref.size());
    double m = 1e-6, e = 0; const float* r = ref.values().data(); for (std::size_t i = 0; i < got.size(); ++i) { m = std::max(m, std::abs(static_cast<double>(r[i]))); e = std::max(e, std::abs(static_cast<double>(got[i]) - r[i])); }
    return e / m;
}
}  // namespace

TEST_CASE("tape: random equations equal the reference in every kernel configuration", "[tape][einsum]") {
    std::mt19937 g(20240611); int ran = 0, declined = 0, skipped = 0;
    std::vector<tape::Options> cfgs(4); cfgs[1].force_strided = true; cfgs[2].force_tilepack = true; cfgs[3].hadamard = false;
    for (int it = 0; it < 600; ++it) {
        const Case c = random_case(g, /*repeats=*/it % 3 == 0);
        NdVec ref; try { ref = NdVec::einsum_reference(c.eq, c.ops); } catch (const std::exception&) { ++skipped; continue; }
        for (std::size_t ci = 0; ci < cfgs.size(); ++ci) {
            std::vector<float> got; if (!run_tape(c.eq, c.ops, cfgs[ci], got)) { ++declined; continue; }
            INFO(c.eq << " config " << ci); CHECK(rel_err(got, ref) <= 2e-4); ++ran;
        }
    }
    INFO("ran " << ran << " declined " << declined << " reference-rejected " << skipped); CHECK(ran > 1500);
}

TEST_CASE("tape: the star decomposes into three row reduces and ONE fused Hadamard-reduce; diagonals, scalars, permutations, ragged tiles", "[tape][einsum]") {
    std::mt19937 g(7); std::uniform_real_distribution<float> u(-1.f, 1.f);
    auto mk = [&](std::initializer_list<int> sh) { IntShape s(sh.begin(), sh.end()); std::size_t n = 1; for (int d : sh) n *= static_cast<std::size_t>(d); std::vector<float> v(n); for (auto& x : v) x = u(g); return NdVec(s, std::move(v)); };
    {   // star: sbx,sby,sbz->s
        const std::vector<NdVec> ops{mk({6, 5, 17}), mk({6, 5, 9}), mk({6, 5, 33})}; std::vector<float> got; tape::Tape t;
        REQUIRE(run_tape("sbx,sby,sbz->s", ops, tape::Options{}, got, &t));
        REQUIRE(t.nsteps == 4); CHECK(t.steps[0].kind == tape::Kind::RowReduce); CHECK(t.steps[1].kind == tape::Kind::RowReduce); CHECK(t.steps[2].kind == tape::Kind::RowReduce);
        CHECK(t.steps[3].kind == tape::Kind::Hadamard); CHECK(t.steps[3].nin == 3); CHECK(t.steps[3].outer == 6); CHECK(t.steps[3].inner == 5);
        CHECK(rel_err(got, NdVec::einsum_reference("sbx,sby,sbz->s", ops)) <= 2e-4);
    }
    struct C { const char* eq; std::vector<IntShape> sh; };
    const std::vector<C> cases{{"ii->i", {{7, 7}}}, {"ii->", {{9, 9}}}, {"iij,jk->ik", {{4, 4, 5}, {5, 6}}}, {"ij->ji", {{5, 8}}}, {"ab,ab->", {{5, 7}, {5, 7}}}, {"abc->ca", {{3, 4, 5}}}, {"i,i,i->", {{33}, {33}, {33}}}};
    for (const C& c : cases) {
        std::vector<NdVec> ops; for (const IntShape& s : c.sh) { std::vector<std::int64_t> d(s.begin(), s.end()); std::size_t n = 1; for (auto x : d) n *= static_cast<std::size_t>(x); std::vector<float> v(n); for (auto& x : v) x = u(g); ops.push_back(NdVec(s, std::move(v))); }
        std::vector<float> got; INFO(c.eq); REQUIRE(run_tape(c.eq, ops, tape::Options{}, got)); CHECK(rel_err(got, NdVec::einsum_reference(c.eq, ops)) <= 2e-4);
    }
    {   // ragged tiles: M, N, K not multiples of the tile, plain / batched / permuted
        tape::Options o; o.force_tilepack = true; std::vector<float> got; tape::Tape t;
        for (const char* eq : {"mk,kn->mn", "bmk,bkn->bmn", "km,nk->mn", "bkm,bnk->bnm"}) {
            const bool batched = std::string(eq).find('b') != std::string::npos; const std::string e(eq);
            const IntShape a = e == "mk,kn->mn" ? IntShape{130, 150} : e == "bmk,bkn->bmn" ? IntShape{3, 70, 90} : e == "km,nk->mn" ? IntShape{150, 130} : IntShape{3, 90, 70};
            const IntShape b = e == "mk,kn->mn" ? IntShape{150, 70} : e == "bmk,bkn->bmn" ? IntShape{3, 90, 71} : e == "km,nk->mn" ? IntShape{70, 150} : IntShape{3, 71, 90};
            auto mkv = [&](const IntShape& s) { std::size_t n = 1; for (auto d : s) n *= static_cast<std::size_t>(d); std::vector<float> v(n); for (auto& x : v) x = u(g); return NdVec(s, std::move(v)); };
            const std::vector<NdVec> ops{mkv(a), mkv(b)}; INFO(eq << (batched ? " batched" : ""));
            REQUIRE(run_tape(eq, ops, o, got, &t)); bool tiled = false; for (int s = 0; s < t.nsteps; ++s) tiled |= t.steps[static_cast<std::size_t>(s)].kind == tape::Kind::TilePack;
            CHECK(tiled); CHECK(rel_err(got, NdVec::einsum_reference(eq, ops)) <= 3e-4);
        }
    }
}

TEST_CASE("tape: the route (forced by name) takes sparse operands through their twin or by densifying them", "[tape][einsum][routes]") {
    std::mt19937 g(3); std::uniform_real_distribution<float> u(-1.f, 1.f), z(0.f, 1.f);
    std::vector<float> X(8 * 12), W(12 * 5); for (auto& x : X) x = z(g) < 0.15f ? u(g) : 0.f; for (auto& x : W) x = u(g);
    const coo::Equation& E = *coo::compile_equation("ij,jk->ik");
    const coo::Coo S = coo::Coo::from_dense(X.data(), {8, 12});
    NdVec ref = NdVec::einsum_reference("ij,jk->ik", {NdVec(IntShape{8, 12}, std::vector<float>(X)), NdVec(IntShape{12, 5}, std::vector<float>(W))});
    for (bool twin : {true, false}) {
        std::vector<coo::Arg> args(2); args[0].sparse = &S; if (twin) args[0].twin = X.data(); args[1].dense = W.data(); args[1].dense_dims = {12, 5};
        coo::routes::Request rq; rq.force = "tape.compose"; coo::routes::Output o; coo::routes::RouteInfo info;
        REQUIRE(coo::routes::run_routed(E, args, rq, o, &info)); o.convert(coo::routes::Format::Dense);
        std::vector<float> got(o.dense.data(), o.dense.data() + ref.size()); INFO(std::string(twin ? "twin" : "densified")); CHECK(rel_err(got, ref) <= 2e-4);
    }
}
