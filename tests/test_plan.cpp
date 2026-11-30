// plan.hpp (P0 of the generalised fallback): the five stages compose into a type that satisfies `Algorithm` and becomes a route; the toy instance below (one Naive step) equals NdVec::einsum_reference
// on equations of every structure class, declines what it cannot run, and its descriptors (Ctx) equal the header features. Nothing is registered: the route registry is unchanged.
#include <catch2/catch_test_macros.hpp>
#include <random>
#include <string>
#include "logds/AGREE/computation_graph/components/nodes/ForeSum/routes/plan.hpp"
#include "logds/AGREE/computation_graph/operands/backends/std/nd_vec_tensor.hpp"
#include "logds/AGREE/computation_graph/operands/intermediate/sparse_coo.hpp"
using namespace logds::AGREE;
namespace rt = logds::AGREE::coo::routes;
namespace pl = logds::AGREE::coo::routes::plan;

namespace {
struct ToyTraits {
    static constexpr std::string_view name = "plan.toy.naive", family = "plan", summary = "reference loop nest over every label (test instance of the plan stages)", inputs = "any einsum without a repeated label; dense operands (a sparse one through its twin); up to 8 operands", backward_of = "";
    static constexpr rt::Phase phase = rt::Phase::Any;
    static constexpr rt::Witness witness = rt::Witness{"ij,jk->ik", "D:3x4 D:4x2", false};
    static constexpr rt::Format native = rt::Format::Dense;
    static constexpr bool automatic = false, parallel = false, exploits_pattern = false;
    static constexpr std::array library = {rt::Term{"1"}, rt::Term{"flops"}};
    static constexpr std::array cold = {rt::Term{"1", 1e3}};
    static constexpr std::array sources = {rt::Source{rt::SourceKind::Own, "own: test instance of the plan stages"}};
    static constexpr rt::Complexity complexity = {"O(product of the label extents)", "O(output)"};
};
struct ToyCost { static double cost(const pl::Ctx& c) { return c.dflops; } };
struct ToyDecompose {
    static bool decompose(const pl::Ctx& c, pl::Plan& p) {
        const coo::Equation& E = *c.E;
        if (E.has_repeat || E.nin > pl::kMaxStepIn) return false;
        pl::Step st; st.kind = pl::StepKind::Naive; st.nin = E.nin;
        for (std::size_t k = 0; k < E.nin; ++k) {
            if (!c.dense_ok[k]) return false;
            const coo::Arg& x = (*c.args)[k]; const coo::Dims& d = x.sparse ? x.sparse->dims : x.dense_dims;
            if (d.size() != E.rank[k]) return false;
            pl::Slot s; s.layout = pl::Layout::Dense; s.rank = E.rank[k]; s.numel = 1;
            for (std::size_t a = 0; a < d.size(); ++a) { s.dim[a] = d[a]; s.numel *= d[a]; }
            const int id = p.add_slot(s); if (id < 0) return false; st.in[k] = static_cast<std::int8_t>(id);
        }
        pl::Slot r; r.layout = pl::Layout::Dense; r.rank = E.nout; r.numel = 1;
        for (int i = 0; i < E.nout; ++i) { r.dim[static_cast<std::size_t>(i)] = static_cast<std::int64_t>(c.ext[E.out[static_cast<std::size_t>(i)]]); r.numel *= r.dim[static_cast<std::size_t>(i)]; }
        const int out = p.add_slot(r); if (out < 0) return false;
        st.out = static_cast<std::int8_t>(out); p.result = st.out;
        return p.add_step(st);
    }
};
struct ToyKernels {
    static bool run_step(const pl::Ctx& c, const pl::Plan& p, int i, const pl::Workspace& w) {
        const pl::Step& st = p.steps[static_cast<std::size_t>(i)];
        if (st.kind != pl::StepKind::Naive) return false;
        const coo::Equation& E = *c.E; const int nl = E.nlab;
        std::array<std::array<std::int64_t, coo::kEqMaxLabels>, coo::kEqMaxOps> ls{};   // stride of label l in operand k (0 when the operand lacks it)
        for (std::size_t k = 0; k < E.nin; ++k) {
            const pl::Slot& s = p.slots[static_cast<std::size_t>(st.in[k])]; std::int64_t stride = 1;
            for (int a = static_cast<int>(s.rank) - 1; a >= 0; --a) { ls[k][E.lab[k][static_cast<std::size_t>(a)]] = stride; stride *= s.dim[static_cast<std::size_t>(a)]; }
        }
        std::array<std::int64_t, coo::kEqMaxLabels> os{}; {
            const pl::Slot& s = p.slots[static_cast<std::size_t>(st.out)]; std::int64_t stride = 1;
            for (int a = static_cast<int>(s.rank) - 1; a >= 0; --a) { os[E.out[static_cast<std::size_t>(a)]] = stride; stride *= s.dim[static_cast<std::size_t>(a)]; }
        }
        float* out = w.write(p, st.out); const std::int64_t on = p.slots[static_cast<std::size_t>(st.out)].numel;
        std::fill(out, out + on, 0.f);
        std::array<std::int64_t, coo::kEqMaxLabels> ext{}, idx{};
        for (int l = 0; l < nl; ++l) { ext[static_cast<std::size_t>(l)] = static_cast<std::int64_t>(c.ext[static_cast<std::size_t>(l)]); if (ext[static_cast<std::size_t>(l)] == 0) return true; }   // an empty extent: nothing to sum
        for (;;) {
            float prod = 1.f; std::int64_t oo = 0;
            for (std::size_t k = 0; k < E.nin; ++k) { std::int64_t o = 0; for (int l = 0; l < nl; ++l) o += idx[static_cast<std::size_t>(l)] * ls[k][static_cast<std::size_t>(l)]; prod *= w.read(p, st.in[k])[o]; }
            for (int l = 0; l < nl; ++l) oo += idx[static_cast<std::size_t>(l)] * os[static_cast<std::size_t>(l)];
            out[oo] += prod;
            int l = nl - 1; while (l >= 0 && ++idx[static_cast<std::size_t>(l)] == ext[static_cast<std::size_t>(l)]) idx[static_cast<std::size_t>(l--)] = 0;
            if (l < 0) break;
        }
        return true;
    }
};
using Toy = pl::PlannedAlgorithm<ToyTraits, ToyCost, ToyDecompose, pl::BumpOrder, ToyKernels, pl::DenseEmit>;
static_assert(rt::Algorithm<Toy>, "a planned algorithm is an Algorithm: it becomes a route");

struct Dense { std::vector<NdVec> ops; std::vector<coo::Arg> args; };
Dense make_args(std::mt19937& g, const std::vector<std::vector<std::int64_t>>& shapes) {
    Dense d; std::uniform_real_distribution<float> u(-1.f, 1.f);
    for (const auto& sh : shapes) { IntShape s(sh.begin(), sh.end()); std::size_t n = 1; for (auto e : sh) n *= static_cast<std::size_t>(e); std::vector<float> v(n); for (auto& x : v) x = u(g); d.ops.push_back(NdVec(s, std::move(v))); }
    for (const NdVec& o : d.ops) { coo::Arg a; a.dense = o.values().data(); a.dense_dims.assign(o.shape().begin(), o.shape().end()); d.args.push_back(a); }
    return d;
}
}  // namespace

TEST_CASE("plan: the toy instance is an Algorithm and builds a route without touching the registry", "[plan][routes]") {
    const std::size_t before = rt::route_names().size();
    const rt::Route r = rt::make_route<Toy>();
    CHECK(r.name == "plan.toy.naive"); CHECK_FALSE(r.automatic); CHECK(r.native == rt::Format::Dense); CHECK(static_cast<bool>(r.probe)); CHECK(static_cast<bool>(r.run));
    CHECK(rt::route_names().size() == before);   // make_route does not register
}

TEST_CASE("plan: the toy instance equals the reference on every structure class", "[plan][einsum]") {
    std::mt19937 g(7);
    struct Q { const char* eq; std::vector<std::vector<std::int64_t>> shapes; };
    const std::vector<Q> qs = {
        {"ij,jk->ik", {{3, 4}, {4, 5}}},                         // matmul
        {"bij,bjk->bik", {{2, 3, 4}, {2, 4, 3}}},                // batched
        {"ab,cd->abcd", {{2, 3}, {3, 2}}},                       // outer
        {"sa,sb,sc->s", {{4, 3}, {4, 2}, {4, 5}}},               // star
        {"bi,ia,ac->bc", {{3, 4}, {4, 5}, {5, 2}}},              // chain3
        {"ij,jk,ki->", {{3, 4}, {4, 5}, {5, 3}}},                // triangle, scalar output
        {"ijk->ki", {{2, 3, 4}}},                                // one operand: reduction and permutation
        {"abc->cab", {{2, 3, 4}}},                               // one operand: permutation
        {"a,a,a,a,a->a", {{5}, {5}, {5}, {5}, {5}}},             // five operands
        {"ij,jk->ik", {{3, 1}, {1, 4}}},                         // a label of extent 1
    };
    for (const Q& q : qs) {
        INFO(q.eq);
        Dense d = make_args(g, q.shapes);
        const coo::Equation E = coo::parse_equation(q.eq); REQUIRE(E.valid);
        coo::routes::Feat f; REQUIRE(Toy::probe(E, d.args, f));
        coo::routes::Output o; REQUIRE(Toy::run(E, d.args, o));
        const NdVec ref = NdVec::einsum_reference(q.eq, d.ops);
        REQUIRE(o.dense.size() == ref.size());
        double m = 1e-6, e = 0; for (std::size_t i = 0; i < ref.size(); ++i) { m = std::max(m, std::abs(static_cast<double>(ref.values()[i]))); e = std::max(e, std::abs(static_cast<double>(o.dense.data()[i]) - ref.values()[i])); }
        CHECK(e / m <= 1e-5);
        CHECK(o.dims.size() == E.nout);
    }
}

TEST_CASE("plan: Ctx equals the header features; the estimate is the cost stage; declined queries are +inf", "[plan]") {
    std::mt19937 g(11);
    Dense d = make_args(g, {{3, 4}, {4, 5}, {5, 3}});
    const coo::Equation E = coo::parse_equation("ij,jk,ki->"); pl::Ctx c; REQUIRE(pl::Ctx::make(E, d.args, c));
    coo::routes::Feat f; coo::routes::header_features(E, d.args, f);
    CHECK(c.dflops == f.v[coo::routes::feature_id("dflops")]); CHECK(c.anumel == f.v[coo::routes::feature_id("anumel")]);
    CHECK(c.dflops == 3.0 * 4 * 5); CHECK(c.out_cells == 1.0); CHECK(c.summed);
    CHECK(Toy::estimate(E, d.args) == 60.0);
    const coo::Equation diag = coo::parse_equation("ii->i"); Dense sq = make_args(g, {{3, 3}});
    CHECK(Toy::estimate(diag, sq.args) == std::numeric_limits<double>::infinity());   // a diagonal: the decomposition declines
    coo::routes::Feat f2; CHECK_FALSE(Toy::probe(diag, sq.args, f2));
    // an operand held sparse with no dense twin cannot be read: declined; with its twin it runs
    const coo::Coo sp = coo::Coo::from_sorted_unique(coo::Dims{2, 3}, {}, {});
    coo::Arg a; a.sparse = &sp; const std::vector<float> zeros(6, 0.f);
    const coo::Equation s2 = coo::parse_equation("ij->j");
    CHECK(Toy::estimate(s2, std::vector<coo::Arg>{a}) == std::numeric_limits<double>::infinity());
    a.twin = zeros.data(); coo::routes::Output o;
    REQUIRE(Toy::run(s2, std::vector<coo::Arg>{a}, o)); CHECK(o.dense.size() == 3);
    // fewer arguments than operands: no description of the query
    pl::Ctx bad; CHECK_FALSE(pl::Ctx::make(E, std::vector<coo::Arg>{d.args[0]}, bad));
}
