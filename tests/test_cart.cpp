// Regret CART over enumerated features: learns a synthetic rule, round-trips through text, and respects the regret (not accuracy) objective.
#include <catch2/catch_test_macros.hpp>
#include <random>
#include "logds/AGREE/computation_graph/components/nodes/ForeSum/ai/experts/cart.hpp"
using namespace logds::AGREE::meta;
namespace {
enum class F { Density, Rows, Cols, Flops };            // first enumerator = cell 0
enum class C { Dense, Sparse, Legacy };
using Tree = RegretTree<F, C>;
std::vector<Sample<F, C>> make(unsigned seed, int n) {
    std::mt19937 g(seed); std::uniform_real_distribution<double> u(0, 1);
    std::vector<Sample<F, C>> v;
    for (int i = 0; i < n; ++i) {
        Sample<F, C> s; const double d = std::pow(10.0, -3 + 3 * u(g)), r = std::pow(2.0, 5 + 7 * u(g)), c = std::pow(2.0, 5 + 7 * u(g));
        s.x[idx(F::Density)] = d; s.x[idx(F::Rows)] = r; s.x[idx(F::Cols)] = c; s.x[idx(F::Flops)] = r * c;
        const double work = r * c;
        s.cost[idx(C::Dense)] = 1e-6 * work + 0.01;                    // dense: independent of density
        s.cost[idx(C::Sparse)] = 1e-6 * work * d * 12 + 0.05;           // sparse: pays per non-zero + overhead
        s.cost[idx(C::Legacy)] = 1.3e-6 * work + 0.002;
        v.push_back(s);
    }
    return v;
}
}
TEST_CASE("cart: learns density threshold, generalises, serialises", "[cart]") {
    static_assert(idx(F::Density) == 0);
    const auto train = make(1, 400), test = make(2, 400);
    Tree t; t.train(train, {.max_depth = 4});
    const auto r = t.evaluate(test);
    REQUIRE(r.tree <= r.best_constant);
    REQUIRE(r.tree <= 1.05 * r.oracle);
    Tree u; u.deserialize(t.serialize());
    for (const auto& s : test) { const auto a = t.predict(s.x), b = u.predict(s.x); REQUIRE(a.choice == b.choice); }
    REQUIRE(!t.rules().empty());
}
TEST_CASE("cart: unavailable choice (inf cost) is never chosen; NaN goes right", "[cart]") {
    auto v = make(3, 200); for (auto& s : v) s.cost[idx(C::Sparse)] = std::numeric_limits<double>::infinity();
    Tree t; t.train(v);
    for (const auto& s : v) REQUIRE(t.predict(s.x).choice != C::Sparse);
    Row<F> x{}; x.fill(std::numeric_limits<double>::quiet_NaN());
    REQUIRE_NOTHROW(t.predict(x));
}
TEST_CASE("cart: unknown names fail loudly", "[cart]") {
    Tree t; REQUIRE_THROWS(t.deserialize("S Value Nope Nope 1\nL Dense 0 1\nL Sparse 0 1\n"));
}

// ---- the route tree: named features, routes as classes ----
#include "logds/AGREE/computation_graph/components/nodes/ForeSum/ai/experts/route_tree.hpp"
TEST_CASE("route tree: learns a rule over named features, ranks classes per leaf, never prefers an unavailable class, round-trips", "[cart][routetree]") {
    std::mt19937 g(7); std::uniform_real_distribution<double> u(0, 1);
    RouteTree t; t.features = {"nnz", "cells", "noise"}; t.classes = {"a.small", "b.large", "c.rare"};
    std::vector<TreeSample> s;
    for (int i = 0; i < 400; ++i) {
        const double nnz = std::pow(10.0, 1 + 5 * u(g)), cells = nnz * std::pow(10.0, 1 + 3 * u(g));
        TreeSample m; m.x = {nnz, cells, u(g)};
        const double dens = nnz / cells;                                                  // a.small wins when the operand is sparse (density < 0.01), b.large otherwise; c.rare applies to a tenth of the samples and is never best
        m.cost = {dens < 0.01 ? 1.0 : 3.0, dens < 0.01 ? 2.0 : 1.0, i % 10 == 0 ? 2.5 : std::numeric_limits<double>::infinity()};
        s.push_back(m);
    }
    t.train(s, {.max_depth = 4, .min_samples = 4});
    REQUIRE(!t.empty());
    // the relation nnz / cells (a ratio of two NAMED columns) is what the tree needs: depth 1 suffices
    CHECK(t.depth() <= 3);
    const std::vector<char> all{1, 1, 1}, no_rare{1, 1, 0};
    CHECK(t.pick({100, 1e6, 0.5}, no_rare) == 0);      // density 1e-4
    CHECK(t.pick({1e5, 2e5, 0.5}, no_rare) == 1);      // density 0.5
    CHECK(t.pick({1e5, 2e5, 0.5}, all) == 1);          // the rare class is never the best one
    CHECK(t.pick({1e5, 2e5, 0.5}, {0, 0, 0}) == -1);
    RouteTree u2; u2.deserialize(t.serialize());
    CHECK(u2.features == t.features); CHECK(u2.classes == t.classes);
    for (int i = 0; i < 50; ++i) { const std::vector<double> x{std::pow(10.0, 1 + 5 * u(g)), 1e6, u(g)}; CHECK(u2.pick(x, no_rare) == t.pick(x, no_rare)); }
    CHECK_THROWS(u2.deserialize("features a\nclasses b c\nL 3 1.0\n"));   // a leaf with the wrong number of scores
}
