// The kernel index (routes.hpp eq_candidates): per declared canonical equation the routes that may apply (exact declaration or wildcard). It is a PREFILTER: a route outside the bucket must never apply.
// Checked on every declared equation x every sparse / dense layout of its operands: probe(route) == true  =>  the route is in the bucket.
#include <catch2/catch_test_macros.hpp>
#include <algorithm>
#include <string>
#include <vector>
#include "logds/AGREE/computation_graph/components/nodes/ForeSum/routes/routes.hpp"
#include "logds/AGREE/computation_graph/components/nodes/ForeSum/equation/equation_ids.hpp"
#include "logds/AGREE/computation_graph/operands/intermediate/sparse_coo.hpp"
using namespace logds::AGREE::coo;
namespace R = logds::AGREE::coo::routes;

namespace {
struct Args { std::vector<std::vector<float>> data; std::vector<Coo> sp; std::vector<Arg> a; };
// extents 2,3,4 by label id; operand k sparse when bit k of `sparse` is set (every other cell zero), else dense ones; a sparse operand also carries its dense twin
Args make(const Equation& E, unsigned sparse, int scale = 1, bool twin = true) {
    Args r; r.data.resize(E.nin); r.sp.reserve(E.nin); r.a.resize(E.nin);
    for (std::size_t k = 0; k < E.nin; ++k) {
        Dims d; std::size_t n = 1; for (int x = 0; x < E.rank[k]; ++x) { const std::int64_t e = (2 + E.lab[k][static_cast<std::size_t>(x)] % 3) * scale; d.push_back(e); n *= static_cast<std::size_t>(e); }
        r.data[k].assign(n, 1.f); if ((sparse >> k) & 1u) for (std::size_t i = 0; i < n; i += 2) r.data[k][i] = 0.f;
        r.a[k].dense_dims = d;
        if ((sparse >> k) & 1u) { r.sp.push_back(Coo::from_dense(r.data[k].data(), d)); r.a[k].sparse = &r.sp.back(); if (twin) r.a[k].twin = r.data[k].data(); } else r.a[k].dense = r.data[k].data();
    }
    return r;
}
}  // namespace

TEST_CASE("kernel index: a route outside the bucket of a declared equation never applies", "[routes][index]") {
    R::ensure_builtin_routes();
    const std::vector<R::Route*>& order = R::route_order();
    std::size_t probed = 0;
    for (std::uint32_t c = 1; c <= kEqDeclared; ++c) {
        const Equation E = eq_of(static_cast<EqId>(c)); const Equation* I = compile_equation(std::string_view(E.text.data(), E.text_len)); REQUIRE(I); REQUIRE(I->cid == c);
        const std::vector<std::uint32_t>* cand = R::eq_candidates(*I); REQUIRE(cand != nullptr);
        for (int scale : {1, 6}) for (bool twin : {true, false}) for (unsigned sp = 0; sp < (1u << I->nin); ++sp) {
            Args g = make(*I, sp, scale, twin);
            for (std::uint32_t i = 0; i < order.size(); ++i) {
                const R::Route& r = *order[i]; if (!r.probe) continue;
                R::Feat f; const bool applies = r.probe(*I, g.a, f); ++probed;
                const bool in_bucket = std::find(cand->begin(), cand->end(), i) != cand->end();
                INFO(r.name << " on " << eq_name(static_cast<EqId>(c)) << " sparse-mask " << sp);
                if (applies) CHECK(in_bucket);
            }
        }
    }
    CHECK(probed > 1000);
}

TEST_CASE("kernel index: exact declarations narrow, wildcards stay, undeclared equations are not prefiltered", "[routes][index]") {
    R::ensure_builtin_routes();
    const std::vector<R::Route*>& order = R::route_order();
    const auto bucket_has = [&](const char* eq, const char* route) {
        const Equation* E = compile_equation(eq); REQUIRE(E); const auto* cand = R::eq_candidates(*E); REQUIRE(cand);
        for (std::uint32_t i : *cand) if (order[i]->name == route) return true;
        return false;
    };
    CHECK(bucket_has("ab,bc,cd->ad", "dfused.chain3.tile"));        // declared for Chain3
    CHECK(!bucket_has("ab,bc->ac", "dfused.chain3.tile"));          // not a candidate for a matmul
    CHECK(!bucket_has("abc,abd->a", "dfused.chain3.rowblock"));
    CHECK(bucket_has("abc,abd->a", "dfused.star.presum"));
    CHECK(!bucket_has("ab,bc,cd->ad", "dfused.star.fused"));
    CHECK(bucket_has("ab,bc->ac", "ndvec.einsum"));                  // a wildcard (no declaration) is in every bucket
    CHECK(R::eq_candidates(*compile_equation("ab,bc,cd,de,ef->af")) == nullptr);   // an undeclared structure: every route is a candidate
}

// The complete path behind the index: with the index off every route is probed; the ranking of `choose` must be the same list (same routes, same order) as with the index on.
TEST_CASE("kernel index: choose gives the same candidates with the index on and off", "[routes][index]") {
    R::ensure_builtin_routes();
    std::size_t compared = 0;
    for (std::uint32_t c = 1; c <= kEqDeclared; ++c) {
        const Equation E = eq_of(static_cast<EqId>(c)); const Equation* I = compile_equation(std::string_view(E.text.data(), E.text_len)); REQUIRE(I);
        for (int scale : {1, 6}) for (unsigned sp = 0; sp < (1u << I->nin); ++sp) {
            Args g = make(*I, sp, scale, true);
            R::Request rq; rq.want = R::Format::Dense;
            R::set_equation_index(true);  const auto on = R::choose(*I, g.a, rq);
            R::set_equation_index(false); const auto off = R::choose(*I, g.a, rq);
            R::set_equation_index(true);
            INFO(eq_name(static_cast<EqId>(c)) << " sparse-mask " << sp << " scale " << scale);
            REQUIRE(on.size() == off.size());
            for (std::size_t i = 0; i < on.size(); ++i) CHECK(on[i].route == off[i].route);
            ++compared;
        }
    }
    CHECK(compared > 50);
}
