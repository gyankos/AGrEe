// Boosted experts: the C++ evaluation of LightGBM dump_model() files reproduces the Python predictions (fixture tests/data/gbm_parity.{json,csv} written by python/logds/AGREE/data_gen/make_gbm_parity.py:
// categorical route column, NaNs, a constant column, unseen / negative / NaN categories) and rejects malformed files with an enum.
#include <catch2/catch_test_macros.hpp>
#include <fstream>
#include "logds/AGREE/computation_graph/components/nodes/ForeSum/ai/experts/gbm.hpp"
#ifndef LOGDS_TEST_DATA
#define LOGDS_TEST_DATA "python/logds/AGREE/parities"
#endif
using namespace logds::AGREE::coo::routes::experts;
TEST_CASE("gbm: C++ predictions equal LightGBM's (quantiles sorted, P(ok))", "[gbm]") {
    GbmModel m; REQUIRE(m.load(LOGDS_TEST_DATA "/gbm_parity.json") == LoadError::Ok);
    REQUIRE(m.taus.size() == 4); REQUIRE(!m.empty()); REQUIRE(m.has_ok);
    GbmParity p; REQUIRE(gbm_parity(m, LOGDS_TEST_DATA "/gbm_parity.csv", p));
    REQUIRE(p.rows > 100);
    CHECK(p.max_q < 1e-9); CHECK(p.max_ok < 1e-9);
    CHECK(m.code(id52("route3")) == 3); CHECK(m.code(id52("nope")) == -1);
}
TEST_CASE("gbm: malformed or foreign files are refused", "[gbm]") {
    GbmModel m; CHECK(m.load("/nonexistent/x.json") == LoadError::CannotOpen);
    { std::ofstream("gbm_bad.json") << "{not json"; } CHECK(m.load("gbm_bad.json") == LoadError::ReadError);
    { std::ofstream("gbm_bad.json") << "{\"format\":\"other\"}"; } CHECK(m.load("gbm_bad.json") == LoadError::NotExperts);
    CHECK(m.empty()); std::remove("gbm_bad.json");
}

#include <cmath>
#include <sstream>
TEST_CASE("student 2: trunk + utility + validity + surrogate heads and router constants match the Python student", "[gbm][student]") {
    Student s; REQUIRE(s.load(LOGDS_TEST_DATA "/student_parity.txt") == LoadError::Ok);
    REQUIRE(s.has_heads); CHECK(s.delta == 0.25); CHECK(s.p_min == 0.5); CHECK(s.ood_tau == 4.0);
    std::ifstream f(LOGDS_TEST_DATA "/student_parity.csv"); std::size_t n, d, R; REQUIRE(f >> n >> d >> R); REQUIRE(d == s.features.size());
    std::string tok; double worst_u = 0, worst_v = 0, worst_s = 0, worst_o = 0; std::vector<double> x(d); std::vector<float> u, v, r, u1;
    for (std::size_t i = 0; i < n; ++i) {
        for (auto& c : x) { f >> tok; c = std::stod(tok); } f >> tok; REQUIRE(tok == "|");
        auto rd = [&](std::vector<double>& o) { o.resize(R); for (auto& c : o) { f >> tok; c = std::stod(tok); } f >> tok; };
        std::vector<double> pu, pv, ps; rd(pu); rd(pv); rd(ps); f >> tok; const double po = std::stod(tok);
        s.forward(x.data(), u, &v, &r); s.scores(x.data(), u1);
        for (std::size_t k = 0; k < R; ++k) { worst_u = std::max(worst_u, std::fabs(u[k] - pu[k])); worst_v = std::max(worst_v, std::fabs(v[k] - pv[k])); worst_s = std::max(worst_s, std::fabs(r[k] - ps[k])); CHECK(u1[k] == u[k]); }
        worst_o = std::max(worst_o, std::fabs(s.ood(x.data()) - po));
    }
    CHECK(worst_u < 2e-4); CHECK(worst_v < 2e-4); CHECK(worst_s < 2e-4); CHECK(worst_o < 1e-5);   // float32 weights and activations
    CHECK(s.find("route3@2") >= 0); CHECK(s.find("route3@1") < 0);
}
TEST_CASE("student 1 files (no heads) still load", "[gbm][student]") {
    Student s; REQUIRE(s.load(LOGDS_TEST_DATA "/student_parity.txt") == LoadError::Ok);
    std::ifstream in(LOGDS_TEST_DATA "/student_parity.txt"); std::ostringstream o; std::string line; bool skip = false;
    while (std::getline(in, line)) { if (line.rfind("head ", 0) == 0) skip = true; else if (line.rfind("router", 0) == 0) skip = false, line.clear(); else if (line.rfind("layer", 0) == 0) skip = false; if (!skip && !line.empty()) o << (line == "student 2" ? "student 1" : line) << "\n"; }
    { std::ofstream("student_v1.txt") << o.str(); } Student v1; REQUIRE(v1.load("student_v1.txt") == LoadError::Ok); CHECK(!v1.has_heads); std::remove("student_v1.txt");
}
TEST_CASE("gbm_veto: keeps the student's top-1 unless an alternative is clearly faster (hi < lo_top1 - m)", "[gbm]") {
    const double lo[3] = {1.0, 0.0, 0.2}, mid[3] = {1.2, 0.3, 0.1}, hi[3] = {1.4, 0.5, 0.4}, pk[3] = {0.9, 0.9, 0.9};
    CHECK(gbm_veto(3, lo, mid, hi, pk, 0.5, 0.0) == 2);                    // both alternatives qualify (hi < 1.0): the lower mid wins
    CHECK(gbm_veto(3, lo, mid, hi, pk, 0.5, 0.7) == 0);                    // margin too strict (threshold 0.3 < every hi): nobody overrides
    const double pk2[3] = {0.9, 0.2, 0.9}; CHECK(gbm_veto(3, lo, mid, hi, pk2, 0.5, 0.0) == 2);   // an alternative failing its ok check cannot override
    const double pk3[3] = {0.3, 0.9, 0.9}; CHECK(gbm_veto(3, lo, mid, hi, pk3, 0.5, 0.0) == -1);  // the top-1 fails its ok check: the complete search decides
    CHECK(gbm_veto(1, lo, mid, hi, pk, 0.5, 0.0) == 0); CHECK(gbm_veto(0, lo, mid, hi, pk, 0.5, 0.0) == -1);
}
