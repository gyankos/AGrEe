// Boosted experts: the C++ evaluation of LightGBM dump_model() files reproduces the Python predictions (fixture tests/data/gbm_parity.{json,csv} written by scripts/metaexpert/make_gbm_parity.py:
// categorical route column, NaNs, a constant column, unseen / negative / NaN categories) and rejects malformed files with an enum.
#include <catch2/catch_test_macros.hpp>
#include <fstream>
#include "logds/AGREE/backends/gbm.hpp"
#ifndef LOGDS_TEST_DATA
#define LOGDS_TEST_DATA "tests/data"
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
