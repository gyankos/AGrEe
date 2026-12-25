// pipeline/model.hpp: load, hyperparameters, fit, weights, call - over dense and sparse std tensors, with named sizes taken from the tensors.
#include <catch2/catch_test_macros.hpp>
#include <cmath>
#include <filesystem>
#include <fstream>
#include "logds/AGREE/pipeline/model.hpp"

using namespace logds::AGREE;
namespace fs = std::filesystem;

namespace {
const char* kLinear = "program linear:\nin: static X [N,h] static target [N,1];\npar: rand with seed 1 W [h,1]\n     zero B [1,1];\ny := X W + B\nloss := Σ (y - target)²\nout: AdamW(loss){lr=0.05}\n     y\ntraining with 200 steps\n";
struct Data { std::vector<float> x, t; std::vector<std::int64_t> coords; std::vector<float> values; };
Data data() {
    Data d;
    for (int i = 0; i < 32; ++i) {
        const float a = std::sin(static_cast<float>(i)), b = std::cos(static_cast<float>(2 * i)), c = static_cast<float>(i % 5) / 5.f, e = i % 3 == 0 ? 1.f : 0.f;
        d.x.insert(d.x.end(), {a, b, c, e}); d.t.push_back(2 * a - b + .5f * c + 1);
    }
    for (std::size_t k = 0; k < d.x.size(); ++k) if (d.x[k] != 0) { d.coords.insert(d.coords.end(), {static_cast<std::int64_t>(k / 4), static_cast<std::int64_t>(k % 4)}); d.values.push_back(d.x[k]); }
    return d;
}
std::string program_in(const fs::path& dir) { fs::remove_all(dir); fs::create_directories(dir); std::ofstream(dir / "linear.agree") << kLinear; return (dir / "linear.agree").string(); }
}  // namespace

TEST_CASE("pipeline: fit, weights, call, save, load, resume", "[pipeline]") {
    const auto dir = fs::temp_directory_path() / "logds_pipeline_api"; const auto path = program_in(dir); const auto d = data();
    const auto X = pipeline::dense({32, 4}, d.x), target = pipeline::dense({32, 1}, d.t);
    auto m = pipeline::load(path, {.checkpoint_folder = (dir / "run").string()});
    REQUIRE(m.hyperparameters["training"]["steps"].as_int() == 200);
    m.hyperparameters["AdamW"]["lr"] = 0.1;
    const auto trained = m.fit({{"X", X}, {"target", target}});
    REQUIRE(trained.summary.step == 200);
    const auto& W = trained.weights["W"];
    REQUIRE(pipeline::shape_of(W) == IntShape{4, 1});                    // h from X
    const auto y = trained({{"X", X}})["y"];
    for (std::size_t i = 0; i < 32; ++i) REQUIRE(std::abs(pipeline::cells_of(*y)[i] - d.t[i]) < .2f);
    trained.save_weights((dir / "w.yaml").string());
    const auto again = m.load_weights((dir / "w.yaml").string());
    REQUIRE(pipeline::cells_of(*again({{"X", X}})["y"]) == pipeline::cells_of(*y));
    REQUIRE(m.fit({{"X", X}, {"target", target}}).summary.step == 200);  // the folder holds a finished training
    REQUIRE_THROWS(trained.weights["nope"]);
}

TEST_CASE("pipeline: a sparse tensor stays sparse and gives what the dense one gives", "[pipeline]") {
    const auto dir = fs::temp_directory_path() / "logds_pipeline_sparse"; const auto path = program_in(dir); const auto d = data();
    const auto X = pipeline::dense({32, 4}, d.x), target = pipeline::dense({32, 1}, d.t);
    const auto S = pipeline::sparse({32, 4}, d.coords, d.values);
    REQUIRE(pipeline::is_sparse(*S));
    REQUIRE(pipeline::cells_of(*S) == d.x);
    auto m = pipeline::load(path); m.set("steps", 100);
    const auto a = m.fit({{"X", S}, {"target", target}}), b = m.fit({{"X", X}, {"target", target}});
    for (std::size_t i = 0; i < 4; ++i) REQUIRE(std::abs(pipeline::cells_of(a.weights["W"])[i] - pipeline::cells_of(b.weights["W"])[i]) < 1e-3f);
}

TEST_CASE("pipeline: what does not fit is refused", "[pipeline]") {
    const auto dir = fs::temp_directory_path() / "logds_pipeline_bad"; const auto path = program_in(dir); const auto d = data();
    const auto X = pipeline::dense({32, 4}, d.x);
    auto m = pipeline::load(path); m.set("steps", 3);
    REQUIRE_THROWS_AS(m.set("momentun", 1.0), std::invalid_argument);
    REQUIRE_THROWS_AS(m.fit({{"X", X}, {"target", pipeline::dense({31, 1}, std::vector<float>(31, 0))}}), ShapeValidationError);
    const auto trained = m.fit({{"X", X}, {"target", pipeline::dense({32, 1}, d.t)}});
    REQUIRE_THROWS(trained({{"X", pipeline::dense({2, 3}, std::vector<float>(6, 1))}}));
    REQUIRE_THROWS_AS(pipeline::ide_on_browser(m, "127.0.0.1", 6666), std::invalid_argument);
}

TEST_CASE("sizes: a parameter's name is bound from the tensors, and only on request", "[pipeline][model_config]") {
    const std::string yaml = "inputs:\n  - {name: X, shape: [N, h]}\nparameters:\n  - {name: W, shape: [h, 1]}\noperations:\n  - {type: EinsteinSum, name: y, inputs: [X, W], params: {equation: \"ij,jk->ik\"}}\n";
    REQUIRE_THROWS_AS(ModelConfig::from_yaml(yaml), std::invalid_argument);
    REQUIRE(ModelConfig::from_yaml(yaml, Sizes::WithTheData)->parameters[0].shape == IntShape{0, 1});
}
