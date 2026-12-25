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

namespace {
pipeline::TensorPtr sparse_of(const IntShape& shape, const std::vector<float>& cells) {
    std::vector<std::int64_t> coords; std::vector<float> values; const auto cols = static_cast<std::size_t>(shape.back());
    for (std::size_t k = 0; k < cells.size(); ++k) if (cells[k] != 0.f) { coords.insert(coords.end(), {static_cast<std::int64_t>(k / cols), static_cast<std::int64_t>(k % cols)}); values.push_back(cells[k]); }
    return pipeline::sparse(shape, coords, values);
}
bool near(const std::vector<float>& a, const std::vector<float>& b, float tol = 1e-3f) {
    if (a.size() != b.size()) return false;
    for (std::size_t i = 0; i < a.size(); ++i) if (std::abs(a[i] - b[i]) > tol) return false;
    return true;
}
}  // namespace

TEST_CASE("pipeline: a sparse target gives what the dense one gives, with and without the JIT", "[pipeline][sparse]") {
    const auto dir = fs::temp_directory_path() / "logds_pipeline_target"; const auto path = program_in(dir); auto d = data();
    for (std::size_t i = 0; i < d.t.size(); ++i) if (i % 2) d.t[i] = 0.f;
    const auto X = pipeline::dense({32, 4}, d.x), dense = pipeline::dense({32, 1}, d.t), sparse = sparse_of({32, 1}, d.t);
    for (const bool jit : {true, false}) {
        auto m = pipeline::load(path, {.jit = jit}); m.set("steps", 40);
        const auto a = m.fit({{"X", X}, {"target", sparse}}), b = m.fit({{"X", X}, {"target", dense}});
        REQUIRE(near(pipeline::cells_of(a.weights["W"]), pipeline::cells_of(b.weights["W"])));
    }
}

TEST_CASE("pipeline: a sparse parameter stays sparse through fit, checkpoints, save and load", "[pipeline][sparse]") {
    const auto dir = fs::temp_directory_path() / "logds_pipeline_weight"; const auto path = program_in(dir); const auto d = data();
    const auto X = pipeline::dense({32, 4}, d.x), target = pipeline::dense({32, 1}, d.t);
    for (const char* optimizer : {"AdamW", "SGDMomentum", "AdaGrad", "RMSprop", "Lion"}) {
        const auto text = std::string(kLinear); std::string other = text; other.replace(other.find("AdamW"), 5, optimizer);
        std::ofstream(path) << other; INFO(optimizer);
        for (const bool jit : {true, false}) {
            INFO("jit " << jit);
            auto m = pipeline::load(path, {.jit = jit}); m.set("steps", 25);
            // every cell stored: the same numbers as a dense parameter (W needs a non-zero start to be stored)
            const std::vector<float> w0{.1f, .2f, -.1f, .3f};
            const auto a = m.fit({{"X", X}, {"target", target}, {"W", sparse_of({4, 1}, w0)}}), b = m.fit({{"X", X}, {"target", target}, {"W", pipeline::dense({4, 1}, w0)}});
            REQUIRE(pipeline::is_sparse(a.weights["W"]));
            REQUIRE(near(pipeline::cells_of(a.weights["W"]), pipeline::cells_of(b.weights["W"])));
            // three cells stored: the fourth is not part of the parameter and stays zero
            const auto c = m.fit({{"X", X}, {"target", target}, {"W", sparse_of({4, 1}, {.1f, .2f, -.1f, 0.f})}});
            REQUIRE(pipeline::is_sparse(c.weights["W"]));
            REQUIRE(c.weights["W"].cache->pinned->nnz() == 3);
            REQUIRE(pipeline::cells_of(c.weights["W"])[3] == 0.f);
        }
    }
    std::ofstream(path) << kLinear;
    const auto W0 = sparse_of({4, 1}, {.1f, .2f, -.1f, 0.f});
    auto half = pipeline::load(path, {.checkpoint_folder = (dir / "run").string()}); half.set("steps", 20);
    half.fit({{"X", X}, {"target", target}, {"W", W0}});
    half.set("steps", 40);
    const auto resumed = half.fit({{"X", X}, {"target", target}, {"W", W0}});
    auto m = pipeline::load(path); m.set("steps", 40);
    const auto straight = m.fit({{"X", X}, {"target", target}, {"W", W0}});
    REQUIRE(pipeline::cells_of(resumed.weights["W"]) == pipeline::cells_of(straight.weights["W"]));
    REQUIRE(pipeline::cells_of(*W0) == std::vector<float>{.1f, .2f, -.1f, 0.f});      // the caller's tensor is not written into
    straight.save_weights((dir / "w.yaml").string());
    const auto again = m.load_weights((dir / "w.yaml").string());
    REQUIRE(pipeline::is_sparse(again.weights["W"]));
    REQUIRE(again.weights["W"].cache->pinned->nnz() == 3);
    REQUIRE(pipeline::cells_of(*again({{"X", X}})["y"]) == pipeline::cells_of(*straight({{"X", X}})["y"]));
}

TEST_CASE("pipeline: the EinsteinSum algorithm and the JIT are chosen at load", "[pipeline]") {
    const auto dir = fs::temp_directory_path() / "logds_pipeline_engine"; const auto path = program_in(dir); const auto d = data();
    const auto X = pipeline::dense({32, 4}, d.x), target = pipeline::dense({32, 1}, d.t);
    std::vector<std::vector<float>> got;
    for (const char* engine : {"auto", "legacy"}) for (const bool jit : {true, false}) {
        auto m = pipeline::load(path, {.engine = engine, .jit = jit});
        REQUIRE(m.hyperparameters["training"]["engine"].as_string() == engine);
        REQUIRE(m.hyperparameters["training"]["jit"].as_bool() == jit);
        m.set("steps", 20);
        got.push_back(pipeline::cells_of(m.fit({{"X", X}, {"target", target}}).weights["W"]));
        REQUIRE(near(got.back(), got.front()));
    }
    REQUIRE_THROWS_AS(pipeline::load(path, {.engine = "fastest"}), std::invalid_argument);
}

TEST_CASE("pipeline: a sparse sequence and a sparse initial state give what the dense ones give", "[pipeline][sparse]") {
    const auto dir = fs::temp_directory_path() / "logds_pipeline_rnn"; fs::remove_all(dir); fs::create_directories(dir);
    std::ofstream(dir / "rnn.agree") << "program rnn:\nin: sequence x [T,m] static target [h];\npar: rand with seed 3 scale 0.1 W [h,h]\n     rand with seed 4 scale 0.3 U [h,m]\n     zero b [h];\n"
        "states: zero h [h];\nrecurrent loop for steps 5\n  h[t] := tanh(W h[t-1] + U x[t] + b)\nend loop\ny := Σ_j W[i,j] h[j]\nloss := Σ (y - target)²\nout: AdamW(loss){lr=0.01}\n     y\ntraining with 15 steps\n";
    std::vector<float> x(5 * 3, 0.f); for (std::size_t i = 0; i < x.size(); i += 2) x[i] = std::sin(static_cast<float>(i + 1));
    const std::vector<float> h0{0.f, .5f, 0.f, -.5f};
    const auto target = pipeline::dense({4}, {.1f, -.2f, .3f, 0.f});
    std::vector<std::int64_t> hc{1, 3}; const auto sparse_h = pipeline::sparse({4}, hc, {.5f, -.5f});
    for (const bool jit : {true, false}) {
        INFO("jit " << jit);
        auto m = pipeline::load((dir / "rnn.agree").string(), {.jit = jit});
        const auto a = m.fit({{"x", sparse_of({5, 3}, x)}, {"h", sparse_h}, {"target", target}}), b = m.fit({{"x", pipeline::dense({5, 3}, x)}, {"h", pipeline::dense({4}, h0)}, {"target", target}});
        for (const char* w : {"W", "U", "b"}) { INFO(w); REQUIRE(near(pipeline::cells_of(a.weights[w]), pipeline::cells_of(b.weights[w]), 1e-4f)); }
    }
}

TEST_CASE("pipeline: sparse parameters under two optimizers", "[pipeline][sparse]") {
    const auto dir = fs::temp_directory_path() / "logds_pipeline_two"; fs::remove_all(dir); fs::create_directories(dir);
    std::ofstream(dir / "two.agree") << "program two:\nin: static X [b,2];\npar: rand with seed 1 W [2,3]\n     rand with seed 2 V [2,3];\nlossA := Σ (X W - 1)²\nlossB := Σ (X V + 1)²\nout: AdamW(lossA){lr=0.05}\n     Lion(lossB){lr=0.01}\ntraining with 30 steps\n";
    const auto X = pipeline::dense({3, 2}, {1, 2, .5f, -1, -.3f, .7f});
    const std::vector<float> w{.1f, .2f, .3f, -.1f, -.2f, -.3f}, v{.3f, .1f, -.2f, .2f, -.1f, .4f};
    for (const bool jit : {true, false}) {
        INFO("jit " << jit);
        auto m = pipeline::load((dir / "two.agree").string(), {.jit = jit});
        const auto a = m.fit({{"X", X}, {"W", sparse_of({2, 3}, w)}, {"V", sparse_of({2, 3}, v)}}), b = m.fit({{"X", X}, {"W", pipeline::dense({2, 3}, w)}, {"V", pipeline::dense({2, 3}, v)}});
        for (const char* p : {"W", "V"}) { INFO(p); REQUIRE(pipeline::is_sparse(a.weights[p])); REQUIRE(near(pipeline::cells_of(a.weights[p]), pipeline::cells_of(b.weights[p]), 1e-4f)); }
    }
}

TEST_CASE("pipeline: cells selected by values, tensors written out and sums written as mathematics", "[pipeline]") {
    const auto dir = fs::temp_directory_path() / "logds_pipeline_select"; fs::remove_all(dir); fs::create_directories(dir);
    std::ofstream(dir / "s.agree") << "program s:\nin: static h int;\npar: rand with seed 3 W [2,3];\nM := [1,2,3; 4,5,6]\nv := [h,0]\nw := [M[v], M[v+1]]\nu := [W[v], W[v+1], W[1,2]]\nloss := Σ (u - [1,5,2])²\nq := Σ_{i,j} M[i,j] W[i,j]\nout: AdamW(loss){lr=0.2, weight_decay=0}\n     w\n     u\n     q\n     M\ntraining with 200 steps\n";
    const auto H = pipeline::dense({}, {0.f});
    for (const bool jit : {true, false})
        for (const char* engine : {"auto", "legacy"}) {
            INFO(jit << " " << engine);
            const auto trained = pipeline::load((dir / "s.agree").string(), {.engine = engine, .jit = jit}).fit({{"h", H}});
            const auto r = trained({{"h", H}});
            REQUIRE(pipeline::cells_of(*r["w"]) == std::vector<float>{1, 5});
            REQUIRE(pipeline::cells_of(*r["M"]) == std::vector<float>{1, 2, 3, 4, 5, 6});
            const auto u = pipeline::cells_of(*r["u"]);
            for (std::size_t i = 0; i < 3; ++i) REQUIRE(std::abs(u[i] - std::vector<float>{1, 5, 2}[i]) < 1e-2f);
            float q = 0; const auto W = pipeline::cells_of(trained.weights["W"]); for (std::size_t i = 0; i < 6; ++i) q += W[i] * static_cast<float>(i + 1);
            REQUIRE(std::abs(pipeline::cells_of(*r["q"])[0] - q) < 1e-3f);
        }
    // a sparse source is gathered without being expanded
    std::ofstream(dir / "g.agree") << "program g:\nin: static X [r,c];\ny := [X[1,0], X[0,1]]\nrow := X[1]\nout: y\n     row\n";
    const auto X = pipeline::sparse({2, 3}, {1, 0, 0, 2}, {7, 9});
    const auto m = pipeline::load((dir / "g.agree").string()).fit({{"X", X}});
    const auto r = m({{"X", X}});
    REQUIRE(pipeline::cells_of(*r["y"]) == std::vector<float>{7, 0});
    REQUIRE(pipeline::cells_of(*r["row"]) == std::vector<float>{7, 0, 0});
}

TEST_CASE("pipeline: axis names and values mixed in one index, on tensors of rank 3 and 4", "[pipeline]") {
    const auto dir = fs::temp_directory_path() / "logds_pipeline_mixed"; fs::remove_all(dir); fs::create_directories(dir);
    std::ofstream(dir / "m.agree") << "program m:\nin: static A [i,j,k] static B [j,k,t,q] static C [q,n] static h int static v [2];\n"
                                      "Z := Σ_j A[i,j,k] B[j,k,t,q] C[q,1]\nmid := A[i,h,k]\nlast := A[i,j,h+1]\ntwo := A[i,v]\nfront := A[h,j,k]\nfixed := A[i,2,k]\nout: Z\n     mid\n     last\n     two\n     front\n     fixed\n";
    const IntShape sa{2, 3, 4}, sb{3, 4, 2, 3}, sc{3, 2};
    auto ramp = [](std::size_t n, int m) { std::vector<float> c(n); for (std::size_t x = 0; x < n; ++x) c[x] = static_cast<float>(static_cast<int>((x * 7) % static_cast<std::size_t>(m)) - m / 2); return c; };
    const auto a = ramp(24, 11), b = ramp(72, 5), c = ramp(6, 7);
    const pipeline::Tensors in{{"A", pipeline::dense(sa, a)}, {"B", pipeline::dense(sb, b)}, {"C", pipeline::dense(sc, c)}, {"h", pipeline::dense({}, {1.f})}, {"v", pipeline::dense({2}, {2.f, 3.f})}};
    for (const bool jit : {true, false}) {
        const auto r = pipeline::load((dir / "m.agree").string(), {.jit = jit}).fit(in)(in);
        std::vector<float> z, mid, last, two, front, fixed;
        for (int i = 0; i < 2; ++i) for (int k = 0; k < 4; ++k) for (int t = 0; t < 2; ++t) for (int q = 0; q < 3; ++q) {
            float s = 0; for (int j = 0; j < 3; ++j) s += a[(i * 3 + j) * 4 + k] * b[((j * 4 + k) * 2 + t) * 3 + q] * c[q * 2 + 1];
            z.push_back(s);
        }
        for (int i = 0; i < 2; ++i) { for (int k = 0; k < 4; ++k) { mid.push_back(a[(i * 3 + 1) * 4 + k]); fixed.push_back(a[(i * 3 + 2) * 4 + k]); } for (int j = 0; j < 3; ++j) last.push_back(a[(i * 3 + j) * 4 + 2]); two.push_back(a[(i * 3 + 2) * 4 + 3]); }
        for (int j = 0; j < 3; ++j) for (int k = 0; k < 4; ++k) front.push_back(a[(3 + j) * 4 + k]);
        INFO(jit);
        CHECK(pipeline::cells_of(*r["Z"]) == z); CHECK(pipeline::cells_of(*r["mid"]) == mid); CHECK(pipeline::cells_of(*r["last"]) == last);
        CHECK(pipeline::cells_of(*r["two"]) == two); CHECK(pipeline::cells_of(*r["front"]) == front); CHECK(pipeline::cells_of(*r["fixed"]) == fixed);
    }
    // a sparse tensor at a fixed position stays sparse
    std::ofstream(dir / "s.agree") << "program s:\nin: static X [r,c,d];\ny := X[r,1,d]\nout: y\n";
    const auto X = pipeline::sparse({2, 3, 4}, {0, 1, 2, 1, 0, 0, 1, 1, 3}, {5, 6, 7});
    const auto y = pipeline::load((dir / "s.agree").string(), {.jit = false}).fit({{"X", X}})({{"X", X}})["y"];   // the JIT runs index maps in place, on dense buffers
    CHECK(pipeline::is_sparse(*y)); CHECK(pipeline::cells_of(*y) == std::vector<float>{0, 0, 5, 0, 0, 0, 0, 7});
}
