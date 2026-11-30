// test_model_config.cpp (Catch2) - the optional `grad_clip` block of the model YAML: parsing, defaults, validation, and the loader hands it to the builder.
#include "jit_harness.hpp"

#include <fstream>

namespace {
std::shared_ptr<ModelConfig> load_text(const std::string& body, const char* name) {
    const std::string path = std::string("out_") + name + ".yaml";
    { std::ofstream f(path); f << "backend: std\ninputs: []\nparameters: []\noperations: []\nlosses: []\n" << body; }
    return ModelConfig::from_file(path);
}
}  // namespace

TEST_CASE("model YAML: grad_clip block", "[config][clip]") {
    SECTION("absent: nothing set (the tape keeps its default)") { CHECK_FALSE(load_text("", "gc0")->grad_clip.has_value()); }
    SECTION("off") {
        const auto c = load_text("grad_clip: off\n", "gc1");
        REQUIRE(c->grad_clip);
        CHECK(*c->grad_clip == GradClip::off());
    }
    SECTION("both fields") {
        const auto c = load_text("grad_clip: {contribution: 3.5, node: 7}\n", "gc2");
        REQUIRE(c->grad_clip);
        CHECK(c->grad_clip->contribution == 3.5);
        CHECK(c->grad_clip->node == 7.0);
    }
    SECTION("an omitted field keeps its default; off / .inf disables one side") {
        const auto a = load_text("grad_clip: {node: 9}\n", "gc3");
        CHECK(a.get()->grad_clip->contribution == GradClip{}.contribution);
        CHECK(a.get()->grad_clip->node == 9.0);
        const auto b2 = load_text("grad_clip: {contribution: off, node: .inf}\n", "gc4");
        CHECK(std::isinf(b2->grad_clip->contribution));
        CHECK(std::isinf(b2->grad_clip->node));
        CHECK_FALSE(b2->grad_clip->active());
    }
    SECTION("invalid values are rejected at load time") {
        CHECK_THROWS(load_text("grad_clip: {contribution: -1}\n", "gc5"));
        CHECK_THROWS(load_text("grad_clip: {node: 0}\n", "gc6"));
        CHECK_THROWS(load_text("grad_clip: {contribution: abc}\n", "gc7"));
        CHECK_THROWS(load_text("grad_clip: {contrib: 2}\n", "gc8"));
        CHECK_THROWS(load_text("grad_clip: on\n", "gc9"));
    }
    SECTION("the loader sets it on the builder; absent leaves the default") {
        auto be = std::make_shared<StdBackend>();
        {
            auto bld = std::make_shared<Builder>(be);
            GraphLoader<A> gl(load_text("grad_clip: off\n", "gc10"), be, bld);
            gl.load();
            CHECK(bld->grad_clip() == GradClip::off());
        }
        {
            auto bld = std::make_shared<Builder>(be);
            GraphLoader<A> gl(load_text("", "gc11"), be, bld);
            gl.load();
            CHECK(bld->grad_clip() == GradClip{});
        }
    }
}
