// test_grad_clip.cpp (Catch2) - the gradient clipping policy (grad_clip.hpp): default = Python behaviour, configurable, and
// honoured by every JIT kernel (chain / affine / pointwise run the same clipping stage by stage as the plain tape).
#include "jit_harness.hpp"

static const A x = [] {
    NumpyLegacyRandn r;
    r.seed(42);
    return b->from_vector(randn(r, 32 * 4), {32, 4});
}();

TEST_CASE("default policy is 2 / 5 and clipping can be switched off", "[clip]") {
    CHECK(GradClip{}.contribution == 2.0);
    CHECK(GradClip{}.node == 5.0);
    CHECK(GradClip{}.active());
    CHECK_FALSE(GradClip::off().active());
    CHECK(GradClip{2.0, 5.0}.nested_idempotent());
    CHECK_FALSE(GradClip{3.0, 2.0}.nested_idempotent());
}

TEST_CASE("gradients are clipped by default and are not when clipping is off", "[clip]") {
    auto grad_of_w = [&](const GradClip& clip) {
        Builder bd(b);
        bd.set_grad_clip(clip);
        bd.register_input("X", Shape{"B", 4}).register_parameter("W", vec({1, 0, 0, 1, 1, 1, 0, 0}, {4, 2}), {.requires_grad = true}).register_parameter("Bi", vec({0.f, 0.f}, {1, 2}), {.requires_grad = true});
        bd.add_operation("Linear", "out", {"X", "W", "Bi"});
        auto tape = bd.build();
        tape->set_verbose(false);
        tape->transform({{"X", x}});
        tape->backward_with_external_grad("out", vec(std::vector<float>(64, 100.f), {32, 2}));
        return std::make_pair(b->to_vector(*tape->tensor("W").grad), b->to_vector(*tape->tensor("Bi").grad));
    };
    // reference: dW = X^T * up (up = 100 everywhere), dB = column sums of up  (up itself is first clipped to 5 by the node clip)
    const auto xs = b->to_vector(x);
    const auto [w_off, b_off] = grad_of_w(GradClip::off());
    for (int k = 0; k < 4; ++k) {
        double want = 0;
        for (int i = 0; i < 32; ++i) want += xs[i * 4 + k] * 100.0;
        CHECK(std::abs(w_off[k * 2] - want) <= 1e-3 * (1.0 + std::abs(want)));
    }
    CHECK(std::abs(b_off[0] - 3200.0) < 1e-2);
    const auto [w_on, b_on] = grad_of_w(GradClip{});
    for (float g : w_on) CHECK(std::abs(g) <= 2.0f);  // a contribution never exceeds 2
    for (float g : b_on) CHECK(std::abs(g) <= 2.0f);
    const auto [w_c, b_c] = grad_of_w(GradClip{1.0, 100.0});
    for (float g : w_c) CHECK(std::abs(g) <= 1.0f);
    for (float g : b_c) CHECK(std::abs(g) <= 1.0f);
}

TEST_CASE("chain / affine / pointwise kernels reproduce any clipping policy", "[clip][jit]") {
    const std::vector<std::pair<std::string, GradClip>> policies{{"default 2/5", GradClip{}}, {"off", GradClip::off()}, {"1/3", GradClip{1.0, 3.0}},
                                                                {"0.05/0.2", GradClip{0.05, 0.2}}, {"inf/5", GradClip{std::numeric_limits<double>::infinity(), 5.0}}};
    for (auto& [pname, clip] : policies) {
        SECTION("scalar chain x40 (algebraic fold), policy " + pname) {
            auto bd = base(clip);
            bd.register_parameter("W", param(7, {4, 3}, 0.5), {.requires_grad = true}).register_parameter("Bi", vec({0.f, 0.f, 0.f}, {1, 3}), {.requires_grad = true});
            bd.add_operation("Linear", "L", {"X", "W", "Bi"})
                .add_operation("ScalarAlgebra", "m1", {"L"}, {.params = {{"mode", "MUL"}, {"scalar", 40.0}}})
                .add_operation("ScalarAlgebra", "a1", {"m1"}, {.params = {{"mode", "ADD"}, {"scalar", 0.3}}})
                .add_operation("ScalarAlgebra", "m2", {"a1"}, {.params = {{"mode", "MUL"}, {"scalar", 0.5}}});
            const auto plain = run(bd, false, x, {"W", "Bi"});
            const auto fused = run(bd, true, x, {"W", "Bi"});
            const double scale = std::max(1.0, max_abs(plain.grad));
            INFO("policy " << pname);
            CHECK(fused.log.size() > 1);
            CHECK(max_diff(plain.out, fused.out) <= 1e-4 * std::max(1.0, max_abs(plain.out)));
            CHECK(max_diff(plain.grad, fused.grad) <= 1e-4 * scale);
        }
        SECTION("Linear -> Sigmoid -> Tanh -> Square (pointwise), policy " + pname) {
            auto bd = base(clip);
            bd.register_parameter("W", param(8, {4, 3}, 0.8), {.requires_grad = true}).register_parameter("Bi", vec({0.1f, 0.2f, 0.3f}, {1, 3}), {.requires_grad = true});
            bd.add_operation("Linear", "L", {"X", "W", "Bi"}).add_operation("Sigmoid", "s", {"L"}).add_operation("Tanh", "t", {"s"}).add_operation("Square", "q", {"t"})
                .add_operation("ScalarAlgebra", "m", {"q"}, {.params = {{"mode", "MUL"}, {"scalar", 30.0}}});
            check_equal("pointwise, policy " + pname, bd, x, {"W", "Bi"}, 0.0, 0.0);
        }
        SECTION("Sigmoid -> Slice -> ProductAnd -> Logit (chain), policy " + pname) {
            auto bd = base(clip);
            bd.register_parameter("W", param(9, {4, 2}, 0.7), {.requires_grad = true}).register_parameter("Bi", vec({0.f, 0.f}, {1, 2}), {.requires_grad = true});
            bd.add_operation("Linear", "L", {"X", "W", "Bi"})
                .add_operation("Sigmoid", "p", {"L"})
                .add_operation("Slice", "a", {"p"}, {.params = {{"dim", 1}, {"start", 0}, {"end", 1}}})
                .add_operation("Slice", "c", {"p"}, {.params = {{"dim", 1}, {"start", 1}, {"end", 2}}})
                .add_operation("ProductAnd", "and", {"a", "c"})
                .add_operation("Logit", "lg", {"and"});
            check_equal("chain, policy " + pname, bd, x, {"W", "Bi"}, 0.0, 0.0);
        }
    }
}
