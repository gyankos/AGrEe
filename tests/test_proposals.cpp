// test_proposals.cpp - unit tests of the proposals P1-P9 (DISCREPANCIES.md), independent of the drivers.
//
// Every check compares the C++ result with an INDEPENDENT reference computed here in double precision (hand formula or
// central finite differences of the mathematical loss), and where a proposal changes behaviour the test also pins the
// old (Python) behaviour that the switch / the previous formula would give, so a regression in either direction fails.
#include <cmath>
#include <iostream>

#include "logds/AGREE/grad_engine/config.hpp"

// libTorch defines its own glog-style CHECK macro: include the library first, drop it, then let Catch2 define CHECK
#ifdef CHECK
#undef CHECK
#endif
#ifdef CHECK_FALSE
#undef CHECK_FALSE
#endif
#include <catch2/catch_test_macros.hpp>

using namespace logds::AGREE;
using A = StdBackend::tensor_type;

static std::shared_ptr<StdBackend> b = std::make_shared<StdBackend>();
// one Catch2 CHECK per comparison; the label (and the measured error) is reported when it fails
static void report(const std::string& label, bool ok, const std::string& detail = "") {
    INFO(label << (detail.empty() ? "" : "  [" + detail + "]"));
    CHECK(ok);
}
static A vec(std::vector<float> v, IntShape s) { return b->from_vector(v, s); }
static std::vector<float> flat(const A& x) { return b->to_vector(x); }
static double max_err(const std::vector<float>& got, const std::vector<double>& want) {
    double m = 0;
    for (std::size_t i = 0; i < want.size(); ++i) m = std::max(m, std::abs(got[i] - want[i]) / (1.0 + std::abs(want[i])));
    return m;
}
static double clip2(double v) { return std::min(std::max(v, -2.0), 2.0); }  // accumulate_grad clips each contribution to +-2

// One operator over parameters P0..Pn; returns the gradients of every parameter for an upstream gradient `up` on all outputs.
struct Run {
    std::vector<float> out;
    std::vector<std::vector<float>> grads;
};
static Run run_op(const std::string& op, const std::vector<IntShape>& shapes, const std::vector<std::vector<float>>& data, const OpParams& params, float up) {
    TapeBuilder<A> builder(b);
    std::vector<std::string> names;
    for (std::size_t i = 0; i < shapes.size(); ++i) {
        names.push_back("P" + std::to_string(i));
        builder.register_parameter(names.back(), vec(data[i], shapes[i]));
    }
    auto tape = builder.add_operation(op, "out", names, {.params = params}).build();
    tape->set_verbose(false);
    tape->forward({});
    Run r;
    const A& o = tape->tensor("out").data;
    r.out = flat(o);
    tape->backward_with_external_grad("out", vec(std::vector<float>(r.out.size(), up), b->shape(o)));
    for (auto& n : names) r.grads.push_back(tape->tensor(n).has_grad() ? flat(tape->tensor(n).grad) : std::vector<float>{});
    return r;
}
static std::unique_ptr<LossFunction<A>> loss(const std::string& name) { return LossRegistry<A>::instance().create(name, LossParams{}); }

// central finite differences of a scalar function of a flat vector
template <class F>
static std::vector<double> numeric_grad(std::vector<double> x, F&& f) {
    std::vector<double> g(x.size());
    for (std::size_t i = 0; i < x.size(); ++i) {
        const double h = 1e-6, keep = x[i];
        x[i] = keep + h;
        const double fp = f(x);
        x[i] = keep - h;
        const double fm = f(x);
        x[i] = keep;
        g[i] = (fp - fm) / (2 * h);
    }
    return g;
}
static std::vector<double> softmax_rows(const std::vector<double>& x, int rows, int cols) {
    std::vector<double> p(x.size());
    for (int r = 0; r < rows; ++r) {
        double mx = x[r * cols], s = 0;
        for (int c = 0; c < cols; ++c) mx = std::max(mx, x[r * cols + c]);
        for (int c = 0; c < cols; ++c) s += std::exp(x[r * cols + c] - mx);
        for (int c = 0; c < cols; ++c) p[r * cols + c] = std::exp(x[r * cols + c] - mx) / s;
    }
    return p;
}

// address of a temporary target tensor, valid until the end of the full expression
static const NdVec* tgt(const NdVec& a) { return &a; }

TEST_CASE("P1: Log / Log2 / Log10 backward clips the argument to [1e-6, 1e12] before dividing", "[proposals][P1]") {
    const std::vector<float> x = {1e-9f, 0.f, -3.f, 1e-6f, 0.5f, 3.f};
    const float up = 1e-7f;
    for (auto [op, k] : {std::pair<const char*, double>{"Log", 1.0}, {"Log2", std::log(2.0)}, {"Log10", std::log(10.0)}}) {
        auto r = run_op(op, {{2, 3}}, {x}, {}, up);
        std::vector<double> want;
        for (float v : x) want.push_back(clip2(up / (std::min(std::max<double>(v, 1e-6), 1e12) * k)));
        report(std::string("P1 ") + op + " backward = up / (clip(x) * k)", max_err(r.grads[0], want) < 1e-4, std::format("err {:.1e}", max_err(r.grads[0], want)));
    }
    // the old behaviour (divide by the raw x, then clip) would give 2 at x = 1e-9 (up/x = 100): the test above would fail
    auto r = run_op("Log", {{1, 1}}, {{1e-9f}}, {}, up);
    report("P1 Log at x=1e-9 is 0.1, not the saturated 2", std::abs(r.grads[0][0] - 0.1f) < 1e-4);
}

TEST_CASE("P2: FuzzyImplication (Lukasiewicz) gradient mask: zero where 1-A+B is clipped at 0, switchable back to Python's", "[proposals][P2]") {
    // gap = 1 - A + B :   0.7 (linear region)   -0.5 (clipped at 0)   1.3 (clipped at 1)
    const std::vector<float> a = {0.8f, 1.0f, 0.2f}, c = {0.5f, -0.5f, 0.5f};
    auto exact = run_op("FuzzyImplication", {{1, 3}, {1, 3}}, {a, c}, {{"mode", "Lukasiewicz"}}, 1.f);
    auto python = run_op("FuzzyImplication", {{1, 3}, {1, 3}}, {a, c}, {{"mode", "Lukasiewicz"}, {"exact_mask", false}}, 1.f);
    report("P2 exact mask: gradient only in the linear region", exact.grads[0] == std::vector<float>{-1.f, 0.f, 0.f} && exact.grads[1] == std::vector<float>{1.f, 0.f, 0.f});
    report("P2 exact_mask=false keeps the Python slope at gap<0", python.grads[0] == std::vector<float>{-1.f, -1.f, 0.f} && python.grads[1] == std::vector<float>{1.f, 1.f, 0.f});
}

TEST_CASE("P3: MAE gradient is sign(pred - target)/N with sign(0) = 0", "[proposals][P3]") {
    auto l = loss("mae");
    const A g = l->backward(vec({1.f, 2.f, 3.f, 4.f}, {2, 2}), tgt(vec({1.f, 0.f, 5.f, 4.f}, {2, 2})), *b);
    report("P3 mae: 0 at equality, +-1/N elsewhere", flat(g) == std::vector<float>{0.f, 0.25f, -0.25f, 0.f});
}

TEST_CASE("P4/P5: cross-entropy and KL gradients are the derivatives of the batch-mean losses", "[proposals][P4][P5]") {
    const int B = 4, C = 3;
    std::vector<double> logits = {0.3, -1.2, 2.0, 1.1, 0.4, -0.7, -2.0, 0.9, 0.1, 0.0, 1.5, 1.4};
    std::vector<float> t_ce(B * C, 0.f);
    for (int r = 0; r < B; ++r) t_ce[r * C + (r % C)] = 1.f;
    std::vector<float> lf(logits.begin(), logits.end());
    auto ce = loss("cross_entropy")->backward(vec(lf, {B, C}), tgt(vec(t_ce, {B, C})), *b);
    auto ce_num = numeric_grad(logits, [&](const std::vector<double>& x) {
        auto p = softmax_rows(x, B, C);
        double L = 0;
        for (int i = 0; i < B * C; ++i) L -= t_ce[i] * std::log(p[i]);
        return L / B;
    });
    report("P4 cross_entropy = d(mean over rows)/d logits", max_err(flat(ce), ce_num) < 1e-4, std::format("err {:.1e}", max_err(flat(ce), ce_num)));

    std::vector<double> tl = {0.5, 1.0, -0.3, 2.0, -1.0, 0.2, 0.0, 0.7, 1.3, -0.4, 0.8, 0.1};
    std::vector<float> tf(tl.begin(), tl.end());
    auto kl = loss("kl_divergence_logits")->backward(vec(lf, {B, C}), tgt(vec(tf, {B, C})), *b);
    auto q = softmax_rows(tl, B, C);
    auto kl_num = numeric_grad(logits, [&](const std::vector<double>& x) {
        auto p = softmax_rows(x, B, C);
        double L = 0;
        for (int i = 0; i < B * C; ++i) L += q[i] * (std::log(q[i]) - std::log(p[i]));
        return L / B;
    });
    report("P5 kl_divergence_logits = d(mean over rows KL)/d logits", max_err(flat(kl), kl_num) < 1e-4, std::format("err {:.1e}", max_err(flat(kl), kl_num)));
}

TEST_CASE("P6: Dice gradient is the quotient rule with eps in numerator and denominator", "[proposals][P6]") {
    const double eps = 0.5;
    std::vector<double> p = {0.05, 0.4, 0.2, 0.1, 0.35, 0.15};
    std::vector<float> t = {1.f, 0.f, 1.f, 0.f, 0.f, 1.f}, pf(p.begin(), p.end());
    auto g = LossRegistry<A>::instance().create("dice_f1", LossParams{{"eps", eps}})->backward(vec(pf, {6, 1}), tgt(vec(t, {6, 1})), *b);
    auto num = numeric_grad(p, [&](const std::vector<double>& x) {
        double I = 0, S = 0;
        for (int i = 0; i < 6; ++i) { I += x[i] * t[i]; S += x[i] + t[i]; }
        return 1.0 - (2 * I + eps) / (S + eps);
    });
    report("P6 dice_f1 = exact derivative (eps in num. and den.)", max_err(flat(g), num) < 1e-4, std::format("err {:.1e}", max_err(flat(g), num)));
    // the old Python formula (no eps in the numerator, S instead of S+eps in the product, divided by N)
    std::vector<double> old(6);
    double I = 0, S = 0;
    for (int i = 0; i < 6; ++i) { I += p[i] * t[i]; S += p[i] + t[i]; }
    for (int i = 0; i < 6; ++i) old[i] = -(2 * t[i] * S - 2 * I) / ((S + eps) * (S + eps)) / 6.0;
    double far = 0;
    for (int i = 0; i < 6; ++i) far = std::max(far, std::abs(old[i] * 6.0 - num[i]));
    report("P6 (the Python formula is N times smaller and off by the eps terms)", far > 1e-2, std::format("gap {:.2f}", far));
}

TEST_CASE("P7: GradMax push_sign: +1 = Python (revives a dead ReLU), -1 = descent-consistent (opposite push)", "[proposals][P7]") {
    auto experiment = [&](std::optional<double> push_sign, int steps) {
        TapeBuilder<A> builder(b);
        builder.register_input("X", Shape{"B", 2}).register_parameter("W", b->zeros({2, 2})).register_parameter("Bi", b->zeros({1, 2}));
        auto tape = builder.add_operation("Linear", "Lin", {"X", "W", "Bi"}).add_operation("ReLU", "Out", {"Lin"}).build();
        tape->set_verbose(false);
        OptimizerParams hp{.lr = 0.1, .weight_decay = 0.0, .growth_rate = 0.2, .threshold = 1e-3};
        hp.push_sign = push_sign;
        auto opt = tape->create_optimizer("GradMax", hp);
        auto mae = LossRegistry<A>::instance().create("mae", LossParams{});
        const A x = vec({-2.f, -3.f, -1.5f, -4.f}, {2, 2}), y = vec({1.f, 1.f, 1.f, 1.f}, {2, 2});
        double out = 0;
        for (int s = 0; s < steps; ++s) {
            tape->forward({{"X", x}});
            tape->add_loss("Out", std::shared_ptr<const LossFunction<A>>(loss("mae")), y);
            tape->backward();
            opt->clip_grad_and_step(0.5);
            out = b->sum_all(tape->tensor("Out").data);
        }
        return std::make_pair(flat(tape->tensor("W").data), out);
    };
    auto [w_default, out_default] = experiment(std::nullopt, 5);
    auto [w_py, out_py] = experiment(1.0, 5);
    auto [w_desc, out_desc] = experiment(-1.0, 5);
    auto w1_py = experiment(1.0, 1).first, w1_desc = experiment(-1.0, 1).first;
    bool opposite = true;
    for (std::size_t i = 0; i < w1_py.size(); ++i) opposite = opposite && std::abs(w1_py[i] + w1_desc[i]) < 1e-6 && w1_py[i] != 0.f;
    report("P7 default push_sign == +1 (Python)", w_default == w_py && out_default == out_py);
    report("P7 +1 revives the dead ReLU, -1 does not", out_py > 0.0 && out_desc == 0.0, std::format("outputs {:.3f} / {:.3f}", out_py, out_desc));
    report("P7 the two signs push in opposite directions", opposite);
}

TEST_CASE("P8: GELU uses the full-precision sqrt(2/pi)", "[proposals][P8]") {
    report("P8 kSqrt2OverPi == sqrt(2/pi)", std::abs(logds::AGREE::detail::kSqrt2OverPi - std::sqrt(2.0 / std::acos(-1.0))) < 1e-15);
    std::vector<float> x = {-3.f, -1.f, -0.2f, 0.f, 0.4f, 1.5f, 4.f};
    auto r = run_op("GELU", {{1, 7}}, {x}, {}, 1.f);
    std::vector<double> want;
    for (float v : x) want.push_back(0.5 * v * (1.0 + std::tanh(std::sqrt(2.0 / std::acos(-1.0)) * (v + 0.044715 * v * v * v))));
    report("P8 GELU forward vs double reference", max_err(r.out, want) < 3e-7, std::format("err {:.1e}", max_err(r.out, want)));
    std::vector<double> dwant;
    for (double v : std::vector<double>(x.begin(), x.end())) {
        auto f = [](double z) { return 0.5 * z * (1.0 + std::tanh(std::sqrt(2.0 / std::acos(-1.0)) * (z + 0.044715 * z * z * z))); };
        dwant.push_back(clip2((f(v + 1e-6) - f(v - 1e-6)) / 2e-6));
    }
    report("P8 GELU backward vs finite differences", max_err(r.grads[0], dwant) < 1e-4, std::format("err {:.1e}", max_err(r.grads[0], dwant)));
}

TEST_CASE("P9: Aggregate MAX / MIN share the gradient equally among ties", "[proposals][P9]") {
    auto grads = [&](const char* mode, std::vector<float> x) { return run_op("Aggregate", {{2, 3}}, {x}, {{"mode", mode}, {"retained_axes", std::vector<std::int64_t>{0}}}, 1.f).grads[0]; };
    report("P9 MAX: ties share the gradient (0.5 / 0.5)", grads("MAX", {3, 3, 1, 2, 5, 5}) == std::vector<float>{0.5f, 0.5f, 0.f, 0.f, 0.5f, 0.5f});
    report("P9 MIN: ties share the gradient (0.5 / 0.5)", grads("MIN", {1, 1, 3, 4, 2, 2}) == std::vector<float>{0.5f, 0.5f, 0.f, 0.f, 0.5f, 0.5f});
    report("P9 MAX: no tie -> full gradient on the argmax", grads("MAX", {1, 2, 3, 9, 4, 5}) == std::vector<float>{0.f, 0.f, 1.f, 1.f, 0.f, 0.f});
    report("P9 MAX: three-way tie -> 1/3 each", grads("MAX", {2, 2, 2, 1, 1, 7})[0] > 0.333f && grads("MAX", {2, 2, 2, 1, 1, 7})[0] < 0.334f);
}
