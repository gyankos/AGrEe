// jit_harness.hpp - shared helpers of the JIT unit tests (Catch2): plain tape vs optimised tape of the same builder.
//
// build(false) and build(true) come from ONE builder (they share the parameter tensors); the harness runs forward and
// backward_with_multiple_external_grads (all-ones gradient on the sinks) and compares outputs and parameter gradients.
#pragma once
#include <chrono>
#include <cmath>
#include <filesystem>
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
using Builder = TapeBuilder<A>;

static std::shared_ptr<StdBackend> b = std::make_shared<StdBackend>();
// the single-loop pointwise fusion is off by default (slower than the un-fused graph); the tests still exercise it
static const bool pointwise_enabled_for_tests = (jit_options().pointwise = true);

static std::vector<float> randn(NumpyLegacyRandn& r, std::size_t n, double scale = 1.0) {
    std::vector<float> v(n);
    for (auto& x : v) x = static_cast<float>(r.next() * scale);
    return v;
}
static A param(std::uint32_t seed, IntShape s, double scale) {
    NumpyLegacyRandn r;
    r.seed(seed);
    return b->from_vector(randn(r, element_count(s), scale), s);
}

static A vec(std::vector<float> v, IntShape s) { return b->from_vector(v, s); }

struct Result { std::map<std::string, std::vector<float>> out, grad; std::vector<std::string> log; };

static Result run(Builder& builder, bool optimize, const A& x, const std::vector<std::string>& params) {
    auto tape = builder.build(optimize);
    tape->set_verbose(false);
    auto outs = tape->transform({{"X", x}});
    std::map<std::string, A> ext;
    Result r;
    for (auto& [n, v] : outs) {
        r.out[n] = b->to_vector(v);
        ext.emplace(n, b->from_vector(std::vector<float>(r.out[n].size(), 1.f), b->shape(v)));
    }
    tape->backward_with_multiple_external_grads(ext);
    for (auto& p : params) r.grad[p] = tape->tensor(p).has_grad() ? b->to_vector(tape->tensor(p).grad) : std::vector<float>{};
    r.log = tape->jit_report();
    return r;
}

static double max_diff(const std::map<std::string, std::vector<float>>& a, const std::map<std::string, std::vector<float>>& c) {
    double m = 0;
    if (a.size() != c.size()) return 1e30;
    for (auto& [k, v] : a) {
        auto it = c.find(k);
        if (it == c.end() || it->second.size() != v.size()) return 1e30;
        for (std::size_t i = 0; i < v.size(); ++i) m = std::max(m, static_cast<double>(std::abs(v[i] - it->second[i])));
    }
    return m;
}

static bool has(const std::vector<std::string>& log, const std::string& s) {
    for (auto& l : log) if (l.find(s) != std::string::npos) return true;
    return false;
}
static double max_abs(const std::map<std::string, std::vector<float>>& m) {
    double r = 0;
    for (auto& [k, v] : m) for (float f : v) r = std::max(r, static_cast<double>(std::abs(f)));
    return r;
}
// plain tape vs optimised tape of the same builder; states whether a merge must (or must not) appear in the report
[[maybe_unused]] static void check_merge(const std::string& label, Builder& builder, const A& x, const std::vector<std::string>& params, double tol_fwd, double tol_bwd, bool expect_merge,
                        const std::string& merged_name = "") {
    INFO(label);
    auto plain = run(builder, false, x, params);
    auto fused = run(builder, true, x, params);
    const double df = max_diff(plain.out, fused.out), db = max_diff(plain.grad, fused.grad);
    std::string report;
    for (auto& l : fused.log) report += "\n    " + l;
    INFO("jit report:" << report);
    INFO("forward diff " << df << " (tolerance " << tol_fwd << "), backward diff " << db << " (tolerance " << tol_bwd << ")");
    CHECK(df <= tol_fwd);
    CHECK(db <= tol_bwd * std::max(1.0, tol_bwd > 0 ? max_abs(plain.grad) : 1.0));  // non-zero tolerances are relative to the gradient scale (clip off -> large values)
    CHECK(has(fused.log, "merge") == expect_merge);
    if (!merged_name.empty()) CHECK(has(fused.log, merged_name));
    std::cout << std::format("{:<44} fwd {:>9.2e}  bwd {:>9.2e}\n", label, df, db);
}

[[maybe_unused]] static void lin(Builder& bd, const std::string& n, std::uint32_t seed, int out = 3) {
    bd.register_parameter("W_" + n, param(seed, {4, out}, 0.5), {.requires_grad = true})
        .register_parameter("B_" + n, vec(std::vector<float>(out, 0.1f), {1, out}), {.requires_grad = true});
    bd.add_operation("Linear", n, {"X", "W_" + n, "B_" + n});
}
[[maybe_unused]] static std::vector<std::string> pnames(std::initializer_list<const char*> ns) {
    std::vector<std::string> r;
    for (auto n : ns) { r.push_back(std::string("W_") + n); r.push_back(std::string("B_") + n); }
    return r;
}
[[maybe_unused]] static Builder base(const GradClip& clip = {}) {
    Builder bd(b);
    bd.set_grad_clip(clip);
    bd.register_input("X", Shape{"B", 4});
    return bd;
}


// the optimised tape must return what the plain one returns; `expect_fusion`: some pass must have fired
[[maybe_unused]] static void check_equal(const std::string& label, Builder& builder, const A& x, const std::vector<std::string>& params, double tol_fwd, double tol_bwd, bool expect_fusion = true) {
    INFO(label);
    auto plain = run(builder, false, x, params);
    auto fused = run(builder, true, x, params);
    const double df = max_diff(plain.out, fused.out), db = max_diff(plain.grad, fused.grad);
    std::string report;
    for (auto& l : fused.log) report += "\n    " + l;
    INFO("jit report:" << report);
    INFO("forward diff " << df << " (tolerance " << tol_fwd << "), backward diff " << db << " (tolerance " << tol_bwd << ")");
    CHECK(df <= tol_fwd);
    CHECK(db <= tol_bwd);
    if (expect_fusion) CHECK(fused.log.size() > 1);
    std::cout << std::format("{:<44} fwd {:>9.2e}  bwd {:>9.2e}\n", label, df, db);
}
