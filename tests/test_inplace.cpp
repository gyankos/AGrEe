// test_inplace.cpp (Catch2) - the in-place / buffer-reuse layer and the GEMM dispatch, on every backend.
//
//  * every in-place primitive returns EXACTLY the value of its value-semantic twin (bitwise), for the 4 broadcast patterns;
//  * gemm() (all transpose combinations, beta = 0 / 1 / 0.5) agrees with a double-precision reference;
//  * rvalue reuse overwrites temporaries but never an lvalue, and a shared handle is never corrupted;
//  * a JIT-compiled tape (in-place mode on) trains exactly like the plain tape: same outputs, same gradients, several steps.
#include "jit_harness.hpp"

#include <random>

namespace {

template <class Bk>
using T = typename Bk::tensor_type;

template <class Bk>
T<Bk> make(const Bk& bk, IntShape s, unsigned seed, bool positive = false) {
    std::mt19937 g(seed);
    std::uniform_real_distribution<float> d(positive ? 0.5f : -2.f, positive ? 3.f : 2.f);
    std::vector<float> v(element_count(s));
    for (auto& x : v) x = d(g);
    return bk.from_vector(v, s);
}

template <class Bk>
bool same(const Bk& bk, const T<Bk>& a, const T<Bk>& c) {
    return bk.shape(a) == bk.shape(c) && bk.to_vector(a) == bk.to_vector(c);
}

template <class Bk>
void primitives_match_value_semantics(const char* name) {
    INFO("backend " << name);
    Bk bk;
    const auto x = make(bk, {5, 7}, 1);
    for (const IntShape& ys : std::vector<IntShape>{{5, 7}, {1, 7}, {5, 1}, {1, 1}}) {
        INFO("y shape " << repr(ys));
        const auto y = make(bk, ys, 2, /*positive=*/true);
        auto t = x;
        bk.add_(t, y);
        CHECK(same(bk, t, bk.add(x, y)));
        t = x;
        bk.sub_(t, y);
        CHECK(same(bk, t, bk.sub(x, y)));
        t = x;
        bk.mul_(t, y);
        CHECK(same(bk, t, bk.mul(x, y)));
        t = x;
        bk.div_(t, y);
        CHECK(same(bk, t, bk.div(x, y)));
        for (double c : {0.7, 1e30}) {  // finite and (almost) unbounded clip
            auto g = make(bk, {5, 7}, 3);
            const auto ref = bk.add(g, bk.clip(y, -c, c));
            bk.add_clipped_(g, y, c);
            CHECK(same(bk, g, ref));
        }
    }
    const auto pos = make(bk, {5, 7}, 4, true);
    auto t = x;
    bk.adds_(t, 0.3);   CHECK(same(bk, t, bk.adds(x, 0.3)));
    t = x; bk.muls_(t, -1.7);  CHECK(same(bk, t, bk.muls(x, -1.7)));
    t = x; bk.divs_(t, 3.0);   CHECK(same(bk, t, bk.divs(x, 3.0)));
    t = x; bk.rsubs_(1.0, t);  CHECK(same(bk, t, bk.rsubs(1.0, x)));
    t = pos; bk.rdivs_(1.0, t); CHECK(same(bk, t, bk.rdivs(1.0, pos)));
    t = x; bk.clip_(t, -0.5, 0.9); CHECK(same(bk, t, bk.clip(x, -0.5, 0.9)));
    t = x; bk.exp_(t);   CHECK(same(bk, t, bk.exp(x)));
    t = x; bk.tanh_(t);  CHECK(same(bk, t, bk.tanh(x)));
    t = pos; bk.log_(t);   CHECK(same(bk, t, bk.log(pos)));
    t = pos; bk.log1p_(t); CHECK(same(bk, t, bk.log1p(pos)));
    t = pos; bk.sqrt_(t);  CHECK(same(bk, t, bk.sqrt(pos)));
    t = x; bk.fill_zero_(t); CHECK(same(bk, t, bk.zeros_like(x)));
}

template <class Bk>
void gemm_matches_reference(const char* name) {
    INFO("backend " << name);
    Bk bk;
    const std::int64_t M = 5, K = 7, N = 3;
    for (bool tx : {false, true})
        for (bool tw : {false, true})
            for (double beta : {0.0, 1.0, 0.5}) {
                INFO("tx=" << tx << " tw=" << tw << " beta=" << beta);
                const auto x = make(bk, tx ? IntShape{K, M} : IntShape{M, K}, 11);
                const auto w = make(bk, tw ? IntShape{N, K} : IntShape{K, N}, 12);
                auto out = make(bk, {M, N}, 13);
                const auto out0 = bk.to_vector(out);
                const auto xv = bk.to_vector(x), wv = bk.to_vector(w);
                bk.gemm(out, x, w, tx, tw, beta);
                const auto got = bk.to_vector(out);
                REQUIRE(bk.shape(out) == IntShape{M, N});
                for (std::int64_t i = 0; i < M; ++i)
                    for (std::int64_t j = 0; j < N; ++j) {
                        double acc = 0;
                        for (std::int64_t k = 0; k < K; ++k)
                            acc += static_cast<double>(xv[tx ? k * M + i : i * K + k]) * static_cast<double>(wv[tw ? j * K + k : k * N + j]);
                        const double want = acc + (beta == 0.0 ? 0.0 : beta * out0[i * N + j]);
                        CHECK(std::abs(got[i * N + j] - want) <= 1e-4 * (1.0 + std::abs(want)));
                    }
            }
    // a destination of the wrong shape (or an empty one) is re-allocated
    typename Bk::tensor_type empty;
    if constexpr (!std::is_same_v<Bk, void>) {
        const auto x = make(bk, {4, 6}, 21), w = make(bk, {6, 2}, 22);
        bk.gemm(empty, x, w, false, false, 1.0);
        CHECK(same(bk, empty, bk.dot(x, w)));
    }
}

template <class Bk>
void rvalue_reuse_is_transparent(const char* name) {
    INFO("backend " << name);
    Bk bk;
    const auto x = make(bk, {6, 4}, 31);
    const auto y = make(bk, {1, 4}, 32);
    const auto want = bk.exp(bk.adds(bk.mul(x, y), 0.25));
    bk.set_inplace(true);
    const auto before = bk.to_vector(x);
    const auto got = bk.exp(bk.adds(bk.mul(x, y), 0.25));  // every intermediate is a temporary: all three reuse one buffer
    CHECK(same(bk, got, want));
    CHECK(bk.to_vector(x) == before);  // lvalues are never overwritten
    // a handle that shares storage with the operand must keep its value
    auto owner = bk.adds(x, 1.0);
    auto alias = owner;
    bk.add_(owner, y);
    CHECK(same(bk, alias, bk.adds(x, 1.0)));
    CHECK(same(bk, owner, bk.add(bk.adds(x, 1.0), y)));
    bk.set_inplace(false);
}

// ---- end-to-end: plain tape vs JIT tape (in-place mode) -----------------------------------------------------------------
template <class Bk>
struct Net {
    using Tp = T<Bk>;
    std::shared_ptr<Bk> bk = std::make_shared<Bk>();
    TapeBuilder<Tp> bd;
    explicit Net(const GradClip& clip) : bd(bk) {
        bd.set_grad_clip(clip);
        bd.register_input("X", Shape{"B", 4});
        auto P = [&](const char* n, IntShape s, unsigned seed, double sc) {
            std::mt19937 g(seed);
            std::normal_distribution<float> d(0.f, static_cast<float>(sc));
            std::vector<float> v(element_count(s));
            for (auto& x : v) x = d(g);
            bd.register_parameter(n, bk->from_vector(v, s), {.requires_grad = true});
        };
        P("W0", {4, 6}, 1, 0.5); P("b0", {1, 6}, 2, 0.1);
        P("Wu", {6, 6}, 3, 0.4); P("bu", {1, 6}, 4, 0.1);
        P("Wv", {6, 6}, 5, 0.4); P("bv", {1, 6}, 6, 0.1);
        P("Wo", {6, 2}, 7, 0.5); P("bo", {1, 2}, 8, 0.1);
        bd.add_operation("Linear", "z", {"X", "W0", "b0"})
            .add_operation("GELU", "g", {"z"})
            .add_operation("ScalarAlgebra", "m", {"g"}, {.params = {{"mode", "MUL"}, {"scalar", 0.5}}})
            .add_operation("Linear", "u", {"m", "Wu", "bu"})
            .add_operation("Sigmoid", "su", {"u"})
            .add_operation("Linear", "v", {"m", "Wv", "bv"})
            .add_operation("Tanh", "sv", {"v"})
            .add_operation("HadamardProduct", "h1", {"su", "sv"})
            .add_operation("HadamardProduct", "h2", {"h1", "m"})
            .add_operation("CellWiseSum", "x1", {"g", "h2"})
            .add_operation("Linear", "out", {"x1", "Wo", "bo"});
    }
};

template <class Bk>
void jit_inplace_trains_like_plain(const char* name, const GradClip& clip, double tol) {
    INFO("backend " << name << ", clip contribution " << clip.contribution);
    Net<Bk> plain(clip), fast(clip);
    auto tp = plain.bd.build(false);
    auto tf = fast.bd.build(true);
    REQUIRE_FALSE(plain.bk->inplace());
    REQUIRE(fast.bk->inplace());
    bool logged = false;
    for (auto& l : tf->jit_report()) logged = logged || l.find("inplace") != std::string::npos;
    CHECK(logged);
    tp->set_verbose(false);
    tf->set_verbose(false);
    for (int step = 0; step < 4; ++step) {  // several steps: persistent buffers must be reset correctly between them
        const auto x = make(*plain.bk, {8, 4}, 100 + step);
        const auto xf = fast.bk->from_vector(plain.bk->to_vector(x), {8, 4});
        auto op = tp->transform({{"X", x}});
        auto of = tf->transform({{"X", xf}});
        auto up = plain.bk->from_vector(std::vector<float>(16, 1.f), {8, 2});
        auto uf = fast.bk->from_vector(std::vector<float>(16, 1.f), {8, 2});
        tp->backward_with_external_grad("out", up);
        tf->backward_with_external_grad("out", uf);
        const auto a = plain.bk->to_vector(op.at("out")), c = fast.bk->to_vector(of.at("out"));
        REQUIRE(a.size() == c.size());
        for (std::size_t i = 0; i < a.size(); ++i) CHECK(std::abs(a[i] - c[i]) <= tol * (1.0 + std::abs(a[i])));
        for (const char* p : {"W0", "b0", "Wu", "bu", "Wv", "bv", "Wo", "bo"}) {
            const auto ga = plain.bk->to_vector(*tp->tensor(p).grad), gc = fast.bk->to_vector(*tf->tensor(p).grad);
            REQUIRE(ga.size() == gc.size());
            for (std::size_t i = 0; i < ga.size(); ++i) CHECK(std::abs(ga[i] - gc[i]) <= tol * (1.0 + std::abs(ga[i])));
        }
    }
}

template <class Bk>
void fused_activations_equal_the_composite_chain(const char* name, double tol) {
    INFO("backend " << name);
    Bk bk;
    using Base = Backend<T<Bk>>;
    for (float scale : {0.5f, 3.f, 40.f}) {  // includes the saturated regime (|x| > 15)
        auto x = make(bk, {6, 5}, 51);
        bk.muls_(x, scale);
        const auto up = make(bk, {6, 5}, 52);
        auto close = [&](const T<Bk>& a, const T<Bk>& c) {
            const auto va = bk.to_vector(a), vc = bk.to_vector(c);
            REQUIRE(va.size() == vc.size());
            for (std::size_t i = 0; i < va.size(); ++i) CHECK(std::abs(va[i] - vc[i]) <= tol * (1.0 + std::abs(vc[i])));
        };
        close(bk.act_sigmoid(x), bk.Base::act_sigmoid(x));
        const auto y = bk.Base::act_sigmoid(x);
        close(bk.act_sigmoid_grad(y, up), bk.Base::act_sigmoid_grad(y, up));
        close(bk.act_tanh(x), bk.Base::act_tanh(x));
        const auto yt = bk.Base::act_tanh(x);
        close(bk.act_tanh_grad(yt, up), bk.Base::act_tanh_grad(yt, up));
        T<Bk> t1, t2;
        close(bk.act_gelu(x, t1), bk.Base::act_gelu(x, t2));
        close(bk.act_gelu_grad(x, t2, up), bk.Base::act_gelu_grad(x, t2, up));
    }
}

}  // namespace

TEST_CASE("fused activations equal the composite chain (std / NumCpp: libm tanh vs the vectorised form, <= 2e-6)", "[inplace][act]") {
    fused_activations_equal_the_composite_chain<StdBackend>("std", 2e-6);
    fused_activations_equal_the_composite_chain<NumCppBackend>("numcpp", 2e-6);
#ifdef MINI_WITH_TORCH
    fused_activations_equal_the_composite_chain<TorchBackend>("torch", 2e-6);
#endif
}

TEST_CASE("in-place primitives equal their value-semantic twins", "[inplace]") {
    primitives_match_value_semantics<StdBackend>("std");
    primitives_match_value_semantics<NumCppBackend>("numcpp");
#ifdef MINI_WITH_TORCH
    primitives_match_value_semantics<TorchBackend>("torch");
#endif
}

TEST_CASE("gemm: all transpose combinations and beta values", "[inplace][gemm]") {
    std::cout << "GEMM provider: " << logds::AGREE::kernels::gemm_provider() << ", max threads " << logds::AGREE::kernels::max_threads() << "\n";
    gemm_matches_reference<StdBackend>("std");
    gemm_matches_reference<NumCppBackend>("numcpp");
#ifdef MINI_WITH_TORCH
    gemm_matches_reference<TorchBackend>("torch");
#endif
}

TEST_CASE("rvalue reuse never touches lvalues or shared handles", "[inplace]") {
    rvalue_reuse_is_transparent<StdBackend>("std");
    rvalue_reuse_is_transparent<NumCppBackend>("numcpp");
#ifdef MINI_WITH_TORCH
    rvalue_reuse_is_transparent<TorchBackend>("torch");
#endif
}

TEST_CASE("JIT in-place tape trains like the plain tape (default clipping)", "[inplace][jit]") {
    jit_inplace_trains_like_plain<StdBackend>("std", GradClip{}, 1e-5);
    jit_inplace_trains_like_plain<NumCppBackend>("numcpp", GradClip{}, 1e-5);
#ifdef MINI_WITH_TORCH
    jit_inplace_trains_like_plain<TorchBackend>("torch", GradClip{}, 1e-5);
#endif
}

TEST_CASE("JIT in-place tape trains like the plain tape (clipping off: GEMM accumulates in place)", "[inplace][jit][clip]") {
    jit_inplace_trains_like_plain<StdBackend>("std", GradClip::off(), 1e-5);
    jit_inplace_trains_like_plain<NumCppBackend>("numcpp", GradClip::off(), 1e-5);
#ifdef MINI_WITH_TORCH
    jit_inplace_trains_like_plain<TorchBackend>("torch", GradClip::off(), 1e-5);
#endif
}

TEST_CASE("persistent buffers: outputs and gradients keep their allocation across steps", "[inplace][jit]") {
    Net<StdBackend> net(GradClip::off());
    auto tape = net.bd.build(true);
    tape->set_verbose(false);
    const auto x = make(*net.bk, {8, 4}, 5);
    const auto up = net.bk->from_vector(std::vector<float>(16, 1.f), {8, 2});
    tape->transform({{"X", x}});
    tape->backward_with_external_grad("out", up);
    auto out_tensor = [&] { return tape->state()->op_of[tape->state()->node_by_name.at("out")]->output(); };
    const float* out_ptr = out_tensor()->data->values().data();
    const float* w_ptr = tape->tensor("W0").grad->values().data();
    for (int i = 0; i < 3; ++i) {
        tape->transform({{"X", x}});
        tape->backward_with_external_grad("out", up);
    }
    CHECK(tape->tensor("W0").grad->values().data() == w_ptr);
    CHECK(out_tensor()->data->values().data() == out_ptr);
}

TEST_CASE("fast_exp is accurate and well behaved", "[inplace][act]") {
    double worst = 0;
    for (float x = -87.f; x < 88.f; x += 0.0137f) {
        const double want = std::exp(static_cast<double>(x)), got = logds::AGREE::act::fast_exp(x);
        worst = std::max(worst, std::abs(got - want) / want);
    }
    CHECK(worst < 3e-7);  // a few ulp of float32
    CHECK(logds::AGREE::act::fast_exp(0.f) == 1.f);
    CHECK(std::isfinite(logds::AGREE::act::fast_exp(1000.f)));   // clamped, never inf / NaN
    CHECK(logds::AGREE::act::fast_exp(-1000.f) >= 0.f);
}

// Layer-parallel schedule (independent DAG nodes of one layer run concurrently) gives the same result as the sequential order up to float summation order (a gradient with >= 3 consumers in different layers is added in another order).
template <class Bk>
void layered_equals_sequential(const char* name, const GradClip& clip) {
    INFO("backend " << name);
    Net<Bk> s(clip), l(clip);
    auto ts = s.bd.build(true);
    auto tl = l.bd.build(true);
    tl->set_layer_parallel(true);
    ts->set_verbose(false);
    tl->set_verbose(false);
    for (int step = 0; step < 3; ++step) {
        const auto x = make(*s.bk, {8, 4}, 300 + step);
        const auto xl = l.bk->from_vector(s.bk->to_vector(x), {8, 4});
        const auto os = ts->transform({{"X", x}}), ol = tl->transform({{"X", xl}});
        const auto up = s.bk->from_vector(std::vector<float>(16, 1.f), {8, 2}), ul = l.bk->from_vector(std::vector<float>(16, 1.f), {8, 2});
        ts->backward_with_external_grad("out", up);
        tl->backward_with_external_grad("out", ul);
        auto close = [&](const std::vector<float>& a, const std::vector<float>& c) {
            REQUIRE(a.size() == c.size());
            for (std::size_t i = 0; i < a.size(); ++i) CHECK(std::abs(a[i] - c[i]) <= 2e-6 * (1.0 + std::abs(a[i])));
        };
        close(s.bk->to_vector(os.at("out")), l.bk->to_vector(ol.at("out")));
        for (const char* p : {"W0", "b0", "Wu", "bu", "Wv", "bv", "Wo", "bo"}) close(s.bk->to_vector(*ts->tensor(p).grad), l.bk->to_vector(*tl->tensor(p).grad));
    }
    const auto& L = ts->state()->layers();
    CHECK(L.nodes.size() > 1);
    std::size_t widest = 0;
    for (auto& v : L.nodes) widest = std::max(widest, v.size());
    CHECK(widest >= 2);  // the u / v branches are independent
}

TEST_CASE("layer-parallel schedule equals the sequential order (up to summation order)", "[inplace][jit][layers]") {
    layered_equals_sequential<StdBackend>("std", GradClip{});
    layered_equals_sequential<NumCppBackend>("numcpp", GradClip::off());
#ifdef MINI_WITH_TORCH
    layered_equals_sequential<TorchBackend>("torch", GradClip{});
#endif
}

// Optimiser steps in JIT in-place mode (moments / weights updated in their own buffers) reproduce the value-semantic steps.
template <class Bk>
void optimizer_inplace_matches(const char* name, const char* opt_name) {
    INFO("backend " << name << ", optimiser " << opt_name);
    Net<Bk> plain(GradClip::off()), fast(GradClip::off());
    auto tp = plain.bd.build(false);
    auto tf = fast.bd.build(true);
    tp->set_verbose(false);
    tf->set_verbose(false);
    OptimizerParams hp;
    hp.lr = 0.01;
    auto op = tp->create_optimizer(opt_name, hp);
    auto of = tf->create_optimizer(opt_name, hp);
    for (int step = 0; step < 5; ++step) {
        const auto x = make(*plain.bk, {8, 4}, 500 + step);
        const auto xf = fast.bk->from_vector(plain.bk->to_vector(x), {8, 4});
        tp->forward({{"X", x}});
        tf->forward({{"X", xf}});
        tp->backward_with_external_grad("out", plain.bk->from_vector(std::vector<float>(16, 1.f), {8, 2}));
        tf->backward_with_external_grad("out", fast.bk->from_vector(std::vector<float>(16, 1.f), {8, 2}));
        op->step();
        of->step();
        for (const char* p : {"W0", "Wu", "Wo", "bo"}) {
            const auto a = plain.bk->to_vector(*tp->tensor(p).data), c = fast.bk->to_vector(*tf->tensor(p).data);
            REQUIRE(a.size() == c.size());
            for (std::size_t i = 0; i < a.size(); ++i) CHECK(std::abs(a[i] - c[i]) <= 1e-5 * (1.0 + std::abs(a[i])));
        }
    }
}

TEST_CASE("in-place optimiser steps equal the value-semantic steps", "[inplace][optim]") {
    for (const char* o : {"SGDMomentum", "AdamW", "AdaGrad", "RMSprop", "Lion", "NSLion", "GradMax"}) {
        optimizer_inplace_matches<StdBackend>("std", o);
        optimizer_inplace_matches<NumCppBackend>("numcpp", o);
#ifdef MINI_WITH_TORCH
        optimizer_inplace_matches<TorchBackend>("torch", o);
#endif
    }
}

// Loss gradients are built from backend primitives: with in-place mode on, their temporaries are reused through the rvalue overloads.
// The result must not change, and the caller's prediction / target tensors must stay untouched.
template <class Bk>
void losses_inplace_match(const char* name) {
    INFO("backend " << name);
    Bk bk;
    using Tp = T<Bk>;
    std::vector<float> pv, tv;
    for (int i = 0; i < 24; ++i) { pv.push_back(0.04f + 0.04f * static_cast<float>(i)); tv.push_back(i % 3 == 0 ? 1.f : 0.f); }
    for (const char* ln : {"cross_entropy", "dice_f1", "focal", "fuzzy_hinge", "huber", "kl_divergence_logits", "mae", "semantic_consistency"}) {
        INFO("loss " << ln);
        auto loss = LossRegistry<Tp>::instance().create(ln, LossParams{});
        REQUIRE(loss);
        auto run = [&](bool inplace) {
            bk.set_inplace(inplace);
            const Tp pred = bk.from_vector(pv, {6, 4});
            std::optional<Tp> target = bk.from_vector(tv, {6, 4});
            auto g = bk.to_vector(loss->backward(pred, target, bk));
            CHECK(bk.to_vector(pred) == pv);
            CHECK(bk.to_vector(*target) == tv);
            return g;
        };
        const auto a = run(false), c = run(true);
        REQUIRE(a.size() == c.size());
        for (std::size_t i = 0; i < a.size(); ++i) CHECK(std::abs(a[i] - c[i]) <= 1e-6 * (1.0 + std::abs(a[i])));
        bk.set_inplace(false);
    }
}

TEST_CASE("loss gradients are unchanged by in-place mode", "[inplace][loss]") {
    losses_inplace_match<StdBackend>("std");
    losses_inplace_match<NumCppBackend>("numcpp");
#ifdef MINI_WITH_TORCH
    losses_inplace_match<TorchBackend>("torch");
#endif
}

template <class Bk>
void conv1d_inplace_matches(const char* name, const GradClip& clip) {
    INFO("backend " << name << ", clip " << clip.contribution);
    auto build = [&](bool jit, std::shared_ptr<Bk>& bk) {
        bk = std::make_shared<Bk>();
        TapeBuilder<T<Bk>> bd(bk);
        bd.set_grad_clip(clip);
        bd.register_input("X", Shape{"B", 5});
        std::vector<float> kv(5 * 3);
        for (std::size_t i = 0; i < kv.size(); ++i) kv[i] = 0.1f * static_cast<float>(static_cast<int>(i % 7) - 3);
        bd.register_parameter("K", bk->from_vector(kv, {5, 3}), {.requires_grad = true});
        bd.add_operation("Conv1D", "c", {"X", "K"}).add_operation("Tanh", "out", {"c"});
        return bd.build(jit);
    };
    std::shared_ptr<Bk> bp, bf;
    auto tp = build(false, bp);
    auto tf = build(true, bf);
    tp->set_verbose(false);
    tf->set_verbose(false);
    for (int step = 0; step < 3; ++step) {
        const auto x = make(*bp, {4, 5}, 700 + step);
        const auto xf = bf->from_vector(bp->to_vector(x), {4, 5});
        const auto op = tp->transform({{"X", x}}), of = tf->transform({{"X", xf}});
        tp->backward_with_external_grad("out", bp->from_vector(std::vector<float>(12, 1.f), {4, 3}));
        tf->backward_with_external_grad("out", bf->from_vector(std::vector<float>(12, 1.f), {4, 3}));
        const auto a = bp->to_vector(op.at("out")), c = bf->to_vector(of.at("out"));
        for (std::size_t i = 0; i < a.size(); ++i) CHECK(std::abs(a[i] - c[i]) <= 1e-5 * (1.0 + std::abs(a[i])));
        const auto ga = bp->to_vector(*tp->tensor("K").grad), gc = bf->to_vector(*tf->tensor("K").grad);
        for (std::size_t i = 0; i < ga.size(); ++i) CHECK(std::abs(ga[i] - gc[i]) <= 1e-5 * (1.0 + std::abs(ga[i])));
    }
}

TEST_CASE("Conv1D in-place GEMM path equals the plain path", "[inplace][conv]") {
    for (auto clip : {GradClip{}, GradClip::off()}) {
        conv1d_inplace_matches<StdBackend>("std", clip);
        conv1d_inplace_matches<NumCppBackend>("numcpp", clip);
#ifdef MINI_WITH_TORCH
        conv1d_inplace_matches<TorchBackend>("torch", clip);
#endif
    }
}

TEST_CASE("fast_log matches libm (normal, denormal, special values)", "[inplace][act]") {
    double worst = 0;
    for (float x = 1e-30f; x < 1e30f; x *= 1.0137f) {
        const double ref = std::log(static_cast<double>(x)), got = act::fast_log(x);
        worst = std::max(worst, std::abs(got - ref) / std::max(1.0, std::abs(ref)));
    }
    for (float x = 0.5f; x < 2.f; x += 1e-4f) {  // near 1 the logarithm is tiny: absolute error must stay at the float epsilon
        worst = std::max(worst, std::abs(act::fast_log(x) - std::log(static_cast<double>(x))));
    }
    CHECK(worst < 4e-7);
    CHECK(std::abs(act::fast_log(1e-40f) - std::log(1e-40)) < 1e-4);  // denormal
    CHECK(act::fast_log(0.f) == -std::numeric_limits<float>::infinity());
    CHECK(std::isnan(act::fast_log(-1.f)));
    CHECK(std::isnan(act::fast_log(std::numeric_limits<float>::quiet_NaN())));
    CHECK(act::fast_log(std::numeric_limits<float>::infinity()) == std::numeric_limits<float>::infinity());
}

template <class Bk>
void col_sum_is_the_textbook_sum(const char* name) {
    INFO("backend " << name);
    Bk bk;
    for (auto shape : {IntShape{7, 5}, IntShape{300, 33}, IntShape{1, 9}}) {
        const auto x = make(bk, shape, 77);
        const auto xv = bk.to_vector(x);
        const auto got = bk.to_vector(bk.sum(x, 0, true));
        const std::size_t R = static_cast<std::size_t>(shape[0]), C = static_cast<std::size_t>(shape[1]);
        REQUIRE(got.size() == C);
        for (std::size_t j = 0; j < C; ++j) {
            float acc = 0.f;
            for (std::size_t i = 0; i < R; ++i) acc += xv[i * C + j];
            CHECK(got[j] == acc);  // identical float result: same order of additions
        }
    }
}

TEST_CASE("column sum is exact and ordered like the textbook loop", "[inplace]") {
    col_sum_is_the_textbook_sum<StdBackend>("std");
    col_sum_is_the_textbook_sum<NumCppBackend>("numcpp");
}

// Single-pass block-wise n-ary kernels (ops/ew_fused.hpp) are bit-identical to the generic path (same float operations, same order).
template <class Bk>
void nary_blockwise_is_exact(const char* name, const GradClip& clip, int k, bool product) {
    INFO("backend " << name << ", k=" << k << (product ? " product" : " sum") << ", clip " << clip.contribution);
    auto build = [&](bool jit, std::shared_ptr<Bk>& bk) {
        bk = std::make_shared<Bk>();
        TapeBuilder<T<Bk>> bd(bk);
        bd.set_grad_clip(clip);
        bd.register_input("X", Shape{29, 37});  // 29 x 37 = 1073 floats: not a multiple of the 1024-float block
        std::vector<std::string> names{"X"};
        for (int i = 1; i < k; ++i) {
            std::vector<float> v(29 * 37);
            for (std::size_t j = 0; j < v.size(); ++j) v[j] = 0.3f + 0.01f * static_cast<float>((j * (i + 3)) % 17);
            bd.register_parameter("P" + std::to_string(i), bk->from_vector(v, {29, 37}), {.requires_grad = true});
            names.push_back("P" + std::to_string(i));
        }
        bd.add_operation(product ? "HadamardProduct" : "CellWiseSum", "out", names);
        return bd.build(jit);
    };
    std::shared_ptr<Bk> bp, bf;
    auto tp = build(false, bp);
    auto tf = build(true, bf);
    tp->set_verbose(false);
    tf->set_verbose(false);
    for (int step = 0; step < 3; ++step) {
        const auto x = make(*bp, {29, 37}, 900 + step);
        const auto xf = bf->from_vector(bp->to_vector(x), {29, 37});
        const auto op = tp->transform({{"X", x}}), of = tf->transform({{"X", xf}});
        std::vector<float> ones(29 * 37, 1.5f);
        tp->backward_with_external_grad("out", bp->from_vector(ones, {29, 37}));
        tf->backward_with_external_grad("out", bf->from_vector(ones, {29, 37}));
        CHECK(bp->to_vector(op.at("out")) == bf->to_vector(of.at("out")));
        for (int i = 1; i < k; ++i) {
            const std::string n = "P" + std::to_string(i);
            CHECK(bp->to_vector(*tp->tensor(n).grad) == bf->to_vector(*tf->tensor(n).grad));
        }
    }
}

TEST_CASE("block-wise n-ary sum / product kernels equal the generic path bit for bit", "[inplace][ew]") {
    for (auto clip : {GradClip{}, GradClip::off()})
        for (int k : {2, 3, 4})
            for (bool product : {false, true}) {
                nary_blockwise_is_exact<StdBackend>("std", clip, k, product);
                nary_blockwise_is_exact<NumCppBackend>("numcpp", clip, k, product);
            }
}

// Lazy gradient reset: buffers are marked stale instead of cleared and the first contribution overwrites them. A step must not see the previous
// step's values, tensors that receive no contribution must read as zeros, and re-running a step must reproduce the same gradients bit for bit.
template <class Bk>
void stale_gradients_never_leak(const char* name, const GradClip& clip) {
    INFO("backend " << name << ", clip " << clip.contribution);
    auto build = [&](std::shared_ptr<Bk>& bk) {
        bk = std::make_shared<Bk>();
        TapeBuilder<T<Bk>> bd(bk);
        bd.set_grad_clip(clip);
        bd.register_input("X", Shape{8, 4});
        std::vector<float> w(4 * 3), u(5);
        for (std::size_t i = 0; i < w.size(); ++i) w[i] = 0.1f * static_cast<float>(i % 5) - 0.2f;
        for (std::size_t i = 0; i < u.size(); ++i) u[i] = 1.f + static_cast<float>(i);
        bd.register_parameter("W", bk->from_vector(w, {4, 3}), {.requires_grad = true});
        bd.register_parameter("U", bk->from_vector(u, {1, 5}), {.requires_grad = true});  // never used: its gradient must stay exactly zero
        bd.add_operation("Conv1D", "c", {"X", "W"}).add_operation("Sigmoid", "s", {"c"}).add_operation("Tanh", "t", {"c"})
            .add_operation("HadamardProduct", "out", {"s", "t"});  // "c" has two consumers: first contribution overwrites, second adds
        return bd.build(true);
    };
    std::shared_ptr<Bk> b1, b2;
    auto t1 = build(b1);
    auto t2 = build(b2);
    t1->set_verbose(false);
    t2->set_verbose(false);
    auto step = [&](auto& tape, auto& bk, int seed) {
        const auto x = make(*bk, {8, 4}, seed);
        tape->transform({{"X", x}});
        tape->backward_with_external_grad("out", bk->from_vector(std::vector<float>(24, 1.f), {8, 3}));
        return bk->to_vector(*tape->tensor("W").grad);
    };
    step(*&t1, b1, 11);  // pollute the buffers of tape 1 with a different input
    step(*&t1, b1, 12);
    const auto g1 = step(*&t1, b1, 13);
    const auto g2 = step(*&t2, b2, 13);  // tape 2 sees only seed 13
    CHECK(g1 == g2);
    const auto gu = b1->to_vector(*t1->tensor("U").grad);
    for (float v : gu) CHECK(v == 0.f);
}

TEST_CASE("lazily reset (stale) gradients never leak between steps", "[inplace][stale]") {
    for (auto clip : {GradClip{}, GradClip::off()}) {
        stale_gradients_never_leak<StdBackend>("std", clip);
        stale_gradients_never_leak<NumCppBackend>("numcpp", clip);
#ifdef MINI_WITH_TORCH
        stale_gradients_never_leak<TorchBackend>("torch", clip);
#endif
    }
}

namespace {
// Epilogue fusion: act(pre + bias) in one sweep must equal add_ + act_*_into bit for bit (and, when a backend has no kernel, report it).
template <class Bk>
void epilogue_equals_separate_passes(const char* name) {
    INFO("backend " << name);
    Bk bk;
    for (IntShape sh : std::vector<IntShape>{{6, 9}, {1, 33}, {64, 128}}) {
        const auto pre0 = make(bk, sh, 21);
        const auto bias = make(bk, {1, sh[1]}, 22);
        for (int kind = 0; kind < 3; ++kind) {
            INFO("kind " << kind << " shape " << repr(sh));
            auto pre = pre0;
            std::optional<T<Bk>> out, t;
            if (!bk.act_bias_into(kind, out, pre, bias, &t)) continue;  // no kernel on this backend: the chain falls back
            auto z = pre0;
            bk.add_(z, bias);
            std::optional<T<Bk>> ref, tref;
            if (kind == 0) bk.act_sigmoid_into(ref, z);
            if (kind == 1) bk.act_tanh_into(ref, z);
            if (kind == 2) bk.act_gelu_into(ref, z, tref);
            CHECK(same(bk, *out, *ref));
            if (kind == 2) {
                CHECK(same(bk, *t, *tref));
                CHECK(same(bk, pre, z));  // gelu keeps the pre-activation (its backward needs it)
            }
        }
    }
}
}  // namespace

TEST_CASE("bias + activation epilogue equals the separate passes bit for bit", "[inplace][epilogue]") {
    epilogue_equals_separate_passes<StdBackend>("std");
    epilogue_equals_separate_passes<NumCppBackend>("numcpp");
#ifdef MINI_WITH_TORCH
    epilogue_equals_separate_passes<TorchBackend>("torch");
#endif
}

namespace {
// Linear -> Sigmoid / Tanh / GELU chains (epilogue + shared scratch): JIT equals plain over several steps, also when the batch size changes.
template <class Bk>
void epilogue_chain_tracks_plain_tape(const char* name, const GradClip& clip) {
    INFO("backend " << name << ", clip " << clip.contribution);
    auto build = [&](std::shared_ptr<Bk>& bk, bool jit) {
        bk = std::make_shared<Bk>();
        TapeBuilder<T<Bk>> bd(bk);
        bd.set_grad_clip(clip);
        bd.register_input("X", Shape{"B", 4});
        bd.register_parameter("W", make(*bk, {4, 6}, 31), {.requires_grad = true});
        bd.register_parameter("b", make(*bk, {1, 6}, 32), {.requires_grad = true});
        bd.register_parameter("W2", make(*bk, {6, 6}, 33), {.requires_grad = true});
        bd.register_parameter("b2", make(*bk, {1, 6}, 34), {.requires_grad = true});
        bd.register_parameter("W3", make(*bk, {6, 3}, 35), {.requires_grad = true});
        bd.register_parameter("b3", make(*bk, {1, 3}, 36), {.requires_grad = true});
        bd.add_operation("Linear", "z1", {"X", "W", "b"}).add_operation("Sigmoid", "h1", {"z1"})
            .add_operation("Linear", "z2", {"h1", "W2", "b2"}).add_operation("GELU", "h2", {"z2"})
            .add_operation("Linear", "z3", {"h2", "W3", "b3"}).add_operation("Tanh", "out", {"z3"});
        return bd.build(jit);
    };
    std::shared_ptr<Bk> bj, bp;
    auto tj = build(bj, true);
    auto tp = build(bp, false);
    tj->set_verbose(false);
    tp->set_verbose(false);
    bool saw_chain = false;
    for (const auto& l : tj->jit_report()) saw_chain = saw_chain || l.find("chain") != std::string::npos || l.find("pointwise") != std::string::npos;
    { std::string rep; for (const auto& l : tj->jit_report()) rep += l + "\n"; INFO("jit report:\n" << rep); CHECK(saw_chain); }
    int seed = 40;
    for (int batch : {8, 8, 5, 8, 3, 8}) {
        const auto xj = make(*bj, {batch, 4}, ++seed), xp = make(*bp, {batch, 4}, seed);
        std::string where = "jit";
        std::optional<T<Bk>> oj, op;
        try {
            oj = tj->transform({{"X", xj}}).at("out");
            where = "plain";
            op = tp->transform({{"X", xp}}).at("out");
        } catch (const std::exception& e) {
            FAIL(where << " tape, batch " << batch << ": " << e.what());
        }
        const auto ones = std::vector<float>(static_cast<std::size_t>(batch) * 3, 1.f);
        tj->backward_with_external_grad("out", bj->from_vector(ones, {batch, 3}));
        tp->backward_with_external_grad("out", bp->from_vector(ones, {batch, 3}));
        auto close = [&](const auto& a, const auto& c) {
            const auto va = bj->to_vector(a), vc = bp->to_vector(c);
            REQUIRE(va.size() == vc.size());
            for (std::size_t i = 0; i < va.size(); ++i) CHECK(std::abs(va[i] - vc[i]) <= 1e-5f + 1e-5f * std::abs(vc[i]));
        };
        close(*oj, *op);
        for (const char* p : {"W", "b", "W2", "b2", "W3", "b3"}) close(*tj->tensor(p).grad, *tp->tensor(p).grad);
    }
}
}  // namespace

TEST_CASE("epilogue / scratch chains track the plain tape, also when the batch size changes", "[inplace][epilogue][jit]") {
    for (auto clip : {GradClip{}, GradClip::off()}) {
        epilogue_chain_tracks_plain_tape<StdBackend>("std", clip);
        epilogue_chain_tracks_plain_tape<NumCppBackend>("numcpp", clip);
#ifdef MINI_WITH_TORCH
        epilogue_chain_tracks_plain_tape<TorchBackend>("torch", clip);
#endif
    }
}

namespace {
// ReLU / LeakyReLU / Square / Exp / SiLU: single-pass kernels (forward into a persistent buffer, fused clipped gradient accumulation) vs the composite formulas.
template <class Bk>
void unary_kernels_track_plain_tape(const char* name, const GradClip& clip) {
    INFO("backend " << name << ", clip " << clip.contribution);
    auto build = [&](std::shared_ptr<Bk>& bk, bool jit) {
        bk = std::make_shared<Bk>();
        TapeBuilder<T<Bk>> bd(bk);
        bd.set_grad_clip(clip);
        bd.register_input("X", Shape{"B", 4});
        bd.register_parameter("W", make(*bk, {4, 6}, 51), {.requires_grad = true});
        bd.register_parameter("b", make(*bk, {1, 6}, 52), {.requires_grad = true});
        bd.add_operation("Linear", "z", {"X", "W", "b"});
        bd.add_operation("ReLU", "u1", {"z"}).add_operation("LeakyReLU", "u2", {"z"}, {.params = {{"alpha", 0.2}}}).add_operation("Square", "u3", {"z"})
            .add_operation("Exp", "u4", {"z"}).add_operation("SiLU", "u5", {"z"});
        // "z" has five consumers: first gradient contribution overwrites the stale buffer, the others accumulate
        bd.add_operation("CellWiseSum", "s1", {"u1", "u2", "u3"}).add_operation("CellWiseSum", "s2", {"u4", "u5"}).add_operation("HadamardProduct", "out", {"s1", "s2"});
        return bd.build(jit);
    };
    std::shared_ptr<Bk> bj, bp;
    auto tj = build(bj, true);
    auto tp = build(bp, false);
    tj->set_verbose(false);
    tp->set_verbose(false);
    for (int step = 0; step < 4; ++step) {
        const int batch = step == 2 ? 5 : 8;
        const auto xj = make(*bj, {batch, 4}, 60 + step), xp = make(*bp, {batch, 4}, 60 + step);
        const auto oj = tj->transform({{"X", xj}}).at("out");
        const auto op = tp->transform({{"X", xp}}).at("out");
        const auto ones = std::vector<float>(static_cast<std::size_t>(batch) * 6, 1.f);
        tj->backward_with_external_grad("out", bj->from_vector(ones, {batch, 6}));
        tp->backward_with_external_grad("out", bp->from_vector(ones, {batch, 6}));
        auto close = [&](const auto& a, const auto& c, const char* what) {
            INFO(what << " step " << step);
            const auto va = bj->to_vector(a), vc = bp->to_vector(c);
            REQUIRE(va.size() == vc.size());
            for (std::size_t i = 0; i < va.size(); ++i) CHECK(std::abs(va[i] - vc[i]) <= 1e-5f + 1e-5f * std::abs(vc[i]));
        };
        close(oj, op, "out");
        for (const char* p : {"W", "b"}) close(*tj->tensor(p).grad, *tp->tensor(p).grad, p);
    }
}
}  // namespace

TEST_CASE("single-pass unary kernels (ReLU, LeakyReLU, Square, Exp, SiLU) track the composite tape", "[inplace][unary][jit]") {
    for (auto clip : {GradClip{}, GradClip::off()}) {
        unary_kernels_track_plain_tape<StdBackend>("std", clip);
        unary_kernels_track_plain_tape<NumCppBackend>("numcpp", clip);
#ifdef MINI_WITH_TORCH
        unary_kernels_track_plain_tape<TorchBackend>("torch", clip);
#endif
    }
}

namespace {
// CellWiseSum(x, Hadamard tree) -> one SumProd operator (clipping off): forward and gradients equal the plain tape; x may also be a factor of the product.
template <class Bk>
void sum_prod_tracks_plain_tape(const char* name, const GradClip& clip, bool expect_fused) {
    INFO("backend " << name << ", clip " << clip.contribution);
    auto build_full = [&](std::shared_ptr<Bk>& bk, bool jit) {
        bk = std::make_shared<Bk>();
        TapeBuilder<T<Bk>> bd(bk);
        bd.set_grad_clip(clip);
        bd.register_input("X", Shape{"B", 4});
        bd.register_parameter("W", make(*bk, {4, 6}, 71), {.requires_grad = true});
        bd.register_parameter("b", make(*bk, {1, 6}, 72), {.requires_grad = true});
        bd.register_parameter("W2", make(*bk, {6, 3}, 73), {.requires_grad = true});
        bd.register_parameter("b2", make(*bk, {1, 3}, 74), {.requires_grad = true});
        bd.add_operation("Linear", "z", {"X", "W", "b"}).add_operation("Sigmoid", "s", {"z"}).add_operation("Tanh", "t", {"z"})
            .add_operation("HadamardProduct", "h1", {"s", "t"}).add_operation("HadamardProduct", "h2", {"h1", "z"})
            .add_operation("CellWiseSum", "y1", {"z", "h2"}).add_operation("Linear", "w", {"y1", "W2", "b2"});
        return bd.build(jit);
    };
    std::shared_ptr<Bk> bj, bp;
    auto tj = build_full(bj, true);
    auto tp = build_full(bp, false);
    tj->set_verbose(false);
    tp->set_verbose(false);
    bool saw = false;
    for (const auto& l : tj->jit_report()) saw = saw || l.find("SumProd") != std::string::npos;
    CHECK(saw == expect_fused);
    for (int step = 0; step < 3; ++step) {
        const int batch = step == 1 ? 5 : 8;
        const auto xj = make(*bj, {batch, 4}, 80 + step), xp = make(*bp, {batch, 4}, 80 + step);
        const auto oj = tj->transform({{"X", xj}}).at("w");
        const auto op = tp->transform({{"X", xp}}).at("w");
        const auto ones = std::vector<float>(static_cast<std::size_t>(batch) * 3, 1.f);
        tj->backward_with_external_grad("w", bj->from_vector(ones, {batch, 3}));
        tp->backward_with_external_grad("w", bp->from_vector(ones, {batch, 3}));
        auto close = [&](const auto& a, const auto& c) {
            const auto va = bj->to_vector(a), vc = bp->to_vector(c);
            REQUIRE(va.size() == vc.size());
            for (std::size_t i = 0; i < va.size(); ++i) CHECK(std::abs(va[i] - vc[i]) <= 1e-5f + 1e-5f * std::abs(vc[i]));
        };
        close(oj, op);
        for (const char* p : {"W", "b", "W2", "b2"}) close(*tj->tensor(p).grad, *tp->tensor(p).grad);
    }
}
}  // namespace

TEST_CASE("Sum(x, Hadamard tree) fuses into one SumProd operator and tracks the plain tape", "[inplace][merge][jit][sumprod]") {
    sum_prod_tracks_plain_tape<StdBackend>("std", GradClip::off(), true);
    sum_prod_tracks_plain_tape<NumCppBackend>("numcpp", GradClip::off(), true);
    sum_prod_tracks_plain_tape<StdBackend>("std", GradClip{}, false);   // clipping on: not fused, still equal
    sum_prod_tracks_plain_tape<NumCppBackend>("numcpp", GradClip{}, false);
#ifdef MINI_WITH_TORCH
    sum_prod_tracks_plain_tape<TorchBackend>("torch", GradClip::off(), true);
#endif
}

// ---- zero-copy handles: wrapping caller memory, sharing on copy, copy on write ----
namespace {
template <class Bk>
void zero_copy_semantics() {
    Bk bk;
    using A = typename Bk::tensor_type;
    std::vector<float> mem(6 * 4);
    for (std::size_t i = 0; i < mem.size(); ++i) mem[i] = 0.25f * static_cast<float>(i) - 1.f;
    const std::vector<float> orig = mem;
    auto keep = std::make_shared<int>(0);

    A x = bk.from_buffer(mem.data(), {6, 4}, keep);
    REQUIRE(keep.use_count() == 2);                 // the wrapped array keeps the owner alive
    REQUIRE(bk.to_vector(x) == orig);

    if constexpr (!std::is_same_v<Bk, StdBackend> && !std::is_same_v<Bk, NumCppBackend>) {
        return;  // torch shares the memory by contract (no copy on write); the checks below are for the COW backends
    } else {
        // 1. the handle really views the caller's bytes (no copy happened)
        const A& cx = x;
        const float* p = nullptr;
        if constexpr (std::is_same_v<Bk, StdBackend>) p = cx.values().data(); else p = cx.data();
        REQUIRE(p == mem.data());

        // 2. copying a tensor / reshaping shares the storage
        A y = x;
        const float* py = nullptr;
        if constexpr (std::is_same_v<Bk, StdBackend>) py = std::as_const(y).values().data(); else py = std::as_const(y).data();
        REQUIRE(py == mem.data());
        A r = bk.reshape(x, {4, 6});
        const float* pr = nullptr;
        if constexpr (std::is_same_v<Bk, StdBackend>) pr = std::as_const(r).values().data(); else pr = std::as_const(r).data();
        REQUIRE(pr == mem.data());

        // 3. a write through any handle copies first: the caller's array and the other handles stay untouched
        A ones = bk.ones_like(x);
        bk.add_(y, ones);
        REQUIRE(mem == orig);
        REQUIRE(bk.to_vector(x) == orig);
        REQUIRE(bk.to_vector(r) == orig);
        const auto yv = bk.to_vector(y);
        for (std::size_t i = 0; i < orig.size(); ++i) REQUIRE(yv[i] == orig[i] + 1.f);

        // 4. kernels that overwrite their output never write into a view
        A z = bk.from_buffer(mem.data(), {6, 4}, keep);
        bk.fill_zero_(z);
        REQUIRE(mem == orig);
        REQUIRE(bk.sum_all(z) == 0.0);
    }
}
}  // namespace

TEST_CASE("zero-copy handles: wrap caller memory, share on copy, copy on write", "[inplace][zerocopy]") {
    zero_copy_semantics<StdBackend>();
    zero_copy_semantics<NumCppBackend>();
#ifdef MINI_WITH_TORCH
    zero_copy_semantics<TorchBackend>();
#endif
}
