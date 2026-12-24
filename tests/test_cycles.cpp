// test_cycles.cpp - graphs with cycles: a declared state fed back from a producer (graph_state.hpp). Fixed point: forward iterates to convergence, backward solves the adjoint system;
// recurrence: T steps, BPTT. Checked against central finite differences and against the same recurrence written out as an acyclic graph.
#include "jit_harness.hpp"
#include <random>
#include <fstream>
#include <filesystem>
#include <catch2/matchers/catch_matchers_string.hpp>

namespace {
constexpr std::int64_t B = 3, K = 4, N = 5;
struct Net { std::vector<float> W, U, X; };
Net make_net(double wscale) {
    Net n; NumpyLegacyRandn r; r.seed(11);
    n.W = randn(r, N * N, wscale); n.U = randn(r, K * N, 0.5); n.X = randn(r, B * K, 1.0);
    return n;
}
struct Out { double loss = 0; std::vector<float> gW, gU, gP, gH, y; int iters = 0; };

// h = tanh(state W + X U), state <- h ; y = h^2 (the sink) ; loss = sum(y)
Out run_cyclic(const Net& n, GraphState<A>::LoopSpec spec, bool wrapped = false, bool jit = false, bool layers = false, std::vector<std::string>* log = nullptr, int delay = -1, bool loop_ip = true, bool* used = nullptr, int fb_steps = -1, float h0 = 0.f, bool h0_grad = false) {
    Builder bd(b); bd.set_grad_clip(GradClip::off());
    bd.register_input("X", Shape{"B", K});
    bd.register_parameter("W", b->from_vector(n.W, {N, N}), {.requires_grad = true}).register_parameter("U", b->from_vector(n.U, {K, N}), {.requires_grad = true});
    bd.declare_state("hs", b->from_vector(std::vector<float>(B * N, h0), {B, N}), h0_grad);
    std::string xin = "X";
    if (wrapped) {   // an acyclic region BEFORE the loop: x2 = tanh((X P1) P2) (fusable), and one AFTER it: y = square(sigmoid(tanh(h)))
        bd.register_parameter("P1", b->from_vector(n.U, {K, N}), {.requires_grad = true}).register_parameter("P2", b->from_vector(n.U, {N, K}), {.requires_grad = true});
        bd.add_operation("EinsteinSum", "q1", {"X", "P1"}, {.params = {{"equation", "bk,kj->bj"}}})
          .add_operation("EinsteinSum", "q2", {"q1", "P2"}, {.params = {{"equation", "bj,jk->bk"}}})
          .add_operation("Tanh", "x2", {"q2"});
        xin = "x2";
    }
    bd.add_operation("EinsteinSum", "a", {"hs", "W"}, {.params = {{"equation", "bi,ij->bj"}}})
      .add_operation("EinsteinSum", "u", {xin, "U"}, {.params = {{"equation", "bk,kj->bj"}}})
      .add_operation("CellWiseSum", "s", {"a", "u"})
      .add_operation("Tanh", "h", {"s"});
    if (wrapped) bd.add_operation("Tanh", "t1", {"h"}).add_operation("Sigmoid", "t2", {"t1"}).add_operation("Square", "y", {"t2"});
    else bd.add_operation("Square", "y", {"h"});
    bd.feedback("hs", "h", Builder::FeedbackOptions{delay, fb_steps}).set_loop(spec);
    auto tape = bd.build(jit); tape->set_verbose(false); tape->set_layer_parallel(layers); tape->set_loop_inplace(loop_ip);
    if (log) *log = tape->jit_report();
    const A x = b->from_vector(n.X, {B, K});
    auto outs = tape->transform({{"X", x}});
    Out o; o.y = b->to_vector(outs.at("y")); for (float v : o.y) o.loss += v; o.iters = tape->last_iterations(); if (used) *used = tape->loop_used_inplace();
    std::map<std::string, A> ext; ext.emplace("y", b->from_vector(std::vector<float>(o.y.size(), 1.f), b->shape(outs.at("y"))));
    tape->backward_with_multiple_external_grads(ext);
    o.gW = b->to_vector(tape->tensor("W").grad); o.gU = b->to_vector(tape->tensor("U").grad);
    if (wrapped) o.gP = b->to_vector(tape->tensor("P1").grad);
    if (h0_grad) o.gH = b->to_vector(tape->state_grad("hs"));
    return o;
}
// the recurrence of `steps` steps written as an acyclic graph (the reference of BPTT)
Out run_unrolled(const Net& n, int steps, int d = 1, float h0 = 0.f, bool h0_grad = false) {
    Builder bd(b); bd.set_grad_clip(GradClip::off());
    bd.register_input("X", Shape{"B", K});
    bd.register_parameter("W", b->from_vector(n.W, {N, N}), {.requires_grad = true}).register_parameter("U", b->from_vector(n.U, {K, N}), {.requires_grad = true});
    bd.register_parameter("H0", b->from_vector(std::vector<float>(B * N, h0), {B, N}), {.requires_grad = h0_grad});
    for (int t = 0; t < steps; ++t) {
        const std::string prev = t >= d ? "h" + std::to_string(t - d) : "H0";
        const std::string a = "a" + std::to_string(t), u = "u" + std::to_string(t), s = "s" + std::to_string(t), h = "h" + std::to_string(t);
        bd.add_operation("EinsteinSum", a, {prev, "W"}, {.params = {{"equation", "bi,ij->bj"}}})
          .add_operation("EinsteinSum", u, {"X", "U"}, {.params = {{"equation", "bk,kj->bj"}}})
          .add_operation("CellWiseSum", s, {a, u}).add_operation("Tanh", h, {s});
    }
    bd.add_operation("Square", "y", {"h" + std::to_string(steps - 1)});
    auto tape = bd.build(false); tape->set_verbose(false);
    const A x = b->from_vector(n.X, {B, K});
    auto outs = tape->transform({{"X", x}});
    Out o; o.y = b->to_vector(outs.at("y")); for (float v : o.y) o.loss += v;
    std::map<std::string, A> ext; ext.emplace("y", b->from_vector(std::vector<float>(o.y.size(), 1.f), b->shape(outs.at("y"))));
    tape->backward_with_multiple_external_grads(ext);
    o.gW = b->to_vector(tape->tensor("W").grad); o.gU = b->to_vector(tape->tensor("U").grad);
    if (h0_grad) o.gH = b->to_vector(tape->tensor("H0").grad);
    return o;
}
double max_rel(const std::vector<float>& a, const std::vector<float>& c) {
    REQUIRE(a.size() == c.size()); double m = 0, s = 1e-6;
    for (std::size_t i = 0; i < a.size(); ++i) { m = std::max(m, std::abs(static_cast<double>(a[i]) - c[i])); s = std::max(s, std::abs(static_cast<double>(c[i]))); }
    return m / s;
}
GraphState<A>::LoopSpec recurrence(int T) { GraphState<A>::LoopSpec s; s.mode = GraphState<A>::LoopMode::Recurrence; s.steps = T; return s; }
GraphState<A>::LoopSpec fixed_point() { GraphState<A>::LoopSpec s; s.mode = GraphState<A>::LoopMode::FixedPoint; s.tol = 1e-7; s.max_iter = 500; return s; }
}  // namespace

TEST_CASE("cycles: recurrence (BPTT) equals the same recurrence written as an acyclic graph", "[cycles][bptt]") {
    const Net n = make_net(0.4);
    for (int T : {1, 2, 5}) {
        INFO("T=" << T);
        const Out c = run_cyclic(n, recurrence(T)), u = run_unrolled(n, T);
        CHECK(max_rel(c.y, u.y) < 1e-5); CHECK(max_rel(c.gW, u.gW) < 1e-4); CHECK(max_rel(c.gU, u.gU) < 1e-4);
        CHECK(c.iters == T);
    }
}

TEST_CASE("cycles: fixed point forward converges to the limit of the recurrence, backward is the implicit gradient", "[cycles][fixedpoint]") {
    const Net n = make_net(0.3);   // ||W|| small and tanh' <= 1: a contraction
    const Out f = run_cyclic(n, fixed_point()), long_run = run_unrolled(n, 80);
    CHECK(f.iters < 200); CHECK(f.iters > 3);
    double gmax = 0; for (float v : f.gW) gmax = std::max(gmax, std::abs(static_cast<double>(v)));
    CHECK(gmax > 0.05);   // the gradient is not trivially zero
    std::printf("fixed point: %d iterations, max|gW| = %.4f\n", f.iters, gmax);
    CHECK(max_rel(f.y, long_run.y) < 1e-4);
    CHECK(max_rel(f.gW, long_run.gW) < 1e-3);   // the unrolled gradient converges to the implicit one
    CHECK(max_rel(f.gU, long_run.gU) < 1e-3);
    // central finite differences on W (the loss is sum(y) at the fixed point)
    std::vector<std::size_t> probe = {0, 7, 13, 24};
    for (std::size_t i : probe) {
        Net p = n, m = n; const float eps = 2e-2f; p.W[i] += eps; m.W[i] -= eps;
        const double fd = (run_cyclic(p, fixed_point()).loss - run_cyclic(m, fixed_point()).loss) / (2.0 * eps);
        INFO("W[" << i << "] fd " << fd << " adjoint " << f.gW[i]);
        CHECK(std::abs(fd - f.gW[i]) <= 3e-2 * gmax);
    }
}

TEST_CASE("cycles: a fixed point that does not converge within max_iter is reported, not returned silently", "[cycles]") {
    const Net n = make_net(0.3);
    auto s = fixed_point(); s.max_iter = 2;   // too few iterations for the tolerance
    CHECK_THROWS_AS(run_cyclic(n, s), std::runtime_error);
    s.throw_if_not_converged = false;
    CHECK_NOTHROW(run_cyclic(n, s));   // the caller may accept the last iterate
}

TEST_CASE("cycles: the optimisations run in the acyclic regions around a loop (JIT, in-place, layers) and change nothing", "[cycles][jit]") {
    const Net n = make_net(0.3);
    for (bool recurrent : {true, false}) {
        INFO(std::string(recurrent ? "recurrence" : "fixed point"));
        const auto spec = recurrent ? recurrence(4) : fixed_point();
        const Out plain = run_cyclic(n, spec, true, false, false);
        std::vector<std::string> log;
        const Out fused = run_cyclic(n, spec, true, true, false, &log);
        const Out par = run_cyclic(n, spec, true, true, true);
        bool fused_before = false, fused_after = false, touched_loop = false;
        for (const auto& l : log) {
            if (l.find("x2") != std::string::npos || l.find("q2") != std::string::npos) fused_before = true;
            if (l.find("t2") != std::string::npos || l.find("t1") != std::string::npos) fused_after = true;
            if (l.find("<- a") != std::string::npos || l.find("<- s") != std::string::npos || l.find("<- h") != std::string::npos || l.find("<- u") != std::string::npos) touched_loop = true;
        }
        CHECK(fused_before); CHECK(fused_after); CHECK_FALSE(touched_loop);   // the loop body is left as it is
        CHECK(b->inplace());       // the in-place mode was on for the acyclic regions ...
        for (const Out* o : {&fused, &par}) {
            CHECK(max_rel(o->y, plain.y) < 1e-5); CHECK(max_rel(o->gW, plain.gW) < 1e-4);
            CHECK(max_rel(o->gU, plain.gU) < 1e-4); CHECK(max_rel(o->gP, plain.gP) < 1e-4);
        }
        // the loop body itself in-place (the default under JIT) and on the value-semantic reference path: same results; layers on as well
        bool used_on = false, used_off = true;
        const Out ip_on = run_cyclic(n, spec, true, true, true, nullptr, -1, true, &used_on);
        const Out ip_off = run_cyclic(n, spec, true, true, true, nullptr, -1, false, &used_off);
        CHECK(used_on); CHECK_FALSE(used_off);
        for (const Out* o : {&ip_on, &ip_off}) {
            CHECK(max_rel(o->y, plain.y) < 1e-5); CHECK(max_rel(o->gW, plain.gW) < 1e-4);
            CHECK(max_rel(o->gU, plain.gU) < 1e-4); CHECK(max_rel(o->gP, plain.gP) < 1e-4);
        }
        b->set_inplace(false);     // the backend is shared by the tests
    }
}

// Sparse inputs: X (B x K) and a mask M (B x N) arrive as COO. y = h * M, so the gradient of the loop output h is confined to M's cells (a Coo gradient delivered to a node of the loop); the loop
// body reads X through an einsum (a sparse operand). The result must equal the run in which the same values are passed dense.
struct SparseOut { Out o; std::uint64_t sparse_fwd = 0, sparse_bwd = 0; std::vector<float> gM; };
SparseOut run_sparse(const Net& n, GraphState<A>::LoopSpec spec, bool sparse, bool jit) {
    std::mt19937 g(5); std::uniform_real_distribution<float> u(0.f, 1.f), w(-1.f, 1.f);
    auto make = [&](std::size_t rows, std::size_t cols, double dens, std::vector<float>& dense) {
        std::vector<std::uint64_t> keys; std::vector<float> vals; dense.assign(rows * cols, 0.f);
        for (std::size_t i = 0; i < rows * cols; ++i) if (u(g) < dens) { dense[i] = w(g); keys.push_back(i); vals.push_back(dense[i]); }
        return std::make_shared<coo::Coo>(coo::Coo::from_sorted_unique(coo::Dims{static_cast<std::int64_t>(rows), static_cast<std::int64_t>(cols)}, keys, vals));
    };
    std::vector<float> xd, md; auto xc = make(B, K, 0.3, xd); auto mc = make(B, N, 0.4, md);
    Builder bd(b); bd.set_grad_clip(GradClip::off());
    bd.register_input("X", Shape{B, K}); bd.register_input("M", Shape{B, N});
    bd.register_parameter("W", b->from_vector(n.W, {N, N}), {.requires_grad = true}).register_parameter("U", b->from_vector(n.U, {K, N}), {.requires_grad = true});
    bd.declare_state("hs", b->from_vector(std::vector<float>(B * N, 0.f), {B, N}));
    bd.add_operation("EinsteinSum", "a", {"hs", "W"}, {.params = {{"equation", "bi,ij->bj"}}})
      .add_operation("EinsteinSum", "u", {"X", "U"}, {.params = {{"equation", "bk,kj->bj"}}})
      .add_operation("CellWiseSum", "s", {"a", "u"}).add_operation("ReLU", "h", {"s"})
      .add_operation("HadamardProduct", "y", {"h", "M"});
    bd.feedback("hs", "h").set_loop(spec);
    auto t = bd.build(jit); t->set_verbose(false);
    layout_stats().reset();
    if (sparse) t->forward({}, {{"X", xc}, {"M", mc}}); else t->forward({{"X", b->from_vector(xd, {B, K})}, {"M", b->from_vector(md, {B, N})}});
    SparseOut r; r.o.y = b->to_vector(t->tensor("y").value_of_data()); for (float v : r.o.y) r.o.loss += v;
    t->backward_with_external_grad("y", b->from_vector(std::vector<float>(B * N, 1.f), {B, N}));
    r.o.gW = b->to_vector(t->tensor("W").grad); r.o.gU = b->to_vector(t->tensor("U").grad);
    r.sparse_fwd = layout_stats().sparse_fwd.load(); r.sparse_bwd = layout_stats().sparse_bwd.load();
    b->set_inplace(false);
    return r;
}

TEST_CASE("cycles: sparse inputs and Coo gradients inside the loop equal the dense execution", "[cycles][sparse]") {
    const Net n = make_net(0.3);
    for (bool jit : {false, true})
        for (bool recurrent : {true, false}) {
            INFO(std::string(recurrent ? "recurrence" : "fixed point") + (jit ? " jit" : ""));
            const auto spec = recurrent ? recurrence(3) : fixed_point();
            const SparseOut dense = run_sparse(n, spec, false, jit), sp = run_sparse(n, spec, true, jit);
            CHECK(max_rel(sp.o.y, dense.o.y) < 1e-5); CHECK(max_rel(sp.o.gW, dense.o.gW) < 1e-4); CHECK(max_rel(sp.o.gU, dense.o.gU) < 1e-4);
            CHECK(dense.sparse_fwd + dense.sparse_bwd == 0);
            std::printf("  %s%s: sparse fwd %llu bwd %llu\n", recurrent ? "recurrence" : "fixed point", jit ? " jit" : "", (unsigned long long)sp.sparse_fwd, (unsigned long long)sp.sparse_bwd);
        }
}

TEST_CASE("cycles: every node has a group id and its place in the group's topological order", "[cycles][graph]") {
    Builder bd(b);
    bd.register_input("X", Shape{B, N}); bd.declare_state("st", b->from_vector(std::vector<float>(B * N, 0.f), {B, N}));
    bd.add_operation("Tanh", "pre", {"X"}).add_operation("CellWiseSum", "s", {"st", "pre"}).add_operation("Tanh", "h", {"s"}).add_operation("Sigmoid", "post", {"h"});
    bd.feedback("st", "h");
    auto t = bd.build(false);
    const auto& G = bd.graph();
    auto id = [&](const char* nm) { return G.node_by_name.at(nm); };
    // the loop {s, h} is one group, in the order of one iteration; pre comes before it, post after it
    CHECK(G.group_of(id("s")) == G.group_of(id("h")));
    CHECK(G.order_in_group(id("s")) < G.order_in_group(id("h")));
    CHECK(G.group_of(id("pre")) < G.group_of(id("s")));
    CHECK(G.group_of(id("post")) > G.group_of(id("h")));
    CHECK(G.group_of(id("pre")) != G.group_of(id("post")));
    // the numbering of the groups is a topological order of the condensation: no arc goes to a lower group
    for (Digraph::ArcIt a(G.graph); a != lemon::INVALID; ++a) if (!G.feedback_arc[a]) CHECK(G.group_of(G.graph.source(a)) <= G.group_of(G.graph.target(a)));
}

TEST_CASE("cycles: the mode follows the arc's delay; no delay keeps the mode of set_loop; a mixed component is rejected", "[cycles][delay]") {
    const Net n = make_net(0.3);
    // an arc with delay 1 inside a loop whose settings say FixedPoint is a recurrence of `steps` steps, and the other way round
    const Out a = run_cyclic(n, [] { auto s = recurrence(4); s.mode = GraphState<A>::LoopMode::FixedPoint; return s; }(), false, false, false, nullptr, 1);
    const Out a0 = run_cyclic(n, recurrence(4));
    CHECK(max_rel(a.y, a0.y) < 1e-6); CHECK(max_rel(a.gW, a0.gW) < 1e-6); CHECK(a.iters == 4);
    auto tight = recurrence(4); tight.tol = 1e-7; tight.max_iter = 500;
    const Out f = run_cyclic(n, tight, false, false, false, nullptr, 0);   // delay 0: a fixed point although the settings say recurrence
    const Out f0 = run_cyclic(n, fixed_point());
    CHECK(max_rel(f.y, f0.y) < 1e-6); CHECK(max_rel(f.gW, f0.gW) < 1e-6);
    // two states of ONE component with different delays
    Builder bd(b);
    bd.register_input("X", Shape{B, N}); bd.register_parameter("W", b->from_vector(n.W, {N, N}), {.requires_grad = true});
    bd.declare_state("s1", b->from_vector(std::vector<float>(B * N, 0.f), {B, N})).declare_state("s2", b->from_vector(std::vector<float>(B * N, 0.f), {B, N}));
    bd.add_operation("EinsteinSum", "a", {"s1", "W"}, {.params = {{"equation", "bi,ij->bj"}}}).add_operation("Tanh", "c", {"s2"}).add_operation("CellWiseSum", "s", {"a", "c"}).add_operation("Tanh", "h", {"s"});
    bd.feedback("s1", "h", 1).feedback("s2", "h", 0);
    CHECK_THROWS_AS(bd.build(false), std::invalid_argument);
}

// Sequence input: step t reads slice t of Xs [T,B,K]; the output h of every step is recorded and receives a gradient per step.
struct SeqOut { std::vector<float> h, gW, gU, gX; };
SeqOut run_sequence(const Net& n, int T, const std::vector<float>& xs, bool jit = false, bool grad_x = false) {
    Builder bd(b); bd.set_grad_clip(GradClip::off());
    bd.declare_sequence("Xs", Shape{B, K}, grad_x);
    bd.register_parameter("W", b->from_vector(n.W, {N, N}), {.requires_grad = true}).register_parameter("U", b->from_vector(n.U, {K, N}), {.requires_grad = true});
    bd.declare_state("hs", b->from_vector(std::vector<float>(B * N, 0.f), {B, N}));
    bd.add_operation("EinsteinSum", "a", {"hs", "W"}, {.params = {{"equation", "bi,ij->bj"}}}).add_operation("EinsteinSum", "u", {"Xs", "U"}, {.params = {{"equation", "bk,kj->bj"}}})
      .add_operation("CellWiseSum", "s", {"a", "u"}).add_operation("Tanh", "h", {"s"}).add_operation("Square", "y", {"h"});
    auto spec = recurrence(0); bd.feedback("hs", "h").set_loop(spec).record_sequence("h");   // steps from the sequence
    auto t = bd.build(jit); t->set_verbose(false);
    t->transform({{"Xs", b->from_vector(xs, {T, B, K})}});
    SeqOut o; o.h = b->to_vector(t->sequence("h"));
    CHECK(t->last_iterations() == T);
    t->backward_with_sequence_grads({{"h", b->from_vector(std::vector<float>(static_cast<std::size_t>(T * B * N), 1.f), {T, B, N})}});
    o.gW = b->to_vector(t->tensor("W").grad); o.gU = b->to_vector(t->tensor("U").grad);
    if (grad_x) o.gX = b->to_vector(t->sequence_grad("Xs"));
    if (jit) { CHECK(t->loop_used_inplace()); b->set_inplace(false); }
    return o;
}
SeqOut run_sequence_unrolled(const Net& n, int T, const std::vector<float>& xs, bool grad_x = false) {
    Builder bd(b); bd.set_grad_clip(GradClip::off());
    for (int t = 0; t < T; ++t) {
        if (grad_x) bd.register_parameter("X" + std::to_string(t), b->from_vector(std::vector<float>(xs.begin() + t * B * K, xs.begin() + (t + 1) * B * K), {B, K}), {.requires_grad = true});
        else bd.register_input("X" + std::to_string(t), Shape{B, K});
    }
    bd.register_parameter("W", b->from_vector(n.W, {N, N}), {.requires_grad = true}).register_parameter("U", b->from_vector(n.U, {K, N}), {.requires_grad = true});
    bd.register_parameter("H0", b->from_vector(std::vector<float>(B * N, 0.f), {B, N}), {.requires_grad = false});
    std::string prev = "H0";
    for (int t = 0; t < T; ++t) {
        const std::string i = std::to_string(t);
        bd.add_operation("EinsteinSum", "a" + i, {prev, "W"}, {.params = {{"equation", "bi,ij->bj"}}}).add_operation("EinsteinSum", "u" + i, {"X" + i, "U"}, {.params = {{"equation", "bk,kj->bj"}}})
          .add_operation("CellWiseSum", "s" + i, {"a" + i, "u" + i}).add_operation("Tanh", "h" + i, {"s" + i});
        prev = "h" + i;
    }
    auto t = bd.build(false); t->set_verbose(false);
    std::map<std::string, A> in; for (int s = 0; s < T; ++s) in.emplace("X" + std::to_string(s), b->from_vector(std::vector<float>(xs.begin() + s * B * K, xs.begin() + (s + 1) * B * K), {B, K}));
    t->transform(in);
    SeqOut o;
    for (int s = 0; s < T; ++s) { const auto v = b->to_vector(t->tensor("h" + std::to_string(s)).value_of_data()); o.h.insert(o.h.end(), v.begin(), v.end()); }
    std::map<std::string, A> ext;
    for (int s = 0; s < T; ++s) ext.emplace("h" + std::to_string(s), b->from_vector(std::vector<float>(B * N, 1.f), {B, N}));
    t->backward_with_multiple_external_grads(ext);
    o.gW = b->to_vector(t->tensor("W").grad); o.gU = b->to_vector(t->tensor("U").grad);
    if (grad_x) for (int s = 0; s < T; ++s) { const auto v = b->to_vector(t->tensor("X" + std::to_string(s)).grad); o.gX.insert(o.gX.end(), v.begin(), v.end()); }
    return o;
}

TEST_CASE("cycles: sequence inputs (step t reads slice t) and per-step outputs equal the unrolled graph", "[cycles][sequence]") {
    const Net n = make_net(0.4);
    for (int T : {1, 3, 6}) {
        INFO("T=" << T);
        NumpyLegacyRandn r; r.seed(21); const auto xs = randn(r, static_cast<std::size_t>(T * B * K), 1.0);
        const SeqOut c = run_sequence(n, T, xs), u = run_sequence_unrolled(n, T, xs);
        CHECK(max_rel(c.h, u.h) < 1e-5); CHECK(max_rel(c.gW, u.gW) < 1e-4); CHECK(max_rel(c.gU, u.gU) < 1e-4);
        const SeqOut j = run_sequence(n, T, xs, true);   // in-place loop body
        CHECK(max_rel(j.h, u.h) < 1e-5); CHECK(max_rel(j.gW, u.gW) < 1e-4); CHECK(max_rel(j.gU, u.gU) < 1e-4);
    }
}

TEST_CASE("cycles: the gradient w.r.t. a sequence input equals the gradient of the unrolled inputs", "[cycles][sequence]") {
    const Net n = make_net(0.4);
    for (int T : {1, 4}) for (bool jit : {false, true}) {
        INFO("T=" << T << (jit ? " jit" : ""));
        NumpyLegacyRandn r; r.seed(31); const auto xs = randn(r, static_cast<std::size_t>(T * B * K), 1.0);
        const SeqOut c = run_sequence(n, T, xs, jit, true), u = run_sequence_unrolled(n, T, xs, true);
        REQUIRE(c.gX.size() == u.gX.size());
        double gmax = 0; for (float v : u.gX) gmax = std::max(gmax, std::abs(static_cast<double>(v)));
        CHECK(gmax > 1e-3);
        CHECK(max_rel(c.gX, u.gX) < 1e-4); CHECK(max_rel(c.gW, u.gW) < 1e-4);
    }
}

TEST_CASE("cycles: delay d reads the producer's output of d steps ago; per-component steps", "[cycles][delay]") {
    const Net n = make_net(0.4);
    for (int d : {2, 3}) {
        INFO("delay " << d);
        const Out c = run_cyclic(n, recurrence(6), false, false, false, nullptr, d), u = run_unrolled(n, 6, d);
        CHECK(max_rel(c.y, u.y) < 1e-5); CHECK(max_rel(c.gW, u.gW) < 1e-4); CHECK(max_rel(c.gU, u.gU) < 1e-4);
        bool used = false;
        const Out j = run_cyclic(n, recurrence(6), false, true, false, nullptr, d, true, &used);   // in-place loop body
        CHECK(used); CHECK(max_rel(j.y, u.y) < 1e-5); CHECK(max_rel(j.gW, u.gW) < 1e-4);
        b->set_inplace(false);
    }
    // the component's own `steps` overrides the global setting
    const Out a = run_cyclic(n, recurrence(1), false, false, false, nullptr, 1, true, nullptr, 5), u5 = run_unrolled(n, 5);
    CHECK(a.iters == 5); CHECK(max_rel(a.y, u5.y) < 1e-5); CHECK(max_rel(a.gW, u5.gW) < 1e-4);
}

TEST_CASE("cycles: a node that depends on a sequence and feeds the loop runs inside the iteration; elsewhere it is rejected", "[cycles][sequence]") {
    auto base = [&](Builder& bd) {
        bd.declare_sequence("Xs", Shape{B, N}); bd.declare_state("st", b->from_vector(std::vector<float>(B * N, 0.f), {B, N}));
        bd.add_operation("Tanh", "pre", {"Xs"}).add_operation("CellWiseSum", "s", {"st", "pre"}).add_operation("Tanh", "h", {"s"});
        bd.feedback("st", "h", 1);
    };
    {   // 'pre' reads the sequence and feeds only the recurrence: it joins the group of the loop, before the cycle's nodes
        Builder bd(b); base(bd); auto t = bd.build(false);
        const auto& G = bd.graph();
        CHECK(G.group_of(G.node_by_name.at("pre")) == G.group_of(G.node_by_name.at("h")));
        CHECK(G.order_in_group(G.node_by_name.at("pre")) < G.order_in_group(G.node_by_name.at("s")));
    }
    {   // a node that reads the sequence and feeds nothing of the loop
        Builder bd(b); base(bd); bd.add_operation("Sigmoid", "junk", {"Xs"});
        CHECK_THROWS_AS(bd.build(false), std::invalid_argument);
    }
    {   // a node of the per-step prefix that is also read outside the loop
        Builder bd(b); base(bd); bd.add_operation("Sigmoid", "also", {"pre"});
        CHECK_THROWS_AS(bd.build(false), std::invalid_argument);
    }
}

// A loop body with two independent branches (one level holds two nodes): h = tanh(hs W1 + hs W2), so the levels are {a1,a2} -> {s} -> {h}.
Out run_branches(const Net& n, bool recurrent, bool jit, bool layers) {
    Builder bd(b); bd.set_grad_clip(GradClip::off());
    bd.register_parameter("W", b->from_vector(n.W, {N, N}), {.requires_grad = true}).register_parameter("U", b->from_vector(n.W, {N, N}), {.requires_grad = true});
    bd.declare_state("hs", b->from_vector(std::vector<float>(B * N, 0.5f), {B, N}));
    bd.add_operation("EinsteinSum", "a1", {"hs", "W"}, {.params = {{"equation", "bi,ij->bj"}}}).add_operation("EinsteinSum", "a2", {"hs", "U"}, {.params = {{"equation", "bi,ij->bj"}}})
      .add_operation("CellWiseSum", "s", {"a1", "a2"}).add_operation("Tanh", "h", {"s"}).add_operation("Square", "y", {"h"});
    bd.feedback("hs", "h").set_loop(recurrent ? recurrence(4) : fixed_point());
    auto t = bd.build(jit); t->set_verbose(false); t->set_layer_parallel(layers);
    auto outs = t->transform({});
    Out o; o.y = b->to_vector(outs.at("y"));
    std::map<std::string, A> ext; ext.emplace("y", b->from_vector(std::vector<float>(o.y.size(), 1.f), b->shape(outs.at("y"))));
    t->backward_with_multiple_external_grads(ext);
    o.gW = b->to_vector(t->tensor("W").grad); o.gU = b->to_vector(t->tensor("U").grad);
    b->set_inplace(false);
    return o;
}
TEST_CASE("cycles: independent nodes of one level of the loop body run concurrently and change nothing", "[cycles][layers]") {
    const Net n = make_net(0.3);
    for (bool recurrent : {true, false}) {
        INFO(std::string(recurrent ? "recurrence" : "fixed point"));
        const Out plain = run_branches(n, recurrent, false, false);
        const Out par = run_branches(n, recurrent, true, true);   // JIT (in-place) + layer parallelism inside the loop
        CHECK(max_rel(par.y, plain.y) < 1e-5); CHECK(max_rel(par.gW, plain.gW) < 1e-4); CHECK(max_rel(par.gU, plain.gU) < 1e-4);
    }
}

TEST_CASE("cycles: a feedback that closes no cycle is rejected; the components and the order", "[cycles][graph]") {
    Builder bd(b);
    bd.register_input("X", Shape{"B", N});
    bd.declare_state("st", b->from_vector(std::vector<float>(B * N, 0.f), {B, N}));
    bd.add_operation("Tanh", "t1", {"st"}).add_operation("Tanh", "t2", {"X"});
    CHECK_THROWS(bd.feedback("st", "t2"));   // t1 (the consumer) does not reach t2
    CHECK_NOTHROW(bd.feedback("st", "t1"));  // self loop: t1 reads st = t1's previous output
    auto tape = bd.build(false);
    CHECK_NOTHROW(bd.build(true));           // the JIT works on the acyclic regions and leaves the loop alone
}

// ---- the YAML description -----------------------------------------------------------------------------------------------------------------------------------------------------------------
namespace {
std::shared_ptr<ModelConfig> yaml_cfg(const std::string& body, const char* name) {
    const std::string path = std::string("out_") + name + ".yaml";
    { std::ofstream f(path); f << "backend: std\nparameters:\n  - {name: W, shape: [5, 5], init: {type: randn, seed: 3, scale: 0.4}}\n  - {name: U, shape: [4, 5], init: {type: randn, seed: 4, scale: 0.5}}\nlosses: []\n" << body; }
    return ModelConfig::from_file(path);
}
const char* kBody = R"(
inputs: [{name: Xs, shape: [B, 4], kind: sequence, requires_grad: true}]
states: [{name: hs, shape: [3, 5]}]
operations:
  - {type: EinsteinSum, name: a, inputs: [hs, W], params: {equation: "bi,ij->bj"}}
  - {type: EinsteinSum, name: u, inputs: [Xs, U], params: {equation: "bk,kj->bj"}}
  - {type: CellWiseSum, name: s, inputs: [a, u]}
  - {type: Tanh, name: h, inputs: [s]}
feedback: [{state: hs, producer: h, delay: 1}]
loop: {mode: Recurrence, steps: 0}
record: [h]
)";
}  // namespace

TEST_CASE("cycles: the YAML description (states, feedback, loop, sequence inputs, record) builds the same graph", "[cycles][config]") {
    const auto cfg = yaml_cfg(kBody, "cyc0");
    REQUIRE(cfg->inputs.size() == 1); CHECK(cfg->inputs[0].kind == InputKind::Sequence); CHECK(cfg->inputs[0].requires_grad);
    REQUIRE(cfg->feedbacks.size() == 1); CHECK(cfg->feedbacks[0].delay == 1);
    REQUIRE(cfg->loop); CHECK(cfg->loop->mode == LoopMode::Recurrence); CHECK(cfg->loop->steps == 0);
    auto bld = std::make_shared<Builder>(b);
    GraphLoader<A> gl(cfg, b, bld);
    auto t = gl.load(); t->set_verbose(false);
    Net n; n.W = b->to_vector(b->muls(b->randn({5, 5}, 3), 0.4)); n.U = b->to_vector(b->muls(b->randn({4, 5}, 4), 0.5));
    const int T = 4;
    NumpyLegacyRandn r; r.seed(41); const auto xs = randn(r, static_cast<std::size_t>(T * B * K), 1.0);
    t->transform({{"Xs", b->from_vector(xs, {T, B, K})}});
    t->backward_with_sequence_grads({{"h", b->from_vector(std::vector<float>(static_cast<std::size_t>(T * B * N), 1.f), {T, B, N})}});
    const SeqOut u = run_sequence_unrolled(n, T, xs, true);
    CHECK(max_rel(b->to_vector(t->sequence("h")), u.h) < 1e-5);
    CHECK(max_rel(b->to_vector(t->tensor("W").grad), u.gW) < 1e-4);
    CHECK(max_rel(b->to_vector(t->sequence_grad("Xs")), u.gX) < 1e-4);
}

TEST_CASE("cycles: the YAML description rejects inconsistent specs at load time", "[cycles][config]") {
    CHECK_THROWS(yaml_cfg("inputs: [{name: X, shape: [B, 4], kind: banana}]\n", "cyc1"));          // unknown kind
    CHECK_THROWS(yaml_cfg("inputs: [{name: X, shape: [B, 4], requires_grad: true}]\n", "cyc2"));   // requires_grad only for sequences
    CHECK_THROWS(yaml_cfg("loop: {mode: Recurrence}\n", "cyc3"));                                  // a loop without feedback
    CHECK_THROWS(yaml_cfg("feedback: [{state: hs, producer: h, delay: -3}]\n", "cyc4"));
    CHECK_THROWS(yaml_cfg("feedback: [{state: hs, producer: h}]\nloop: {mode: sideways}\n", "cyc5"));
    // a state / producer that does not exist is caught by the builder
    auto cfg = yaml_cfg("inputs: [{name: X, shape: [B, 5]}]\nstates: [{name: hs, shape: [3, 5]}]\noperations: [{type: Tanh, name: h, inputs: [X]}]\nfeedback: [{state: nope, producer: h}]\n", "cyc6");
    auto bld = std::make_shared<Builder>(b);
    GraphLoader<A> gl(cfg, b, bld);
    CHECK_THROWS_AS(gl.load(), std::invalid_argument);
}

// ---- the gradient w.r.t. the initial state, warm start, diagnostics, the example files --------------------------------------------------------------------------------------------------
TEST_CASE("cycles: the gradient w.r.t. the initial state equals the gradient of the unrolled start tensor", "[cycles][init]") {
    const Net n = make_net(0.4);
    for (int d : {1, 2}) {
        INFO("delay " << d);
        const Out c = run_cyclic(n, recurrence(5), false, false, false, nullptr, d, true, nullptr, -1, 0.3f, true), u = run_unrolled(n, 5, d, 0.3f, true);
        double gmax = 0; for (float v : u.gH) gmax = std::max(gmax, std::abs(static_cast<double>(v)));
        CHECK(gmax > 1e-3);
        CHECK(max_rel(c.gH, u.gH) < 1e-4); CHECK(max_rel(c.gW, u.gW) < 1e-4);
    }
    const Out f = run_cyclic(n, fixed_point(), false, false, false, nullptr, -1, true, nullptr, -1, 0.3f, true);   // a fixed point does not depend on its start
    for (float v : f.gH) CHECK(v == 0.f);
    bool threw = false; try { run_cyclic(n, recurrence(3), false, false, false, nullptr, -1, true, nullptr, -1, 0.f, false).gH.at(0); } catch (const std::out_of_range&) { threw = true; }
    CHECK(threw);   // no gradient requested: nothing is produced
}

namespace {
// z = z W + x U (linear, W = c I): the iteration contracts at rate |c| exactly
std::unique_ptr<GradientTape<A>> make_linear(double c, GraphState<A>::LoopSpec spec, const Net& n) {
    std::vector<float> w(N * N, 0.f); for (std::int64_t i = 0; i < N; ++i) w[static_cast<std::size_t>(i * N + i)] = static_cast<float>(c);
    Builder bd(b); bd.set_grad_clip(GradClip::off());
    bd.register_input("X", Shape{B, K});
    bd.register_parameter("W", b->from_vector(w, {N, N}), {.requires_grad = true}).register_parameter("U", b->from_vector(n.U, {K, N}), {.requires_grad = true});
    bd.declare_state("zs", b->from_vector(std::vector<float>(B * N, 0.f), {B, N}));
    bd.add_operation("EinsteinSum", "a", {"zs", "W"}, {.params = {{"equation", "bi,ij->bj"}}}).add_operation("EinsteinSum", "u", {"X", "U"}, {.params = {{"equation", "bk,kj->bj"}}})
      .add_operation("CellWiseSum", "s", {"a", "u"}).add_operation("Square", "y", {"s"});
    bd.feedback("zs", "s").set_loop(spec);
    auto t = bd.build(false); t->set_verbose(false); return t;
}
}  // namespace

TEST_CASE("cycles: the report gives the iterations and the estimated contraction rate; a divergence says so", "[cycles][report]") {
    const Net n = make_net(0.3);
    const A x = b->from_vector(n.X, {B, K});
    auto t = make_linear(0.5, fixed_point(), n);
    t->transform({{"X", x}});
    t->backward_with_multiple_external_grads({{"y", b->from_vector(std::vector<float>(B * N, 1.f), {B, N})}});
    const auto rep = t->loop_report();
    REQUIRE(rep.size() == 1);
    CHECK(rep[0].mode == LoopMode::FixedPoint); CHECK(rep[0].converged); CHECK(rep[0].backward_converged);
    CHECK(rep[0].iterations > 5); CHECK(rep[0].backward_iterations > 5);
    CHECK(std::abs(rep[0].rate - 0.5) < 1e-2); CHECK(std::abs(rep[0].backward_rate - 0.5) < 1e-2);
    auto d = make_linear(1.5, [] { auto s = fixed_point(); s.max_iter = 40; return s; }(), n);
    CHECK_THROWS_WITH(d->transform({{"X", x}}), Catch::Matchers::ContainsSubstring("diverge"));
}

TEST_CASE("cycles: warm start begins from the previous solution and gives the same fixed point and gradients", "[cycles][warm]") {
    const Net n = make_net(0.3);
    auto spec = fixed_point(); spec.warm_start = true;
    auto warm = make_linear(0.5, spec, n); auto cold = make_linear(0.5, fixed_point(), n);
    std::vector<float> x1 = n.X, x2 = n.X; for (auto& v : x2) v *= 1.01f;
    auto step = [&](GradientTape<A>& t, const std::vector<float>& x) {
        t.transform({{"X", b->from_vector(x, {B, K})}});
        t.backward_with_multiple_external_grads({{"y", b->from_vector(std::vector<float>(B * N, 1.f), {B, N})}});
    };
    step(*warm, x1); const auto first = warm->loop_report()[0];
    step(*warm, x2); const auto second = warm->loop_report()[0];
    step(*cold, x2); const auto reference = cold->loop_report()[0];
    CHECK_FALSE(first.warm_started); CHECK(second.warm_started);
    CHECK(second.iterations < first.iterations); CHECK(second.backward_iterations < first.backward_iterations);
    CHECK(max_rel(b->to_vector(warm->tensor("y").value_of_data()), b->to_vector(cold->tensor("y").value_of_data())) < 1e-5);
    CHECK(max_rel(b->to_vector(warm->tensor("W").grad), b->to_vector(cold->tensor("W").grad)) < 1e-4);
    CHECK(max_rel(b->to_vector(warm->tensor("U").grad), b->to_vector(cold->tensor("U").grad)) < 1e-4);
    warm->reset_warm_start(); step(*warm, x2);
    CHECK_FALSE(warm->loop_report()[0].warm_started); CHECK(warm->loop_report()[0].iterations == reference.iterations);
}

TEST_CASE("cycles: the example files under config/ load and run", "[cycles][config]") {
    const auto dir = std::filesystem::path(__FILE__).parent_path().parent_path() / "config";
    {
        auto bld = std::make_shared<Builder>(b);
        GraphLoader<A> gl(ModelConfig::from_file((dir / "recurrence.yaml").string()), b, bld);
        auto t = gl.load(); t->set_verbose(false);
        NumpyLegacyRandn r; r.seed(51); const auto xs = randn(r, static_cast<std::size_t>(5 * B * K), 1.0);
        t->transform({{"Xs", b->from_vector(xs, {5, B, K})}});
        CHECK(b->shape(t->sequence("h")) == IntShape{5, B, N});
        t->backward_with_sequence_grads({{"h", b->from_vector(std::vector<float>(static_cast<std::size_t>(5 * B * N), 1.f), {5, B, N})}});
        CHECK(b->shape(t->state_grad("hs")) == IntShape{B, N});
    }
    {
        auto bld = std::make_shared<Builder>(b);
        GraphLoader<A> gl(ModelConfig::from_file((dir / "fixed_point.yaml").string()), b, bld);
        auto t = gl.load(); t->set_verbose(false);
        const Net n = make_net(0.3);
        t->transform({{"X", b->from_vector(n.X, {B, K})}});
        t->backward_with_multiple_external_grads({{"y", b->from_vector(std::vector<float>(B * N, 1.f), {B, N})}});
        const auto rep = t->loop_report();
        REQUIRE(rep.size() == 1); CHECK(rep[0].converged); CHECK(rep[0].rate < 1.0);
    }
}
