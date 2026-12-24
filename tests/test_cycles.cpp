// test_cycles.cpp - graphs with cycles: a declared state fed back from a producer (graph_state.hpp). Fixed point: forward iterates to convergence, backward solves the adjoint system;
// recurrence: T steps, BPTT. Checked against central finite differences and against the same recurrence written out as an acyclic graph.
#include "jit_harness.hpp"
#include <random>

namespace {
constexpr std::int64_t B = 3, K = 4, N = 5;
struct Net { std::vector<float> W, U, X; };
Net make_net(double wscale) {
    Net n; NumpyLegacyRandn r; r.seed(11);
    n.W = randn(r, N * N, wscale); n.U = randn(r, K * N, 0.5); n.X = randn(r, B * K, 1.0);
    return n;
}
struct Out { double loss = 0; std::vector<float> gW, gU, y; int iters = 0; };

// h = tanh(state W + X U), state <- h ; y = h^2 (the sink) ; loss = sum(y)
Out run_cyclic(const Net& n, GraphState<A>::LoopSpec spec) {
    Builder bd(b); bd.set_grad_clip(GradClip::off());
    bd.register_input("X", Shape{"B", K});
    bd.register_parameter("W", b->from_vector(n.W, {N, N}), {.requires_grad = true}).register_parameter("U", b->from_vector(n.U, {K, N}), {.requires_grad = true});
    bd.declare_state("hs", b->from_vector(std::vector<float>(B * N, 0.f), {B, N}));
    bd.add_operation("EinsteinSum", "a", {"hs", "W"}, {.params = {{"equation", "bi,ij->bj"}}})
      .add_operation("EinsteinSum", "u", {"X", "U"}, {.params = {{"equation", "bk,kj->bj"}}})
      .add_operation("CellWiseSum", "s", {"a", "u"})
      .add_operation("Tanh", "h", {"s"})
      .add_operation("Square", "y", {"h"});
    bd.feedback("hs", "h").set_loop(spec);
    auto tape = bd.build(false); tape->set_verbose(false);
    const A x = b->from_vector(n.X, {B, K});
    auto outs = tape->transform({{"X", x}});
    Out o; o.y = b->to_vector(outs.at("y")); for (float v : o.y) o.loss += v; o.iters = tape->last_iterations();
    std::map<std::string, A> ext; ext.emplace("y", b->from_vector(std::vector<float>(o.y.size(), 1.f), b->shape(outs.at("y"))));
    tape->backward_with_multiple_external_grads(ext);
    o.gW = b->to_vector(tape->tensor("W").grad); o.gU = b->to_vector(tape->tensor("U").grad);
    return o;
}
// the recurrence of `steps` steps written as an acyclic graph (the reference of BPTT)
Out run_unrolled(const Net& n, int steps) {
    Builder bd(b); bd.set_grad_clip(GradClip::off());
    bd.register_input("X", Shape{"B", K});
    bd.register_parameter("W", b->from_vector(n.W, {N, N}), {.requires_grad = true}).register_parameter("U", b->from_vector(n.U, {K, N}), {.requires_grad = true});
    bd.register_parameter("H0", b->from_vector(std::vector<float>(B * N, 0.f), {B, N}), {.requires_grad = false});
    std::string prev = "H0";
    for (int t = 0; t < steps; ++t) {
        const std::string a = "a" + std::to_string(t), u = "u" + std::to_string(t), s = "s" + std::to_string(t), h = "h" + std::to_string(t);
        bd.add_operation("EinsteinSum", a, {prev, "W"}, {.params = {{"equation", "bi,ij->bj"}}})
          .add_operation("EinsteinSum", u, {"X", "U"}, {.params = {{"equation", "bk,kj->bj"}}})
          .add_operation("CellWiseSum", s, {a, u}).add_operation("Tanh", h, {s});
        prev = h;
    }
    bd.add_operation("Square", "y", {prev});
    auto tape = bd.build(false); tape->set_verbose(false);
    const A x = b->from_vector(n.X, {B, K});
    auto outs = tape->transform({{"X", x}});
    Out o; o.y = b->to_vector(outs.at("y")); for (float v : o.y) o.loss += v;
    std::map<std::string, A> ext; ext.emplace("y", b->from_vector(std::vector<float>(o.y.size(), 1.f), b->shape(outs.at("y"))));
    tape->backward_with_multiple_external_grads(ext);
    o.gW = b->to_vector(tape->tensor("W").grad); o.gU = b->to_vector(tape->tensor("U").grad);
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

TEST_CASE("cycles: a feedback that closes no cycle is rejected; the components and the order", "[cycles][graph]") {
    Builder bd(b);
    bd.register_input("X", Shape{"B", N});
    bd.declare_state("st", b->from_vector(std::vector<float>(B * N, 0.f), {B, N}));
    bd.add_operation("Tanh", "t1", {"st"}).add_operation("Tanh", "t2", {"X"});
    CHECK_THROWS(bd.feedback("st", "t2"));   // t1 (the consumer) does not reach t2
    CHECK_NOTHROW(bd.feedback("st", "t1"));  // self loop: t1 reads st = t1's previous output
    auto tape = bd.build(false);
    CHECK_THROWS(bd.build(true));            // the JIT does not touch cyclic graphs (yet)
}
