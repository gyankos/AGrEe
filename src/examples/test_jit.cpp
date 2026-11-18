// test_jit.cpp - C++ port of test_jit.py: the optimised (JIT) tape must be equivalent to the plain one.
//
// For each graph: build(false) and build(true) from the same builder (they share the parameter tensors), run forward and
// backward_with_multiple_external_grads (all-ones gradient on the sinks) and compare outputs and parameter gradients.
// Chain fusion is expected to be bit-identical; algebraic scalar folding to agree up to float rounding.
#include <cmath>
#include <filesystem>
#include <iostream>

#include "logds/AGREE/grad_engine/config.hpp"

using namespace logds::AGREE;
using A = StdBackend::tensor_type;
using Builder = TapeBuilder<A>;

static std::shared_ptr<StdBackend> b = std::make_shared<StdBackend>();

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
    for (auto& p : params) r.grad[p] = tape->tensor(p).grad ? b->to_vector(*tape->tensor(p).grad) : std::vector<float>{};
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

static int failures = 0;
static void check(const std::string& label, Builder& builder, const A& x, const std::vector<std::string>& params, double tol_fwd, double tol_bwd, bool expect_fusion = true,
                  const std::string& must_contain = "") {
    try {
        auto plain = run(builder, false, x, params);
        auto fused = run(builder, true, x, params);
        const double df = max_diff(plain.out, fused.out), db = max_diff(plain.grad, fused.grad);
        bool has = must_contain.empty();
        for (auto& l : fused.log) has = has || l.find(must_contain) != std::string::npos;
        const bool ok = df <= tol_fwd && db <= tol_bwd && (!expect_fusion || fused.log.size() > 1) && has;
        failures += !ok;
        std::cout << std::format("{:<34} fwd {:>9.2e}  bwd {:>9.2e}  {}\n", label, df, db, ok ? "OK" : "MISMATCH");
        for (auto& l : fused.log) std::cout << "    " << l << "\n";
    } catch (const std::exception& e) {
        ++failures;
        std::cout << std::format("{:<34} ERROR: {}\n", label, e.what());
    }
}

int main() {
    jit_options().pointwise = true;  // the single-loop pointwise fusion is off by default; the test still exercises it
    std::filesystem::create_directories("out");
    NumpyLegacyRandn rng;
    rng.seed(42);
    const A x = b->from_vector(randn(rng, 32 * 4), {32, 4});

    // ---- the graph of test_jit.py (the last three nodes WITHOUT parent_op_names: edges are inferred, D24) ----
    {
        Builder bd(b);
        bd.register_input("X", Shape{"B", 4})
            .register_parameter("W_Shared", param(42, {4, 2}, 0.1), {.requires_grad = true})
            .register_parameter("B_Shared", vec({0.f, 0.f}, {1, 2}), {.requires_grad = true})
            .register_parameter("W_Direct", param(43, {4, 1}, 0.1), {.requires_grad = true})
            .register_parameter("B_Direct", vec({0.f}, {1, 1}), {.requires_grad = true});
        bd.add_operation("Linear", "Logits", {"X", "W_Shared", "B_Shared"})
            .add_operation("Sigmoid", "Prob_Out", {"Logits"})
            .add_operation("Slice", "Atom_A", {"Prob_Out"}, {.params = {{"dim", 1}, {"start", 0}, {"end", 1}}})
            .add_operation("Slice", "Atom_B", {"Prob_Out"}, {.params = {{"dim", 1}, {"start", 1}, {"end", 2}}})
            .add_operation("ProductAnd", "And_Fuzzy", {"Atom_A", "Atom_B"})
            .add_operation("Logit", "Clause_1_Logit", {"And_Fuzzy"})
            .add_operation("Linear", "Lin_Direct", {"X", "W_Direct", "B_Direct"})
            .add_operation("NAndCellWiseSumOp", "Sum_Block", {"Clause_1_Logit", "Lin_Direct"})
            .add_operation("ScalarAlgebra", "Final_Algebra", {"Sum_Block"}, {.params = {{"mode", "MUL"}, {"scalar", 2.5}}});
        check("test_jit.py graph", bd, x, {"W_Shared", "B_Shared", "W_Direct", "B_Direct"}, 1e-6, 1e-5);
        auto t = bd.build(true);
        t->set_verbose(false);
        bool threw = false;
        try { t->add_loss("Atom_A", LossFn<A>([](const A& p, const std::optional<A>&, const Backend<A>&) { return p; })); } catch (const std::exception& e) { threw = true; std::cout << "  absorbed-node request rejected: " << e.what() << "\n"; }
        failures += !threw;
        if (!threw) std::cout << "  absorbed node accepted a loss: FAIL\n";
    }

    // ---- scalar chain with large scalars: exercises the grouped clipping of the backward ----
    for (double big : {1.5, 3.0, 40.0}) {
        Builder bd(b);
        bd.register_input("X", Shape{"B", 4}).register_parameter("W", param(7, {4, 3}, 0.5), {.requires_grad = true}).register_parameter("Bi", vec({0.f, 0.f, 0.f}, {1, 3}), {.requires_grad = true});
        bd.add_operation("Linear", "L", {"X", "W", "Bi"})
            .add_operation("ScalarAlgebra", "m1", {"L"}, {.params = {{"mode", "MUL"}, {"scalar", big}}})
            .add_operation("ScalarAlgebra", "a1", {"m1"}, {.params = {{"mode", "ADD"}, {"scalar", 0.3}}})
            .add_operation("ScalarAlgebra", "m2", {"a1"}, {.params = {{"mode", "MUL"}, {"scalar", 0.5}}})
            .add_operation("ScalarAlgebra", "s1", {"m2"}, {.params = {{"mode", "SUB"}, {"scalar", 1.0}, {"lhs", false}}})
            .add_operation("ScalarAlgebra", "m3", {"s1"}, {.params = {{"mode", "MUL"}, {"scalar", big}}});
        check(std::format("scalar chain (x{})", big), bd, x, {"W", "Bi"}, 1e-4 * std::max(1.0, big * big), 1e-4 * std::max(1.0, big * big));
    }

    // ---- CellWiseSum head + scalars ----
    {
        Builder bd(b);
        bd.register_input("X", Shape{"B", 4}).register_parameter("W", param(9, {4, 3}, 0.4), {.requires_grad = true}).register_parameter("Bi", vec({0.f, 0.f, 0.f}, {1, 3}), {.requires_grad = true})
            .register_parameter("W2", param(10, {4, 3}, 0.4), {.requires_grad = true}).register_parameter("Bi2", vec({0.f, 0.f, 0.f}, {1, 3}), {.requires_grad = true});
        bd.add_operation("Linear", "L1", {"X", "W", "Bi"})
            .add_operation("Linear", "L2", {"X", "W2", "Bi2"})
            .add_operation("CellWiseSum", "S", {"L1", "L2"})
            .add_operation("ScalarAlgebra", "m", {"S"}, {.params = {{"mode", "MUL"}, {"scalar", 0.7}}})
            .add_operation("ScalarAlgebra", "a", {"m"}, {.params = {{"mode", "ADD"}, {"scalar", 2.0}}});
        check("CellWiseSum + scalars", bd, x, {"W", "Bi", "W2", "Bi2"}, 1e-5, 1e-5);
    }

    // ---- Linear -> activation chains (bit-identical expected) + a node with two consumers (must NOT be absorbed) ----
    for (const char* act : {"Sigmoid", "Tanh", "GELU", "SiLU", "LeakyReLU", "ReLU"}) {
        Builder bd(b);
        bd.register_input("X", Shape{"B", 4}).register_parameter("W", param(11, {4, 3}, 0.5), {.requires_grad = true}).register_parameter("Bi", vec({0.1f, 0.f, -0.1f}, {1, 3}), {.requires_grad = true});
        bd.add_operation("Linear", "L", {"X", "W", "Bi"}).add_operation(act, "act", {"L"});
        check(std::string("Linear->") + act, bd, x, {"W", "Bi"}, 0.0, 0.0);
    }
    {
        Builder bd(b);
        bd.register_input("X", Shape{"B", 4}).register_parameter("W", param(11, {4, 3}, 0.5), {.requires_grad = true}).register_parameter("Bi", vec({0.f, 0.f, 0.f}, {1, 3}), {.requires_grad = true});
        bd.add_operation("Linear", "L", {"X", "W", "Bi"}).add_operation("Sigmoid", "act", {"L"}).add_operation("Tanh", "other", {"L"});
        check("shared producer not fused", bd, x, {"W", "Bi"}, 0.0, 0.0, false);
        auto t = bd.build(true);
        std::cout << (t->jit_report().size() <= 1 ? "" : "    unexpected fusion of a shared producer\n");
        failures += t->jit_report().size() > 1;
    }



    // ---- single-loop pointwise kernel (std backend): multi-stage chains, clipping, parameter-only chains, mixed with scalars ----
    {
        Builder bd(b);
        bd.register_input("X", Shape{"B", 4}).register_parameter("W", param(21, {4, 3}, 0.6), {.requires_grad = true}).register_parameter("Bi", vec({0.1f, -0.2f, 0.3f}, {1, 3}), {.requires_grad = true});
        bd.add_operation("Linear", "L", {"X", "W", "Bi"}).add_operation("Sigmoid", "a", {"L"}).add_operation("Tanh", "b", {"a"})
            .add_operation("SiLU", "c", {"b"}).add_operation("GELU", "d", {"c"});
        check("pointwise Linear+4 stages", bd, x, {"W", "Bi"}, 0.0, 0.0, true, "pointwise");
    }
    {
        Builder bd(b);  // large weights: pre-activations far into the saturation / clipping range
        bd.register_input("X", Shape{"B", 4}).register_parameter("W", param(22, {4, 3}, 6.0), {.requires_grad = true}).register_parameter("Bi", vec({0.f, 0.f, 0.f}, {1, 3}), {.requires_grad = true});
        bd.add_operation("Linear", "L", {"X", "W", "Bi"}).add_operation("LeakyReLU", "a", {"L"}, {.params = {{"alpha", 0.2}}}).add_operation("Square", "b", {"a"})
            .add_operation("Tanh", "c", {"b"});
        check("pointwise saturated + Square", bd, x, {"W", "Bi"}, 0.0, 0.0, true, "pointwise");
    }
    {
        Builder bd(b);  // parameter-only chain (no Linear head): the entry is an external tensor that receives the gradient
        bd.register_input("X", Shape{"B", 4}).register_parameter("P", param(23, {5, 3}, 1.5), {.requires_grad = true}).register_parameter("Q", param(26, {5, 3}, 1.5), {.requires_grad = true});
        bd.add_operation("HadamardProduct", "H", {"Q", "P"}).add_operation("Sigmoid", "a", {"H"}).add_operation("Square", "b", {"a"}).add_operation("ReLU", "c", {"b"});
        check("pointwise on a Hadamard output", bd, x, {"P", "Q"}, 0.0, 0.0, true, "pointwise");
    }
    {
        Builder bd(b);
        bd.register_parameter("P", param(24, {5, 3}, 1.2), {.requires_grad = true}).register_input("X", Shape{"B", 4});
        bd.add_operation("Sigmoid", "a", {"P"}).add_operation("Tanh", "b", {"a"}).add_operation("ScalarAlgebra", "c", {"b"}, {.params = {{"mode", "MUL"}, {"scalar", 0.5}}});
        check("pointwise on a parameter (entry grad)", bd, x, {"P"}, 1e-6, 1e-6, true, "");
    }
    {
        Builder bd(b);  // pointwise cluster + an affine run behind it + a stage after: three different fusions in one graph
        bd.register_input("X", Shape{"B", 4}).register_parameter("W", param(25, {4, 3}, 0.5), {.requires_grad = true}).register_parameter("Bi", vec({0.f, 0.f, 0.f}, {1, 3}), {.requires_grad = true});
        bd.add_operation("Linear", "L", {"X", "W", "Bi"}).add_operation("ReLU", "r", {"L"})
            .add_operation("ScalarAlgebra", "m", {"r"}, {.params = {{"mode", "MUL"}, {"scalar", 3.0}}})
            .add_operation("ScalarAlgebra", "p", {"m"}, {.params = {{"mode", "ADD"}, {"scalar", 1.0}}})
            .add_operation("Sigmoid", "s", {"p"});
        check("pointwise + affine + stage", bd, x, {"W", "Bi"}, 1e-5, 1e-5);
    }

    // ---- the unary stages added later: Exp, Exp2, Sqrt, Log, Log2, Log10, Abs, Clip (inputs squashed to a safe positive range) ----
    for (const char* un : {"Exp", "Exp2", "Sqrt", "Log", "Log2", "Log10", "Abs", "Clip"}) {
        Builder bd(b);
        bd.register_input("X", Shape{"B", 4}).register_parameter("W", param(31, {4, 3}, 0.8), {.requires_grad = true}).register_parameter("Bi", vec({0.1f, 0.f, -0.1f}, {1, 3}), {.requires_grad = true});
        bd.add_operation("Linear", "L", {"X", "W", "Bi"}).add_operation("Sigmoid", "s", {"L"})
            .add_operation("ScalarAlgebra", "p", {"s"}, {.params = {{"mode", "ADD"}, {"scalar", 0.05}}})  // keeps Sqrt/Log away from 0
            .add_operation(un, "u", {"p"}, std::string(un) == "Clip" ? OpOptions{.params = {{"min_val", 0.3}, {"max_val", 0.7}}} : OpOptions{})
            .add_operation("Tanh", "t", {"u"});
        check(std::string("pointwise ... ") + un, bd, x, {"W", "Bi"}, 0.0, 0.0, true, "pointwise");
    }

    // ---- epilogue of the other heavy heads: EinsteinSum and Conv1D followed by pointwise stages ----
    for (const char* head : {"EinsteinSum", "Conv1D"}) {
        Builder bd(b);
        bd.register_input("X", Shape{"B", 4}).register_parameter("K", param(41, {4, 3}, 0.7), {.requires_grad = true});
        if (std::string(head) == "EinsteinSum") bd.add_operation(head, "h", {"X", "K"}, {.params = {{"equation", "bi,ik->bk"}}});
        else bd.add_operation(head, "h", {"X", "K"});
        bd.add_operation("Tanh", "a", {"h"}).add_operation("Square", "b", {"a"}).add_operation("Sigmoid", "c", {"b"});
        check(std::string("pointwise epilogue of ") + head, bd, x, {"K"}, 0.0, 0.0, true, "pointwise");
    }

    // ---- an optimised tape is serialised un-fused and reloads (into a plain tape) with the same forward ----
    {
        Builder bd(b);
        bd.register_input("X", Shape{"B", 4}).register_parameter("W", param(11, {4, 3}, 0.5), {.requires_grad = true}).register_parameter("Bi", vec({0.f, 0.f, 0.f}, {1, 3}), {.requires_grad = true});
        bd.add_operation("Linear", "L", {"X", "W", "Bi"}).add_operation("Sigmoid", "S", {"L"})
            .add_operation("ScalarAlgebra", "m", {"S"}, {.params = {{"mode", "MUL"}, {"scalar", 3.0}}})
            .add_operation("ScalarAlgebra", "a", {"m"}, {.params = {{"mode", "ADD"}, {"scalar", 1.0}}});
        auto opt = bd.build(true);
        opt->set_verbose(false);
        const auto ref = b->to_vector(opt->transform({{"X", x}}).at("a"));
        save_checkpoint<A>("out/jit_roundtrip.yaml", *opt, nullptr, 0);
        Builder fresh(b);
        auto m = load_checkpoint<A>("out/jit_roundtrip.yaml", fresh, *b);
        m.tape->set_verbose(false);
        const auto got = b->to_vector(m.tape->transform({{"X", x}}).at("a"));
        double d = 0;
        for (std::size_t i = 0; i < ref.size(); ++i) d = std::max(d, static_cast<double>(std::abs(ref[i] - got[i])));
        const bool ok = d < 1e-6;
        failures += !ok;
        std::cout << std::format("{:<34} fwd {:>9.2e}  {}\n", "checkpoint of an optimised tape", d, ok ? "OK" : "MISMATCH");
    }

    std::cout << (failures ? std::format("\n{} test JIT falliti\n", failures) : std::string("\nJIT equivalente al grafo non compilato\n"));
    return failures ? 1 : 0;
}
