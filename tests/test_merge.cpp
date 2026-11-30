// test_merge.cpp (Catch2) - the "merge" JIT pass (jit/FusedMergedOp.hpp): trees of one associative n-ary family collapse into one operator.
//
// Equivalence criterion: the optimised graph must return the same forward values and parameter gradients as the plain one.
// Sum / Min / Max / Not merges are exact for the default clipping policy; Prod / ProdOr / Einsum merges are only performed (and
// only equivalent) when gradient clipping is OFF (grad_clip.hpp), so those tests run with GradClip::off().
#include "jit_harness.hpp"

static NumpyLegacyRandn make_rng() {
    NumpyLegacyRandn r;
    r.seed(42);
    return r;
}
static NumpyLegacyRandn rng = make_rng();
static const A x = b->from_vector(randn(rng, 32 * 4), {32, 4});
static const std::vector<std::string> P = pnames({"a", "b", "c", "d"});


TEST_CASE("CellWiseSum trees: exact", "[merge][jit]") {
    std::filesystem::create_directories("out");
    {
        auto bd = base();
        for (auto [n, s] : {std::pair{"a", 1u}, {"b", 2u}, {"c", 3u}, {"d", 4u}}) lin(bd, n, s);
        bd.add_operation("CellWiseSum", "s1", {"a", "b"}).add_operation("CellWiseSum", "s2", {"s1", "c"}).add_operation("CellWiseSum", "s3", {"s2", "d"});
        check_merge("Sum(Sum(Sum(a,b),c),d)", bd, x, P, 0.0, 0.0, true, "merge[Sum] s3 <- s1, s2, s3");
    }
    {
        auto bd = base();
        for (auto [n, s] : {std::pair{"a", 1u}, {"b", 2u}, {"c", 3u}}) lin(bd, n, s);
        bd.add_operation("CellWiseSum", "s1", {"b", "c"}).add_operation("CellWiseSum", "s2", {"a", "s1"});  // inner second: commutative swap
        check_merge("Sum(a, Sum(b,c))  (binary swap)", bd, x, pnames({"a", "b", "c"}), 0.0, 0.0, true);
    }
    {
        auto bd = base();
        for (auto [n, s] : {std::pair{"a", 1u}, {"b", 2u}, {"c", 3u}, {"d", 4u}}) lin(bd, n, s);
        bd.add_operation("CellWiseSum", "s1", {"b", "c"}).add_operation("CellWiseSum", "s2", {"a", "s1", "d"});  // 3-ary root, inner in the middle
        check_merge("Sum(a, Sum(b,c), d)  NOT merged (order)", bd, x, P, 0.0, 0.0, false);
    }
    {
        auto bd = base();  // the inner sum is also observed elsewhere: must stay
        for (auto [n, s] : {std::pair{"a", 1u}, {"b", 2u}, {"c", 3u}}) lin(bd, n, s);
        bd.add_operation("CellWiseSum", "s1", {"a", "b"}).add_operation("CellWiseSum", "s2", {"s1", "c"}).add_operation("ReLU", "r", {"s1"});
        check_merge("shared inner sum NOT merged", bd, x, pnames({"a", "b", "c"}), 0.0, 0.0, false);
    }

}

TEST_CASE("Hadamard / ProductAnd / AlternativeFuzzy(Product, AND): product family", "[merge][jit]") {
    std::filesystem::create_directories("out");
    {
        auto bd = base(GradClip::off());
        for (auto [n, s] : {std::pair{"a", 1u}, {"b", 2u}, {"c", 3u}, {"d", 4u}}) lin(bd, n, s);
        bd.add_operation("HadamardProduct", "p1", {"a", "b"})
            .add_operation("ProductAnd", "p2", {"p1", "c"})
            .add_operation("AlternativeFuzzy", "p3", {"p2", "d"}, {.params = {{"t_norm", "Product"}, {"op_type", "AND"}}});
        check_merge("Hadamard/ProductAnd/AltFuzzy(Product,AND)", bd, x, P, 0.0, 1e-6, true);
    }
    {
        auto bd = base(GradClip::off());
        for (auto [n, s] : {std::pair{"a", 1u}, {"b", 2u}, {"c", 3u}, {"d", 4u}}) lin(bd, n, s);
        bd.add_operation("HadamardProduct", "p1", {"a", "b", "c"}).add_operation("HadamardProduct", "p2", {"p1", "d"});  // n-ary inner
        check_merge("Hadamard(Hadamard(a,b,c), d)", bd, x, P, 0.0, 1e-6, true);
    }

}

TEST_CASE("ProductOr family", "[merge][jit]") {
    std::filesystem::create_directories("out");
    {
        auto bd = base(GradClip::off());
        for (auto [n, s] : {std::pair{"a", 1u}, {"b", 2u}, {"c", 3u}, {"d", 4u}}) { lin(bd, std::string(n) + "z", s); bd.add_operation("Sigmoid", n, {std::string(n) + "z"}); }
        bd.add_operation("ProductOr", "o1", {"a", "b"})
            .add_operation("AlternativeFuzzy", "o2", {"o1", "c"}, {.params = {{"t_norm", "Product"}, {"op_type", "OR"}}})
            .add_operation("ProductOr", "o3", {"o2", "d"});
        check_merge("ProductOr/AltFuzzy(Product,OR) tree", bd, x, pnames({"az", "bz", "cz", "dz"}), 0.0, 1e-6, true);
    }

}

TEST_CASE("Goedel min / max, with ties (a and a2 hold identical parameters): exact", "[merge][jit]") {
    std::filesystem::create_directories("out");
    for (bool is_and : {true, false}) {
        auto bd = base();
        lin(bd, "a", 1); lin(bd, "a2", 1); lin(bd, "c", 3); lin(bd, "d", 4);  // a == a2 bit for bit -> ties everywhere
        const char* op = is_and ? "GoedelAnd" : "GoedelOr";
        bd.add_operation(op, "g1", {"a", "a2"})
            .add_operation("AlternativeFuzzy", "g2", {"g1", "c"}, {.params = {{"t_norm", "Goedel"}, {"op_type", is_and ? "AND" : "OR"}}})
            .add_operation(op, "g3", {"g2", "d"});
        check_merge(is_and ? "GoedelAnd tree with ties" : "GoedelOr tree with ties", bd, x, pnames({"a", "a2", "c", "d"}), 0.0, 0.0, true);
    }
    for (bool is_and : {true, false}) {
        auto bd = base();
        lin(bd, "a", 1); lin(bd, "b", 1); lin(bd, "c", 1);  // identical: three-way ties, inner operands in any position
        const char* op = is_and ? "GoedelAnd" : "GoedelOr";
        bd.add_operation(op, "g1", {"b", "c"}).add_operation(op, "g2", {"a", "g1"});
        check_merge(is_and ? "GoedelAnd(a, GoedelAnd(b,c)) 3-way tie" : "GoedelOr(a, GoedelOr(b,c)) 3-way tie", bd, x, pnames({"a", "b", "c"}), 0.0, 0.0, true);
    }

}

TEST_CASE("double negation", "[merge][jit]") {
    std::filesystem::create_directories("out");
    for (int k : {2, 3, 4, 5}) {
        auto bd = base();
        lin(bd, "az", 1);
        bd.add_operation("Sigmoid", "a", {"az"});
        std::string prev = "a";
        for (int i = 1; i <= k; ++i) {
            const std::string n = "n" + std::to_string(i);
            bd.add_operation("Logical", n, {prev}, {.params = {{"mode", "not"}}});
            prev = n;
        }
        check_merge(std::format("not^{} ({})", k, k % 2 ? "-> not" : "-> identity"), bd, x, pnames({"az"}), 2e-7, 1e-6, true, k % 2 ? "merge[Not]" : "merge[Identity]");
    }
    {
        auto bd = base();  // crisp 0/1 mask (saturated clip): 1-(1-x) is exact on {0,1}
        lin(bd, "az", 1);
        bd.add_operation("ScalarAlgebra", "big", {"az"}, {.params = {{"mode", "MUL"}, {"scalar", 1e6}}})
            .add_operation("Clip", "m", {"big"}, {.params = {{"min_val", 0.0}, {"max_val", 1.0}}})
            .add_operation("Logical", "n1", {"m"}, {.params = {{"mode", "not"}}})
            .add_operation("Logical", "n2", {"n1"}, {.params = {{"mode", "not"}}});
        check_merge("not(not(mask)) on a 0/1 mask: exact", bd, x, pnames({"az"}), 0.0, 1e-6, true, "merge[Identity]");
    }

}

TEST_CASE("EinsteinSum: equation rewritten, contraction plan", "[merge][jit]") {
    std::filesystem::create_directories("out");
    {
        auto bd = base(GradClip::off());
        bd.register_parameter("W1", param(11, {4, 5}, 0.4), {.requires_grad = true})
            .register_parameter("W2", param(12, {5, 6}, 0.4), {.requires_grad = true})
            .register_parameter("W3", param(13, {6, 3}, 0.4), {.requires_grad = true});
        bd.add_operation("EinsteinSum", "e1", {"X", "W1"}, {.params = {{"equation", "ij,jk->ik"}}})
            .add_operation("EinsteinSum", "e2", {"e1", "W2"}, {.params = {{"equation", "ij,jk->ik"}}})  // the same letters in both
            .add_operation("EinsteinSum", "e3", {"e2", "W3"}, {.params = {{"equation", "ij,jk->ik"}}});
        check_merge("einsum chain x3 (same letters)", bd, x, {"W1", "W2", "W3"}, 1e-5, 1e-5, true, "merge[Einsum]");
    }
    {
        auto build_right = [&](const GradClip& clip) {
            auto bd = base(clip);
            bd.register_parameter("W2", param(12, {4, 6}, 0.4), {.requires_grad = true}).register_parameter("W3", param(13, {6, 3}, 0.4), {.requires_grad = true});
            bd.add_operation("EinsteinSum", "e1", {"W2", "W3"}, {.params = {{"equation", "jk,kl->jl"}}})  // inner is the SECOND operand of the outer
                .add_operation("EinsteinSum", "e2", {"X", "e1"}, {.params = {{"equation", "bj,jl->bl"}}});
            return bd;
        };
        std::vector<float> small = b->to_vector(x);
        small.resize(4 * 4);
        for (auto& v : small) v *= 0.1f;  // keeps the inner node gradient below the clip bounds
        auto bd = build_right(GradClip::off());
        check_merge("einsum inner on the right operand", bd, vec(small, {4, 4}), {"W2", "W3"}, 1e-5, 1e-5, true, "merge[Einsum]");
        // saturating regime (X^T up summed over 32 rows is far above the default clip bounds). With clipping OFF the merged graph still
        // equals the nested one; with clipping ON the same plain graph gives clearly different gradients, i.e. the clip does fire here.
        auto off = build_right(GradClip::off());
        const auto pl = run(off, false, x, {"W2", "W3"}), mg = run(off, true, x, {"W2", "W3"});
        const double scale = std::max(1.0, max_abs(pl.grad));
        CHECK(has(mg.log, "merge[Einsum]"));
        CHECK(max_diff(pl.grad, mg.grad) <= 1e-5 * scale);
        auto on = build_right(GradClip{});
        const auto clipped = run(on, false, x, {"W2", "W3"});
        CHECK(max_diff(clipped.grad, pl.grad) > 0.1);
        std::cout << std::format("{:<44} bwd {:>9.2e} (scale {:.1f}); clip ON would change the gradient by {:.2f}\n", "  saturating regime, clip OFF", max_diff(pl.grad, mg.grad), scale, max_diff(clipped.grad, pl.grad));
    }
    {
        auto bd = base(GradClip::off());  // summed-out label of the inner and a transposed outer use
        bd.register_parameter("W1", param(11, {4, 5}, 0.4), {.requires_grad = true}).register_parameter("V", param(14, {7, 5}, 0.4), {.requires_grad = true});
        bd.add_operation("EinsteinSum", "e1", {"X", "W1"}, {.params = {{"equation", "bi,ij->bj"}}})
            .add_operation("EinsteinSum", "e2", {"e1", "V"}, {.params = {{"equation", "bj,kj->bk"}}});
        check_merge("einsum with transposed second operand", bd, x, {"W1", "V"}, 1e-5, 1e-5, true, "merge[Einsum]");
    }

}

TEST_CASE("explicitly NOT merged: unary stage + binary operator", "[merge][jit]") {
    std::filesystem::create_directories("out");
    {
        auto bd = base();
        lin(bd, "az", 1); lin(bd, "b", 2);
        bd.add_operation("Sigmoid", "a", {"az"}).add_operation("HadamardProduct", "h", {"a", "b"});
        check_merge("Hadamard(Sigmoid(z), y) is not fused", bd, x, pnames({"az", "b"}), 0.0, 0.0, false);
    }

}

TEST_CASE("advantage of merging: the planner may re-associate the chain (like a join-order optimiser)", "[merge][jit]") {
    std::filesystem::create_directories("out");
    {
        // written order (X W1) W2 costs m*a*b + m*b*c; the other association X (W1 W2) costs a*b*c + m*a*c
        const int m = 512, a = 4, bb = 96, c = 4;
        // planner level: flops of the written order vs the chosen plan
        const auto plan = EinsumPlanner::plan({"ia", "ab", "bc"}, "ic", {{'i', m}, {'a', a}, {'b', bb}, {'c', c}});
        const double written = double(m) * a * bb + double(m) * bb * c, naive = plan.naive_flops;
        const bool plan_ok = plan.dp && plan.flops < written / 5 && plan.flops < naive;
        CHECK(plan_ok);
        std::cout << std::format("{:<44} written {:.3g}  planned {:.3g}  naive n-ary {:.3g}  plan {}  {}\n", "planner: flops (m=512, a=4, b=96, c=4)", written, plan.flops, naive,
                                 plan.describe(), plan_ok ? "OK" : "NO GAIN");
    }
    {
        // three einsums: ((X W1) W2) W3 with a skinny middle: the merged operator re-associates, the nested graph cannot
        const int m = 384, a = 4, bb = 96, c = 4, d = 96;
        Builder bd(b);
        bd.set_grad_clip(GradClip::off());
        bd.register_input("X", Shape{"B", a});
        bd.register_parameter("W1", param(31, {a, bb}, 0.2), {.requires_grad = true})
            .register_parameter("W2", param(32, {bb, c}, 0.2), {.requires_grad = true})
            .register_parameter("W3", param(33, {c, d}, 0.2), {.requires_grad = true});
        bd.add_operation("EinsteinSum", "e1", {"X", "W1"}, {.params = {{"equation", "ij,jk->ik"}}})
            .add_operation("EinsteinSum", "e2", {"e1", "W2"}, {.params = {{"equation", "ij,jk->ik"}}})
            .add_operation("EinsteinSum", "e3", {"e2", "W3"}, {.params = {{"equation", "ij,jk->ik"}}});
        const A big = b->from_vector(randn(rng, static_cast<std::size_t>(m * a)), {m, a});
        auto time = [&](bool opt) {
            auto t = bd.build(opt);
            t->set_verbose(false);
            const auto t0 = std::chrono::steady_clock::now();
            for (int r = 0; r < 5; ++r) (void)t->transform({{"X", big}});
            return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        };
        const double tp = time(false), tm = time(true);
        const bool ok = tm < tp;  // informational: wall-clock time is not a CI assertion (the flop counts above are)
        std::cout << std::format("{:<44} plain {:.4f}s  merged {:.4f}s  speed-up x{:.1f}  {}\n", "einsum chain, skinny middle (forward x5)", tp, tm, tp / tm, ok ? "OK" : "NOT FASTER");
        // numerically the same result (different association)
        auto pl = run(bd, false, big, {"W1", "W2", "W3"});
        auto mg = run(bd, true, big, {"W1", "W2", "W3"});
        const double df = max_diff(pl.out, mg.out);
        double scale = 0;
        for (auto& [k, v] : pl.out) for (float f : v) scale = std::max(scale, double(std::abs(f)));
        const bool eq_ok = df <= 1e-5 * std::max(1.0, scale);
        CHECK(eq_ok);
        std::cout << std::format("{:<44} fwd {:>9.2e} (scale {:.2f})  {}\n", "  same result as the nested graph", df, scale, eq_ok ? "OK" : "MISMATCH");
    }

}

TEST_CASE("planner: bushy join order decided by the label sizes", "[merge][jit]") {
    std::filesystem::create_directories("out");
    {
        const std::map<char, double> sz{{'i', 2}, {'j', 1000}, {'k', 2}, {'l', 1000}, {'m', 2}};
        const auto p = EinsumPlanner::plan({"ij", "jk", "kl", "lm"}, "im", sz);
        const double left_fold = 2.0 * 1000 * 2 + 2.0 * 2 * 1000 + 2.0 * 1000 * 2;  // ((AB)C)D
        const bool ok = p.dp && p.flops <= left_fold && p.flops < p.naive_flops / 900;
        CHECK(ok);
        std::cout << std::format("{:<44} plan {}  flops {:.0f}  left-fold {:.0f}  naive loop {:.0f}  {}\n", "planner: skewed 4-operand chain", p.describe(), p.flops, left_fold, p.naive_flops, ok ? "OK" : "BAD PLAN");
        const auto q = EinsumPlanner::plan({"sa", "sb", "sc"}, "s", {{'s', 50}, {'a', 20}, {'b', 20}, {'c', 20}});  // star join, early projection of a,b,c
        const bool ok2 = q.flops <= 50.0 * 20 * 3 * 2 && q.flops < q.naive_flops / 10;
        CHECK(ok2);
        std::cout << std::format("{:<44} plan {}  flops {:.0f}  naive loop {:.0f}  {}\n", "planner: star join with early projection", q.describe(), q.flops, q.naive_flops, ok2 ? "OK" : "BAD PLAN");
        NumpyLegacyRandn r;
        r.seed(5);
        std::vector<A> ops{vec(randn(r, 6), {2, 3}), vec(randn(r, 12), {3, 4}), vec(randn(r, 8), {4, 2}), vec(randn(r, 10), {2, 5})};
        const auto want = b->to_vector(b->einsum("ij,jk,kl,lm->im", ops));
        const auto got = b->to_vector(einsum_planned<A>(*b, "ij,jk,kl,lm->im", ops));
        double d = 0;
        for (std::size_t i = 0; i < want.size(); ++i) d = std::max(d, static_cast<double>(std::abs(want[i] - got[i])));
        CHECK(d <= 1e-5);
        std::cout << std::format("{:<44} diff {:.2e}  {}\n", "planned einsum == n-ary einsum", d, d <= 1e-5 ? "OK" : "MISMATCH");
    }

}

TEST_CASE("what the merge buys: intermediate tensors that are no longer kept alive (data + gradient)", "[merge][jit]") {
    std::filesystem::create_directories("out");
    {
        const int n = 64;
        // a builder per measurement: tapes built from one builder SHARE the tensor objects, so the plain run would leave data in the
        // intermediates that the merged tape never computes
        auto make = [&]() {
            Builder bd(b);
        bd.set_grad_clip(GradClip::off());
            bd.register_input("X", Shape{"B", n});
            for (int i = 1; i <= 3; ++i) bd.register_parameter("W" + std::to_string(i), param(40 + i, {n, n}, 0.1), {.requires_grad = true});
            bd.add_operation("EinsteinSum", "e1", {"X", "W1"}, {.params = {{"equation", "ij,jk->ik"}}})
                .add_operation("EinsteinSum", "e2", {"e1", "W2"}, {.params = {{"equation", "ij,jk->ik"}}})
                .add_operation("EinsteinSum", "e3", {"e2", "W3"}, {.params = {{"equation", "ij,jk->ik"}}});
            return bd;
        };
        const A big = b->from_vector(randn(rng, 128 * n), {128, n});
        auto kept = [&](bool opt) {
            auto bd = make();
            auto t = bd.build(opt);
            t->set_verbose(false);
            auto outs = t->transform({{"X", big}});
            std::map<std::string, A> ext;
            for (auto& [nm, v] : outs) ext.emplace(nm, b->from_vector(std::vector<float>(element_count(b->shape(v)), 1.f), b->shape(v)));
            t->backward_with_multiple_external_grads(ext);
            std::size_t elems = 0;
            for (const char* nm : {"e1", "e2", "e3"}) {
                try {
                    auto& tn = t->tensor(nm);
                    if (tn.has_data()) elems += element_count(b->shape(tn.data));
                    if (tn.has_grad()) elems += element_count(b->shape(tn.grad));
                } catch (const std::exception&) {}  // absorbed by the merge
            }
            return elems;
        };
        const auto kp = kept(false), km = kept(true);
        const bool ok = km < kp;
        CHECK(ok);
        std::cout << std::format("{:<44} kept elements: plain {}  merged {}  ({:.0f}% saved)  {}\n", "memory of intermediate tensors", kp, km, 100.0 * (1.0 - static_cast<double>(km) / static_cast<double>(kp)), ok ? "OK" : "NO SAVING");
    }

}

TEST_CASE("a merged tape is written un-fused and reloaded", "[merge][jit]") {
    std::filesystem::create_directories("out");
    {
        auto bd = base();
        for (auto [n, s] : {std::pair{"a", 1u}, {"b", 2u}, {"c", 3u}}) lin(bd, n, s);
        bd.add_operation("CellWiseSum", "s1", {"a", "b"}).add_operation("CellWiseSum", "s2", {"s1", "c"});
        auto opt = bd.build(true);
        opt->set_verbose(false);
        const auto ref = b->to_vector(opt->transform({{"X", x}}).at("s2"));
        save_checkpoint<A>("out/merge_roundtrip.yaml", *opt, nullptr, 0);
        Builder fresh(b);
        auto m = load_checkpoint<A>("out/merge_roundtrip.yaml", fresh, *b);
        m.tape->set_verbose(false);
        const auto got = b->to_vector(m.tape->transform({{"X", x}}).at("s2"));
        double d = 0;
        for (std::size_t i = 0; i < ref.size(); ++i) d = std::max(d, static_cast<double>(std::abs(ref[i] - got[i])));
        const bool ok = d == 0.0;
        CHECK(ok);
        std::cout << std::format("{:<44} fwd {:>9.2e}  {}\n", "checkpoint of a merged tape", d, ok ? "OK" : "MISMATCH");
    }

}

TEST_CASE("clipping policy gates the merges", "[merge][jit][clip]") {
    auto three = [&](const GradClip& clip, const char* kind) {
        auto bd = base(clip);
        for (auto [n, sd] : {std::pair{"a", 1u}, {"b", 2u}, {"c", 3u}}) lin(bd, n, sd);
        bd.add_operation(kind, "t1", {"a", "b"}).add_operation(kind, "t2", {"t1", "c"});
        return bd;
    };
    const auto P3 = pnames({"a", "b", "c"});
    SECTION("default clipping: product merge is NOT performed (a clip could fire on the inner node)") {
        auto bd = three(GradClip{}, "HadamardProduct");
        check_merge("Hadamard x3, clip 2/5", bd, x, P3, 0.0, 0.0, false);
    }
    SECTION("clipping off: the same graph IS merged") {
        auto bd = three(GradClip::off(), "HadamardProduct");
        check_merge("Hadamard x3, clip off", bd, x, P3, 0.0, 1e-6, true, "merge[Prod]");
    }
    SECTION("default clipping: sum / min / max merges stay on (exact)") {
        for (const char* kind : {"CellWiseSum", "GoedelAnd", "GoedelOr"}) {
            auto bd = three(GradClip{}, kind);
            check_merge(std::string(kind) + " x3, clip 2/5", bd, x, P3, 0.0, 0.0, true);
        }
    }
    SECTION("a policy with node < contribution makes even the exact merges unsafe: not performed") {
        auto bd = three(GradClip{3.0, 2.0}, "CellWiseSum");
        check_merge("Sum x3, clip 3/2", bd, x, P3, 0.0, 0.0, false);
    }
    SECTION("a custom policy with node >= contribution keeps the exact merges, and they stay exact") {
        for (const char* kind : {"CellWiseSum", "GoedelAnd", "GoedelOr"}) {
            auto bd = three(GradClip{0.01, 3.0}, kind);  // tiny contribution bound: the clips fire everywhere
            check_merge(std::string(kind) + " x3, clip 0.01/3", bd, x, P3, 0.0, 0.0, true);
        }
    }
    SECTION("only the contribution clip off, node clip on: still no product merge") {
        auto bd = three(GradClip{std::numeric_limits<double>::infinity(), 5.0}, "HadamardProduct");
        check_merge("Hadamard x3, clip inf/5", bd, x, P3, 0.0, 0.0, false);
    }
    SECTION("saturating products, clip OFF: merged == nested, whereas clip ON changes the gradient") {
        auto build = [&](const GradClip& clip) {
            auto bd = base(clip);
            for (auto [n, sd] : {std::pair{"a", 1u}, {"b", 2u}, {"c", 3u}}) {
                bd.register_parameter(std::string("W_") + n, param(sd, {4, 3}, 3.0), {.requires_grad = true}).register_parameter(std::string("B_") + n, vec({2.f, 2.f, 2.f}, {1, 3}), {.requires_grad = true});
                bd.add_operation("Linear", n, {"X", std::string("W_") + n, std::string("B_") + n});
            }
            bd.add_operation("HadamardProduct", "t1", {"a", "b"}).add_operation("HadamardProduct", "t2", {"t1", "c"});
            return bd;
        };
        auto off = build(GradClip::off());
        const auto pl = run(off, false, x, P3), mg = run(off, true, x, P3);
        CHECK(has(mg.log, "merge[Prod]"));
        const double scale = std::max(1.0, max_abs(pl.grad));
        CHECK(max_diff(pl.grad, mg.grad) <= 1e-5 * scale);
        auto on = build(GradClip{});
        const auto clipped = run(on, false, x, pnames({"a", "b", "c"}));
        CHECK(max_diff(clipped.grad, pl.grad) > 0.1);
        std::cout << std::format("{:<44} bwd {:>9.2e} (scale {:.1f}); clip ON would change the gradient by {:.2f}\n", "saturating Hadamard, clip OFF", max_diff(pl.grad, mg.grad), scale, max_diff(clipped.grad, pl.grad));
    }
}

// ---- one-operand einsum: a plain sum reduction becomes Aggregate(SUM), a plain permutation becomes Permute, the identity disappears ---------
namespace {
// the single-loop pointwise fusion (on in these tests, off by default) takes an EinsteinSum head plus its ScalarAlgebra reader before the unary rewrites run: switch it off here
// equal up to a few units of machine epsilon, relative to the larger of 1 and the biggest magnitude (the rewrites here reorder no floating-point sum, so the results are expected to be (nearly) bit-identical)
[[maybe_unused]] bool near(const std::map<std::string, std::vector<float>>& a, const std::map<std::string, std::vector<float>>& c) {
    return max_diff(a, c) <= 16.0 * std::numeric_limits<float>::epsilon() * std::max({1.0, max_abs(a), max_abs(c)});
}
struct NoPointwise { bool saved = jit_options().pointwise; NoPointwise() { jit_options().pointwise = false; } ~NoPointwise() { jit_options().pointwise = saved; } };
// X{32,4} -> Linear -> l1{32,3} -> Reshape r{4,8,3} (rank 3, so that a reduction can skip an axis) -> EinsteinSum u (one operand, `eq`) -> Aggregate "tail" (a consumer, so that u is not a sink)
Builder unary_graph(const std::string& eq, bool rank3, bool with_consumer) {
    auto bd = base(GradClip::off());
    lin(bd, "l1", 21);
    std::string src = "l1";
    if (rank3) {
        bd.add_operation("Reshape", "r", {"l1"}, {.params = {{"new_shape", std::vector<std::int64_t>{4, 8, 3}}}});
        src = "r";
    }
    bd.add_operation("EinsteinSum", "u", {src}, {.params = {{"equation", eq}}});
    if (with_consumer) bd.add_operation("ScalarAlgebra", "tail", {"u"}, {.params = {{"mode", "MUL"}, {"scalar", 2.0}}});
    return bd;
}
// plain vs optimised: same values and gradients; `want` must appear in the optimised tape's report (empty: nothing of the unary rewrites may appear)
void check_unary(const std::string& eq, bool rank3, bool with_consumer, const std::string& want) {
    const NoPointwise guard;
    auto bd = unary_graph(eq, rank3, with_consumer);
    const std::vector<std::string> ps = {"W_l1", "B_l1"};
    const auto plain = run(bd, false, x, ps), fused = run(bd, true, x, ps);
    std::string report;
    for (auto& l : fused.log) report += "\n    " + l;
    INFO(eq << (rank3 ? "  (rank 3)" : "  (rank 2)") << "  jit report:" << report);
    CHECK(max_diff(plain.out, fused.out) <= 1e-5 * std::max(1.0, max_abs(plain.out)));
    CHECK(max_diff(plain.grad, fused.grad) <= 1e-5 * std::max(1.0, max_abs(plain.grad)));
    if (!want.empty()) CHECK(has(fused.log, want));
    else { CHECK_FALSE(has(fused.log, "unary[")); CHECK_FALSE(has(fused.log, "identity[einsum]")); }
}
}  // namespace

TEST_CASE("EinsteinSum with one operand: sums, permutations, identity", "[merge][jit][unary]") {
    for (const char* eq : {"bk->b", "bk->k", "bk->", "ab->a"}) check_unary(eq, false, true, "unary[Sum]");      // rank 2: rows kept, columns kept, everything summed
    for (const char* eq : {"abc->ac", "abc->ab", "abc->c", "abc->a"}) check_unary(eq, true, true, "unary[Sum]");  // rank 3: retained axes not contiguous
    check_unary("bk->kb", false, true, "unary[Permute]");
    for (const char* eq : {"abc->cab", "abc->bca", "abc->acb"}) check_unary(eq, true, true, "unary[Permute]");
    check_unary("bk->bk", false, true, "identity[einsum] u");   // read by `tail`: removed, tail reads the Linear output directly
    check_unary("abc->abc", true, true, "identity[einsum] u");
    check_unary("bk->bk", false, false, "");     // nobody reads it (a sink, an observable result): kept
    check_unary("abc->ca", true, true, "");      // a reduction AND a permutation: stays an einsum
    check_unary("abc->cb", true, true, "");
}

TEST_CASE("identity einsum: removed from the graph, its readers read its operand", "[merge][jit][unary]") {
    const NoPointwise guard;
    // Linear -> u (identity) -> {p1, p2}: both readers are rebuilt on the Linear output; u is absorbed (asking for it is an explicit error)
    auto bd = base(GradClip::off());
    lin(bd, "l1", 21);
    bd.add_operation("EinsteinSum", "u", {"l1"}, {.params = {{"equation", "bk->bk"}}})
        .add_operation("ScalarAlgebra", "p1", {"u"}, {.params = {{"mode", "MUL"}, {"scalar", 2.0}}})
        .add_operation("ScalarAlgebra", "p2", {"u"}, {.params = {{"mode", "ADD"}, {"scalar", 1.0}}});
    const std::vector<std::string> ps = {"W_l1", "B_l1"};
    const auto plain = run(bd, false, x, ps), fused = run(bd, true, x, ps);
    CHECK(has(fused.log, "identity[einsum] u"));
    CHECK(has(fused.log, "read by 2 node(s)"));
    CHECK(max_diff(plain.out, fused.out) <= 1e-6);
    CHECK(max_diff(plain.grad, fused.grad) <= 1e-6);
    CHECK(fused.out.size() == 2);   // p1 and p2 are the sinks
    auto tape = bd.build(true);
    CHECK_THROWS(tape->add_loss("u", LossFn<A>([](const A& p, const A*, const Backend<A>&) { return p; })));   // the removed node has no gradient entry point
}

TEST_CASE("EinsteinSum with zero operands: '->' parses; the JIT replaces it by a constant scalar 1", "[merge][jit][unary]") {
    const NoPointwise guard;
    const auto spec = EinsumSpec::parse("->", 0);
    CHECK(spec.inputs.empty());
    CHECK(spec.output.empty());
    CHECK_THROWS(EinsumSpec::parse("i->i", 0));   // labels without operands
    CHECK_THROWS(EinsumSpec::parse("", 0));
    // Linear -> l1{32,3};  c = EinsteinSum() (a scalar);  t = einsum("bk,->bk", l1, c): the scalar 1 (empty product) leaves l1 unchanged
    auto bd = base(GradClip::off());
    lin(bd, "l1", 21);
    bd.add_operation("EinsteinSum", "c", {}, {.params = {{"equation", "->"}}})
        .add_operation("EinsteinSum", "t", {"l1", "c"}, {.params = {{"equation", "bk,->bk"}}});
    const std::vector<std::string> ps = {"W_l1", "B_l1"};
    const auto plain = run(bd, false, x, ps), fused = run(bd, true, x, ps);
    std::string report;
    for (auto& l : fused.log) report += "\n    " + l;
    INFO("jit report:" << report);
    CHECK(has(fused.log, "constant[EinsteinSum] c"));
    CHECK(plain.out.at("t").size() == 96);
    CHECK(fused.out.at("t") == plain.out.at("t"));   // scaling by the empty product changes nothing
    CHECK(near(plain.out, fused.out));
    CHECK(near(plain.grad, fused.grad));
    {   // scalar (0-D) sums must not crash: s = sum(l1) (0-D), t2 = s + c (both 0-D) -> s + 1
        auto b2 = base(GradClip::off());
        lin(b2, "l1", 21);
        b2.add_operation("EinsteinSum", "c", {}, {.params = {{"equation", "->"}}})
            .add_operation("EinsteinSum", "s", {"l1"}, {.params = {{"equation", "bk->"}}})
            .add_operation("CellWiseSum", "t2", {"s", "c"});
        const auto p2 = run(b2, false, x, ps), f2 = run(b2, true, x, ps);
        CHECK(near(p2.out, f2.out));
        CHECK(near(p2.grad, f2.grad));
    }
    auto tape = bd.build(true);
    CHECK_THROWS(tape->add_loss("c", LossFn<A>([](const A& p, const A*, const Backend<A>&) { return p; })));   // the removed node has no gradient entry point
}

TEST_CASE("CellWiseSum of two 0-D tensors is a plain scalar sum", "[merge][jit][unary]") {
    const NoPointwise guard;
    auto bd = base(GradClip::off());
    lin(bd, "l1", 21);
    bd.add_operation("EinsteinSum", "s1", {"l1"}, {.params = {{"equation", "bk->"}}})
        .add_operation("EinsteinSum", "c", {}, {.params = {{"equation", "->"}}})
        .add_operation("CellWiseSum", "t", {"s1", "c"});
    const std::vector<std::string> ps = {"W_l1", "B_l1"};
    const auto plain = run(bd, false, x, ps), fused = run(bd, true, x, ps);
    REQUIRE(plain.out.at("t").size() == 1);
    CHECK(max_diff(plain.out, fused.out) <= 1e-4);
    CHECK(near(plain.grad, fused.grad));
}

TEST_CASE("CellWiseSum of two 0-D tensors is a scalar sum", "[merge][jit][unary]") {
    const NoPointwise guard;
    auto bd = base(GradClip::off());
    lin(bd, "l1", 21);
    bd.add_operation("EinsteinSum", "s1", {"l1"}, {.params = {{"equation", "bk->"}}})
        .add_operation("EinsteinSum", "s2", {"l1", "l1"}, {.params = {{"equation", "bk,bk->"}}})
        .add_operation("CellWiseSum", "t", {"s1", "s2"});
    const std::vector<std::string> ps = {"W_l1", "B_l1"};
    const auto plain = run(bd, false, x, ps), fused = run(bd, true, x, ps);
    REQUIRE(plain.out.at("t").size() == 1);
    CHECK(max_diff(plain.out, fused.out) <= 1e-4 * std::max(1.0, max_abs(plain.out)));
    CHECK(max_diff(plain.grad, fused.grad) <= 1e-4 * std::max(1.0, max_abs(plain.grad)));
}

TEST_CASE("CellWiseSum / HadamardProduct with zero or one operand: constant, or the operand itself", "[merge][jit][unary]") {
    const NoPointwise guard;
    const std::vector<std::string> ps = {"W_l1", "B_l1"};
    for (const char* kind : {"CellWiseSum", "HadamardProduct"}) {
        const bool sum = std::string(kind) == "CellWiseSum";
        {   // no operand: 0 for the sum, 1 for the product; read by an einsum that scales l1 by it
            auto bd = base(GradClip::off());
            lin(bd, "l1", 21);
            bd.add_operation(kind, "c", {}).add_operation("EinsteinSum", "t", {"l1", "c"}, {.params = {{"equation", "bk,->bk"}}});
            const auto plain = run(bd, false, x, ps), fused = run(bd, true, x, ps);
            INFO(kind << " with no operand");
            CHECK(has(fused.log, std::string("constant[") + kind + "] c = " + (sum ? "0" : "1")));
            CHECK(near(plain.out, fused.out));
            CHECK(near(plain.grad, fused.grad));
            if (sum) for (float v : fused.out.at("t")) CHECK(v == 0.f);
        }
        {   // one operand: the node is its operand (removed when read), values and gradients unchanged
            auto bd = base(GradClip::off());
            lin(bd, "l1", 21);
            bd.add_operation(kind, "u", {"l1"}).add_operation("ScalarAlgebra", "tail", {"u"}, {.params = {{"mode", "MUL"}, {"scalar", 2.0}}});
            const auto plain = run(bd, false, x, ps), fused = run(bd, true, x, ps);
            INFO(kind << " with one operand");
            CHECK(has(fused.log, std::string("identity[") + kind + "] u"));
            CHECK(near(plain.out, fused.out));
            CHECK(near(plain.grad, fused.grad));
        }
        {   // one operand, nobody reads it (a sink): kept
            auto bd = base(GradClip::off());
            lin(bd, "l1", 21);
            bd.add_operation(kind, "u", {"l1"});
            const auto plain = run(bd, false, x, ps), fused = run(bd, true, x, ps);
            CHECK_FALSE(has(fused.log, std::string("identity[") + kind));
            CHECK(near(plain.out, fused.out));
            CHECK(near(plain.grad, fused.grad));
        }
    }
}

TEST_CASE("0-D operands are ordinary scalars in CellWiseSum and HadamardProduct", "[merge][jit][unary]") {
    const NoPointwise guard;
    const std::vector<std::string> ps = {"W_l1", "B_l1"};
    for (const char* kind : {"CellWiseSum", "HadamardProduct"}) {
        auto bd = base(GradClip::off());
        lin(bd, "l1", 21);
        bd.add_operation("EinsteinSum", "s", {"l1"}, {.params = {{"equation", "bk->"}}})   // 0-D
            .add_operation("EinsteinSum", "q", {"l1", "l1"}, {.params = {{"equation", "bk,bk->"}}})   // 0-D
            .add_operation(kind, "t", {"s", "q"});
        const auto plain = run(bd, false, x, ps), fused = run(bd, true, x, ps);
        INFO(kind << " of two 0-D tensors");
        CHECK(plain.out.at("t").size() == 1);
        CHECK(near(plain.out, fused.out));
        CHECK(near(plain.grad, fused.grad));
    }
}

TEST_CASE("one-operand nodes under active clipping: removed only where the gradients stay exact", "[merge][jit][unary]") {
    const NoPointwise guard;
    const std::vector<std::string> ps = {"W_l1", "B_l1"};
    auto make = [&](const char* kind, int readers, const GradClip& clip) {
        auto bd = base(clip);
        lin(bd, "l1", 21);
        if (std::string(kind) == "EinsteinSum") bd.add_operation(kind, "u", {"l1"}, {.params = {{"equation", "bk->bk"}}});
        else bd.add_operation(kind, "u", {"l1"});
        for (int r = 0; r < readers; ++r)
            bd.add_operation("ScalarAlgebra", "p" + std::to_string(r), {"u"}, {.params = {{"mode", "MUL"}, {"scalar", 2.0 + r}}});
        return bd;
    };
    for (const char* kind : {"EinsteinSum", "CellWiseSum", "HadamardProduct"}) {
        INFO(kind);
        {   // default clip {2, 5}, one reader: exact -> removed
            auto bd = make(kind, 1, GradClip{});
            const auto plain = run(bd, false, x, ps), fused = run(bd, true, x, ps);
            CHECK(has(fused.log, std::string("identity[") + (std::string(kind) == "EinsteinSum" ? "einsum" : kind) + "] u"));
            CHECK(near(plain.grad, fused.grad));
        }
        {   // default clip, two readers: the sum of two clipped terms is clipped again by the node -> kept
            auto bd = make(kind, 2, GradClip{});
            const auto plain = run(bd, false, x, ps), fused = run(bd, true, x, ps);
            CHECK_FALSE(has(fused.log, "identity["));
            CHECK(near(plain.grad, fused.grad));
        }
        {   // node clip below the contribution clip: not idempotent -> kept
            auto bd = make(kind, 1, GradClip{5.0, 2.0});
            const auto plain = run(bd, false, x, ps), fused = run(bd, true, x, ps);
            CHECK_FALSE(has(fused.log, "identity["));
            CHECK(near(plain.grad, fused.grad));
        }
        {   // clipping off, two readers: removed
            auto bd = make(kind, 2, GradClip::off());
            const auto plain = run(bd, false, x, ps), fused = run(bd, true, x, ps);
            CHECK(has(fused.log, "identity["));
            CHECK(near(plain.grad, fused.grad));
        }
    }
}

TEST_CASE("einsum merges stop at csf::kMaxOps leaves", "[merge][jit][unary]") {
    constexpr int kChain = 9;   // X and 9 matrices: 10 leaves if everything were merged
    auto bd = base(GradClip::off());
    std::vector<std::string> ps;
    std::string prev = "X";
    for (int i = 1; i <= kChain; ++i) {
        const std::string w = "W" + std::to_string(i), e = "e" + std::to_string(i);
        bd.register_parameter(w, param(30 + i, {4, 4}, 0.3), {.requires_grad = true});
        bd.add_operation("EinsteinSum", e, {prev, w}, {.params = {{"equation", "ij,jk->ik"}}});
        ps.push_back(w);
        prev = e;
    }
    const auto plain = run(bd, false, x, ps), fused = run(bd, true, x, ps);
    CHECK(max_diff(plain.out, fused.out) <= 1e-4 * std::max(1.0, max_abs(plain.out)));
    CHECK(max_diff(plain.grad, fused.grad) <= 1e-4 * std::max(1.0, max_abs(plain.grad)));
    // a chain of k einsums has k + 1 leaves: no merged node may have more than csf::kMaxOps of them, so the 9 nodes need (at least) two merges
    std::size_t merges = 0;
    for (auto& l : fused.log)
        if (l.find("merge[Einsum]") != std::string::npos) {
            ++merges;
            const std::size_t members = 1 + static_cast<std::size_t>(std::count(l.begin(), l.end(), ','));
            CHECK(members + 1 <= static_cast<std::size_t>(csf::kMaxOps));
        }
    CHECK(merges >= 2);
}
