// test_language.cpp - the program language: text -> ModelConfig. The notation -> node contract is gui/language/NOTATION.md.
#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_string.hpp>
#include <algorithm>
#include <filesystem>
#include <fstream>
#include <sstream>
#include "logds/AGREE/computation_graph/components/losses/loss_value.hpp"
#include "logds/AGREE/computation_graph/operands/data/npy_io.hpp"
#include "logds/AGREE/grad_engine/config.hpp"
#include "logds/AGREE/language/program.hpp"
#include <yaml-cpp/yaml.h>

using namespace logds::AGREE;
using lang::compile;
using Ints = std::vector<std::int64_t>;

namespace {
const OpSpec* find_op(const ModelConfig& c, const std::string& name) { for (auto& o : c.operations) if (o.name == name) return &o; return nullptr; }
std::string diag(const lang::Program& p) { std::string s; for (auto& d : p.diagnostics) s += std::format("{}:{} {}\n", d.line, d.column, d.message); return s; }
const std::string kHead = "program t:\nin: static A [i,j] static B [j,k] static v [i] static w [i] static c [i,j];\n";
}  // namespace

TEST_CASE("index notation is an EinsteinSum, a sum over one tensor an Aggregate, a reordered assignment a Permute", "[language]") {
    auto p = compile(kHead + "Y[i,k] := Σ_j A[i,j] B[j,k]\nZ := Σ_{i,j} A[i,j]\nM := max_i A[i,j]\nQ[j,i] := A[i,j]\nS := Σ_j A[i,j]\n");
    INFO(diag(p)); REQUIRE(p.ok()); const auto& c = *p.config;
    auto* y = find_op(c, "Y"); REQUIRE(y); CHECK(y->type == "EinsteinSum"); CHECK(y->inputs == std::vector<std::string>{"A", "B"}); CHECK(y->params.get_string("equation", "") == "ij,jk->ik");
    auto* z = find_op(c, "Z"); REQUIRE(z); CHECK(z->type == "Aggregate"); CHECK(z->params.get_string("mode", "") == "SUM"); CHECK(z->params.get_ints("retained_axes", {9}).empty());
    auto* m = find_op(c, "M"); REQUIRE(m); CHECK(m->params.get_string("mode", "") == "MAX"); CHECK(m->params.get_ints("retained_axes", {}) == std::vector<std::int64_t>{1});
    auto* q = find_op(c, "Q"); REQUIRE(q); CHECK(q->type == "Permute"); CHECK(q->params.get_ints("permutation", {}) == std::vector<std::int64_t>{1, 0});
    auto* s = find_op(c, "S"); REQUIRE(s); CHECK(s->params.get_ints("retained_axes", {}) == std::vector<std::int64_t>{0});
}

TEST_CASE("an expression is composed into implicit nodes, the outermost one takes the assigned name", "[language]") {
    auto p = compile(kHead + "L := Σ (v - w)² + 2 · Σ_i v[i]\n");
    INFO(diag(p)); REQUIRE(p.ok()); const auto& c = *p.config;
    auto* l = find_op(c, "L"); REQUIRE(l); CHECK(l->type == "CellWiseSum"); CHECK(l->inputs.size() == 2);
    int implicit = 0; for (auto& o : c.operations) if (o.name.rfind("_n", 0) == 0) ++implicit;
    CHECK(implicit >= 4);                                                         // v - w, the square, the first Σ, the second Σ and the scalar product
    const auto sq = std::count_if(c.operations.begin(), c.operations.end(), [](const OpSpec& o) { return o.type == "Square"; });
    CHECK(sq == 1);
}

TEST_CASE("scalars, elementwise products, comparisons and logic", "[language]") {
    auto p = compile(kHead + "a := v ⊙ w\nb := v + 1.5\nc2 := 2 · v\nd := v > 0.5\ne2 := d ∧_P (w < 0.2) ∨_G ¬d\nf := if d then v else w\nh := [v]_{-1}^{1}\nk := e^v + 2^w + √v + |v| + ln v\n");
    INFO(diag(p)); REQUIRE(p.ok()); const auto& c = *p.config;
    CHECK(find_op(c, "a")->type == "HadamardProduct");
    auto* b = find_op(c, "b"); CHECK(b->type == "ScalarAlgebra"); CHECK(b->params.get_string("mode", "") == "ADD"); CHECK(b->params.get_double("scalar", 0) == 1.5);
    CHECK(find_op(c, "c2")->params.get_string("mode", "") == "MUL");
    auto* d = find_op(c, "d"); CHECK(d->type == "Filter"); CHECK(d->params.get_string("mode", "") == ">"); CHECK(d->params.get_double("constant", 0) == 0.5);
    CHECK(find_op(c, "e2")->type == "GoedelOr");
    CHECK(find_op(c, "f")->type == "Where");
    auto* h = find_op(c, "h"); CHECK(h->type == "Clip"); CHECK(h->params.get_double("min_val", 0) == -1); CHECK(h->params.get_double("max_val", 0) == 1);
    CHECK(find_op(c, "k")->type == "CellWiseSum");
}

TEST_CASE("call form: parameters after the semicolon, checked against the catalogue", "[language]") {
    auto p = compile(kHead + "Y := EinsteinSum(A, B; equation=\"ij,jk->ik\", engine=\"auto\")\nR := ReLU(A)\nG := Aggregate(A; mode=MAX, retained_axes=[0])\n");
    INFO(diag(p)); REQUIRE(p.ok()); CHECK(find_op(*p.config, "Y")->params.get_string("engine", "") == "auto"); CHECK(find_op(*p.config, "R")->type == "ReLU");
    auto bad = compile(kHead + "Y := Aggregate(A; mode=MEDIAN)\n"); CHECK(!bad.ok()); CHECK(diag(bad).find("not a choice") != std::string::npos);
    bad = compile(kHead + "Y := Aggregate(A; nope=1)\n"); CHECK(diag(bad).find("no parameter 'nope'") != std::string::npos);
    bad = compile(kHead + "Y := EinsteinSum(A, B)\n"); CHECK(diag(bad).find("'equation' is required") != std::string::npos);
    bad = compile(kHead + "Y := Frobnicate(A)\n"); CHECK(diag(bad).find("unknown operator") != std::string::npos);
}

TEST_CASE("a recurrence with a time index, states, a sequence, out and training", "[language]") {
    std::ifstream f(std::string(LOGDS_LANG_EXAMPLES) + "/rnn.agree"); std::stringstream ss; ss << f.rdbuf();
    auto p = compile(ss.str(), {{"h", 4}, {"m", 3}, {"T", 6}});
    INFO(diag(p)); REQUIRE(p.ok()); const auto& c = *p.config;
    CHECK(p.name == "rnn");
    REQUIRE(c.inputs.size() == 2); CHECK(c.inputs[0].name == "x"); CHECK(c.inputs[0].kind == InputKind::Sequence);
    REQUIRE(c.parameters.size() == 3); CHECK(c.parameters[0].init.type == "randn"); CHECK(*c.parameters[0].init.seed == 3u);
    REQUIRE(c.states.size() == 1); REQUIRE(c.feedbacks.size() == 1);
    CHECK(c.feedbacks[0].state == "h"); CHECK(c.feedbacks[0].producer == "hNext"); CHECK(c.feedbacks[0].delay == 1); CHECK(c.feedbacks[0].steps == 5);
    REQUIRE(c.loop); CHECK(c.loop->mode == LoopMode::Recurrence);
    REQUIRE(c.optimizers.size() == 1); CHECK(c.optimizers[0].type == "AdamW"); CHECK(*c.optimizers[0].params.lr == 0.01); CHECK(c.optimizers[0].minimize == std::vector<std::string>{"loss"});
    REQUIRE(c.losses.size() == 1); CHECK(c.losses[0].type == "huber"); CHECK(*c.losses[0].target == "target");
    CHECK(c.training.steps == 200); CHECK(c.training.log_every == 10); CHECK(c.training.max_norm == 1.0);
    REQUIRE(c.grad_clip); CHECK(c.grad_clip->contribution == 1.0); CHECK(std::isinf(c.grad_clip->node));
    CHECK(c.tracked == std::vector<std::string>{"y", "loss"});
}

TEST_CASE("errors are diagnostics with a position", "[language]") {
    auto p = compile("program b:\nloss := (x +\n"); CHECK(!p.ok()); CHECK(p.diagnostics[0].line >= 2);
    p = compile(kHead + "Y := A B C\n"); CHECK(!p.ok());
    p = compile(kHead + "Y := nothing + A\n"); CHECK(diag(p).find("'nothing' is not defined") != std::string::npos);
    p = compile(kHead + "Y[k,i] := Σ_j A[i,j] B[j,k]\nY2 := h[t]\n"); CHECK(!p.ok());
    p = compile(kHead + "Y := v / w\nZ := Y + v\nout: AdamW(Z)\n"); REQUIRE(p.diagnostics.size() == 1); CHECK(p.diagnostics[0].node == "Y");       // the cause only
    p = compile("program z:\npar: zero W [n,n];\nY := W\n"); CHECK(diag(p).find("size of the axis 'n'") != std::string::npos);
}

TEST_CASE("names have no underscore: `_` only starts a subscript", "[language]") {
    auto p = compile("program u:\nin: static my_x [i,j];\n"); REQUIRE(!p.ok()); CHECK(diag(p).find("cannot contain '_'") != std::string::npos);
    p = compile(kHead + "M := max_i A[i,j]\nout: AdamW(M){weight_decay=0.1}\n     cross_entropy(M, A)\n"); INFO(diag(p)); REQUIRE(p.ok());   // the engine's own names keep theirs
    CHECK(p.config->losses[0].type == "cross_entropy"); CHECK(*p.config->optimizers[0].params.weight_decay == 0.1);
}

TEST_CASE("X W + B is one Linear node when B is a row bias", "[language]") {
    const std::string head = "program l:\nin: static X [b,2];\npar: rand W [2,3]\n     zero B [1,3]\n     zero M [4,3];\n";
    auto one = [&](const std::string& e) { auto p = compile(head + "Y := " + e + "\n"); INFO(diag(p)); REQUIRE(p.ok()); return p.config->operations; };
    for (auto* e : {"X W + B", "B + X W", "Σ_j X[b,j] W[j,k] + B"}) { auto o = one(e); INFO(e); REQUIRE(o.size() == 1); CHECK(o[0].type == "Linear"); CHECK(o[0].name == "Y"); CHECK(o[0].inputs == std::vector<std::string>{"X", "W", "B"}); }
    auto o = one("tanh(X W + B)"); REQUIRE(o.size() == 2); CHECK(o[0].type == "Linear");
    o = one("X W - B"); REQUIRE(o.size() == 2); CHECK(o[1].type == "Linear");              // the bias is -B
    o = one("X W + M"); REQUIRE(o.size() == 2); CHECK(o[1].type == "CellWiseSum");         // M is not a bias
}

TEST_CASE("a minus between two terms is a subtraction, never a product with a negated factor", "[language]") {
    auto p = compile(kHead + "Y := v - w\nZ := -v w\nN := 2 · A - 1\n"); INFO(diag(p)); REQUIRE(p.ok());
    auto* y = find_op(*p.config, "Y"); CHECK(y->type == "CellWiseSum"); CHECK(y->inputs[0] == "v"); CHECK(find_op(*p.config, y->inputs[1])->params.get_double("scalar", 0) == -1.0);
    auto* z = find_op(*p.config, "Z"); CHECK(z->type == "ScalarAlgebra"); CHECK(find_op(*p.config, z->inputs[0])->inputs == std::vector<std::string>{"v", "w"});       // -(v w)
    auto* n = find_op(*p.config, "N"); CHECK(n->params.get_string("mode", "") == "SUB"); CHECK(find_op(*p.config, n->inputs[0])->params.get_double("scalar", 0) == 2.0);
    p = compile(kHead + "S := A[0; 1:3]\n"); REQUIRE(p.ok()); REQUIRE(p.config->operations.size() == 1); CHECK(p.config->operations[0].type == "Slice");
}

TEST_CASE("division: by a number only", "[language]") {
    auto p = compile(kHead + "Y := v / 4\n"); REQUIRE(p.ok()); CHECK(find_op(*p.config, "Y")->params.get_double("scalar", 0) == 0.25);
    for (auto* e : {"v / w", "1 / v"}) { p = compile(kHead + "Y := " + e + "\n"); REQUIRE(!p.ok()); CHECK(diag(p).find("division by a tensor is not defined") != std::string::npos); CHECK(p.diagnostics[0].node == "Y"); CHECK(p.diagnostics[0].line == 3); }
}

TEST_CASE("the left-hand side orders the product, subtraction is SUB, delays may exceed one", "[language]") {
    auto p = compile(kHead + "Y[k,i] := Σ_j A[i,j] B[j,k]\nD := v - 2\nE := 1 - v\n"); INFO(diag(p)); REQUIRE(p.ok());
    CHECK(find_op(*p.config, "Y")->params.get_string("equation", "") == "ij,jk->ki"); CHECK(p.config->operations.size() == 3);
    CHECK(find_op(*p.config, "D")->params.get_string("mode", "") == "SUB"); CHECK(find_op(*p.config, "E")->params.get_bool("lhs", true) == false);
    p = compile("program d:\nstates: rand h [3];\nrecurrent loop for steps 4\n  h[t] := tanh(h[t-1] + 0.5 · h[t-3])\nend loop\n"); INFO(diag(p)); REQUIRE(p.ok());
    REQUIRE(p.config->feedbacks.size() == 2); CHECK(p.config->feedbacks[0].delay == 1); CHECK(p.config->feedbacks[1].delay == 3); CHECK(p.config->feedbacks[1].producer == "hNext");
    p = compile("program d:\nstates: rand h [3];\nrecurrent loop for steps 4\n  h[t] := tanh(h[t-2])\nend loop\n"); REQUIRE(p.ok()); REQUIRE(p.config->feedbacks.size() == 1); CHECK(p.config->feedbacks[0].delay == 2); CHECK(p.config->states.size() == 1);
}

namespace {
// a graph as text that does not depend on the numbering of implicit nodes, on the letters of an equation or on whether a default is written
std::string shape_of_graph(const ModelConfig& c) {
    std::map<std::string, std::map<std::string, std::string>> def; for (auto& e : Catalog::instance().entries()) for (auto& p : e.params) def[e.name][p.name] = p.default_text;
    std::map<std::string, std::string> key; std::string out;
    for (auto& o : c.operations) {
        std::string k = o.type + "(";
        for (auto& i : o.inputs) k += (key.count(i) ? key[i] : i) + ",";
        auto ps = def[o.type];
        for (auto& [n, v] : o.params.items()) ps[n] = v.to_string();
        if (o.type == "EinsteinSum") { std::string seen, e; for (char ch : ps["equation"]) { if (!std::isalpha(static_cast<unsigned char>(ch))) { if (ch != ' ') e += ch; continue; } auto q = seen.find(ch); if (q == std::string::npos) { q = seen.size(); seen += ch; } e += static_cast<char>('a' + q); } ps["equation"] = e; }
        for (auto& [n, v] : ps) k += ";" + n + "=" + v;
        key[o.name] = (o.name[0] == '_' ? "" : o.name + ":") + k + ")";
    }
    std::vector<std::string> all; for (auto& [_, k] : key) all.push_back(k); std::sort(all.begin(), all.end());
    for (auto& k : all) out += k + "\n";
    return out;
}
// configuration -> program -> configuration, and once more: the same graph, and a stable text
void round_trip(ModelConfig c) {
    lang::camel_names(c); const auto e = lang::to_program(c); INFO(e.source); CHECK(e.warnings.empty());
    auto p = compile(e.source, c.axes); INFO(diag(p)); REQUIRE(p.ok()); lang::carry_over(c, *p.config);
    const std::string a = shape_of_graph(c), b = shape_of_graph(*p.config);
    CHECK(a == b);
    CHECK(lang::to_program(*p.config).source == e.source);
    auto y = ModelConfig::from_yaml(p.config->to_yaml()); CHECK(y->to_yaml() == p.config->to_yaml());
    auto j = ModelConfig::from_yaml(p.config->to_json()); CHECK(j->to_yaml() == p.config->to_yaml());
}
std::string config_dir() { const std::string e = LOGDS_LANG_EXAMPLES; return e.substr(0, e.find("/python/")) + "/config/"; }
}  // namespace

TEST_CASE("YAML files and programs convert into each other without changing the graph", "[language]") {
    for (auto* f : {"model.yaml", "recurrence.yaml", "fixed_point.yaml"}) { INFO(f); round_trip(*ModelConfig::from_file(config_dir() + f)); }
    for (auto* f : {"rnn", "fixpoint", "einsum_ops", "two_optimizers"}) {
        INFO(f); auto p = lang::load_model(std::string(LOGDS_LANG_EXAMPLES) + "/" + f + ".agree", {{"h", 4}, {"m", 3}, {"T", 6}, {"n", 3}}); round_trip(*p);
    }
}

TEST_CASE("every notation survives the round trip", "[language]") {
    for (auto* e : {"2 · (v + w)", "(v + w) ⊙ v ⊙ w", "-v + w - 3", "3 - (v - w)", "(v + 1) + 2", "e^{v + w} + 2^v", "√(v²) + |v - w|", "[v + w]_{-1}^{2} ⊙ v", "(v > 0.5) ∧_P (w <_{0.3} 0.2)", "v ⊗ w ⊕ v", "v ⊕_{0.01} (w ⊕ v)",
                    "¬(v > 0) ∨ (w > 0)", "v ⇒_L w ⇒_G v", "if v > 0 then v else w", "∀_j (A[i,j] > 0)", "∃_i (A[i,j] > 0)", "max_j A[i,j]", "Π A", "Σ (v - w)²", "A[1; 0:2]", "A (B + B)", "A B + A B", "Σ_{i,j} A[i,j] c[i,j]", "A[i,j] c[i,j]",
                    "v \\tilde\\wedge_G w", "v \\tilde\\vee_P w", "Softmax(A; axis=-1)", "LeakyReLU(A; alpha=0.2)", "Stack(v, w; axis=0)", "Reshape(A; new_shape=[2,3])", "ln(σ(v)) + log₂ w + log₁₀ w", "0.5 · A B", "(A B)²", "Σ_j A[i,j]² + v", "v w"}) {
        auto p = compile(kHead + "Y := " + e + "\n"); INFO(e); INFO(diag(p)); REQUIRE(p.ok()); round_trip(*p.config);
    }
}

namespace {
struct Trained { std::map<std::string, std::vector<float>> values; std::vector<double> first, last; };
// trains with the pipeline's own trainer and returns the final parameters and the values of `watch` at the first and last step
Trained train(std::shared_ptr<ModelConfig> c, const std::vector<std::string>& watch) {
    c->training.progress = false; Trained r; std::ostringstream os;
    dispatch_backend("std", [&]<class B>() {
        using A = typename B::tensor_type;
        run_from_config<B>(c, os, [&](std::size_t step, GradientTape<A>& t, const std::vector<double>&) {
            for (auto& w : watch) { const double v = t.backend()->sum_all(value_of(t.tensor(w))); if (step == 0) r.first.push_back(v); if (step + 1 == c->training.steps) r.last.push_back(v); }
            if (step + 1 == c->training.steps) for (auto& p : c->parameters) r.values[p.name] = t.backend()->to_vector(t.tensor(p.name).data);
        });
    });
    return r;
}
const std::string kTwo = "program two:\nin: static X [b,2];\npar: rand with seed 1 W [2,3]\n     rand with seed 2 V [2,3];\nlossA := Σ (X W - 1)²\nlossB := Σ (X V + 1)²\n";
const std::vector<std::vector<double>> kX = {{1, 2}, {0.5, -1}, {-0.3, 0.7}};
}  // namespace

TEST_CASE("a compiled program trains: the losses go down", "[language]") {
    auto p = compile(kTwo + "out: AdamW(lossA, lossB){lr=0.05}\ntraining with 200 steps\n"); INFO(diag(p)); REQUIRE(p.ok()); p.config->data["X"] = kX;
    const auto r = train(p.config, {"lossA", "lossB"}); CHECK(r.last[0] < 0.5 * r.first[0]); CHECK(r.last[1] < 0.5 * r.first[1]);
    std::ifstream f(std::string(LOGDS_LANG_EXAMPLES) + "/rnn.agree"); std::stringstream ss; ss << f.rdbuf();
    auto q = compile(ss.str(), {{"h", 4}, {"m", 3}}); INFO(diag(q)); REQUIRE(q.ok());
    q.config->data["x"] = {{1, 0, .5}, {0, 1, .2}, {.3, .3, 0}, {1, 1, 1}, {0, .5, 0}}; q.config->data["target"] = {{.1, -.2, .3, .05}};
    const auto s = train(q.config, {"loss"}); CHECK(s.last[0] < 0.5 * s.first[0]);
}

TEST_CASE("several optimizers: each minimises its own tensors", "[language]") {
    auto of = [&](const std::string& out) { auto p = compile(kTwo + "out: " + out + "\ntraining with 40 steps\n"); INFO(diag(p)); REQUIRE(p.ok()); p.config->data["X"] = kX; return p.config; };
    auto both = of("AdamW(lossA){lr=0.05}\n     SGDMomentum(lossB){lr=0.01}"); REQUIRE(both->optimizers.size() == 2); CHECK(both->to_yaml().find("optimizers:") != std::string::npos);
    const auto r = train(both, {"lossA", "lossB"}), a = train(of("AdamW(lossA){lr=0.05}\n     still := AdamW(lossB){lr=0}"), {}), b = train(of("AdamW(lossA){lr=0}\n     SGDMomentum(lossB){lr=0.01}"), {});
    CHECK(r.values.at("W") == a.values.at("W")); CHECK(r.values.at("V") == b.values.at("V"));        // independent losses: neither optimizer touches the other's parameters
    CHECK(r.last[0] < r.first[0]); CHECK(r.last[1] < r.first[1]);

    // a shared parameter: each optimizer steps with the gradient of its own loss, both taken before any update. Plain SGD twice = SGD on the sum.
    const std::string sh = "program s:\nin: static X [b,2];\npar: rand with seed 1 W [2,3];\nlossA := Σ (X W - 1)²\nlossB := Σ (X W + 1)²\n", hp = "{lr=0.0001, momentum=0, weight_decay=0}", tr = "\ntraining with 5 steps max norm 1000000 grad clip contribution off node off\n";
    auto two = compile(sh + "out: SGDMomentum(lossA)" + hp + "\n     other := SGDMomentum(lossB)" + hp + tr), sum = compile(sh + "out: SGDMomentum(lossA, lossB)" + hp + tr); INFO(diag(two)); REQUIRE(two.ok()); REQUIRE(sum.ok());
    two.config->data["X"] = sum.config->data["X"] = kX; const auto x = train(two.config, {}).values.at("W"), y = train(sum.config, {}).values.at("W");
    for (std::size_t i = 0; i < x.size(); ++i) CHECK(std::fabs(x[i] - y[i]) < 1e-5f);

    auto bad = compile(kTwo + "out: AdamW(lossA)\n     Lion(lossA)\n     mae(lossB, X)\n"); CHECK(diag(bad).find("no optimizer minimises 'lossB'") != std::string::npos);
}

TEST_CASE("the value of every loss is the function its gradient differentiates", "[language]") {
    dispatch_backend("std", [&]<class B>() {
        using A = typename B::tensor_type; B b; const IntShape sh{3, 2};
        const std::vector<float> p = {0.3f, 0.8f, 0.55f, 0.2f, 0.7f, 0.4f}, t = {1, 0, 0, 1, 1, 0};
        int seen = 0;
        for (auto& e : Catalog::instance().entries()) {
            if (e.kind != CatalogKind::Loss) continue;
            INFO(e.name); ++seen; auto f = LossRegistry<A>::instance().create(e.name, {}); REQUIRE(f);
            const A target = b.from_vector(t, sh); const auto g = b.to_vector(f->backward(b.from_vector(p, sh), &target, b));
            for (std::size_t i = 0; i < p.size(); ++i) {
                auto up = p, dn = p; up[i] += 1e-2f; dn[i] -= 1e-2f;
                const auto hi = loss_value(e.name, f->effective_params(), up, t, 2), lo = loss_value(e.name, f->effective_params(), dn, t, 2); REQUIRE(hi); REQUIRE(lo);
                CHECK(std::fabs((*hi - *lo) / (double(up[i]) - dn[i]) - g[i]) < 2e-2 * (1 + std::fabs(g[i])));
            }
        }
        CHECK(seen == 8);
    });
}

TEST_CASE("an optimizer is identified by its name, not by its type", "[language]") {
    auto p = compile(kTwo + "out: fast := AdamW(lossA){lr=0.05}\n     slow := AdamW(lossB){lr=0.001}\ntraining with 30 steps\n"); INFO(diag(p)); REQUIRE(p.ok());
    REQUIRE(p.config->optimizers.size() == 2); CHECK(p.config->optimizers[1].id() == "slow"); CHECK(p.config->optimizers[1].type == "AdamW"); round_trip(*p.config);
    CHECK(p.config->to_yaml().find("{name: slow, type: AdamW") != std::string::npos);
    CHECK(diag(compile(kTwo + "out: AdamW(lossA)\n     AdamW(lossB)\n")).find("a second AdamW needs a name") != std::string::npos);
    CHECK(diag(compile(kTwo + "out: s := AdamW(lossA)\n     s := Lion(lossB)\n")).find("already exists") != std::string::npos);
    CHECK_THROWS(ModelConfig::from_yaml("optimizers: [{name: AdamW}, {name: AdamW}]")); CHECK(ModelConfig::from_yaml("optimizer: {name: Lion}")->optimizers[0].type == "Lion");

    // stop and resume: the two states come back by name, even when the file lists the optimizers in another order; the result is the uninterrupted run
    p.config->data["X"] = kX; auto with = [&](std::size_t steps, const std::string& save, const std::string& resume) { auto c = std::make_shared<ModelConfig>(*p.config); c->training.steps = steps; c->save = save; c->resume = resume; return c; };
    std::filesystem::create_directories("out"); const auto whole = train(with(30, "", ""), {}); train(with(15, "out/two.yaml", ""), {}); auto rest = with(30, "", "out/two.yaml"); std::swap(rest->optimizers[0], rest->optimizers[1]);
    const auto r = train(rest, {}); CHECK(r.values.at("W") == whole.values.at("W")); CHECK(r.values.at("V") == whole.values.at("V"));
}

TEST_CASE("named axes keep their names; constants take their cells from the data section", "[language]") {
    auto p = compile("program a:\nin: static X [b,m];\npar: rand W [m,h]\n     zero gradless C [1,h];\nY := X W + C\n", {{"m", 2}, {"h", 3}}); INFO(diag(p)); REQUIRE(p.ok());
    CHECK(p.config->parameters[0].shape == IntShape{2, 3}); const auto y = p.config->to_yaml(); CHECK(y.find("axes: {h: 3, m: 2}") != std::string::npos); CHECK(y.find("shape: [m, h]") != std::string::npos); CHECK(y.find("shape: [b, m]") != std::string::npos);
    CHECK(lang::to_program(*p.config).source.find("W [m,h]") != std::string::npos); round_trip(*p.config);
    auto q = ModelConfig::from_yaml(y); CHECK(q->parameters[0].shape == IntShape{2, 3}); q->axes["h"] = 5; CHECK(ModelConfig::from_yaml(q->to_yaml())->parameters[0].shape == IntShape{2, 5});      // one change resizes every tensor that uses the axis
    CHECK_THROWS(ModelConfig::from_yaml("parameters: [{name: W, shape: [h, 2]}]"));

    p.config->data["X"] = {{0, 0}}; p.config->data["C"] = {{1, 2, 3}}; p.config->optimizers.clear(); std::vector<float> out; std::ostringstream os;
    dispatch_backend("std", [&]<class B>() { using A = typename B::tensor_type; run_from_config<B>(p.config, os, [&](std::size_t, GradientTape<A>& t, const std::vector<double>&) { out = t.backend()->to_vector(value_of(t.tensor("Y"))); }); });
    CHECK(out == std::vector<float>{1, 2, 3});
    p.config->data["C"] = {{1, 2}}; CHECK_THROWS(dispatch_backend("std", [&]<class B>() { run_from_config<B>(p.config, os); }));
}

TEST_CASE("a file with one operation per node opens as composed expressions", "[language]") {
    auto c = ModelConfig::from_file(config_dir() + "recurrence.yaml"); lang::camel_names(*c); lang::fold_names(*c); const auto e = lang::to_program(*c); INFO(e.source);
    CHECK(e.source.find("  hs[t] := tanh(hs[t-1] W + Xs[t] U)\n") != std::string::npos); CHECK(e.source.find("track: hs\n") != std::string::npos); round_trip(*c);
    // the same line with the parentheses written out is the same graph
    const std::string line = "hs[t] := tanh(hs[t-1] W + Xs[t] U)"; std::string src = e.source; src.replace(src.find(line), line.size(), "hs[t] :=  tanh((hs[t-1] W) + (Xs[t] U))");
    auto p = compile(src); INFO(diag(p)); REQUIRE(p.ok()); CHECK(shape_of_graph(*p.config) == shape_of_graph(*c));

    // folding changes names only: training the folded model gives the same parameters
    auto plain = ModelConfig::from_file(config_dir() + "model.yaml"); lang::camel_names(*plain); plain->training.steps = 50; plain->training.watch.clear(); auto folded = std::make_shared<ModelConfig>(*plain); lang::fold_names(*folded);
    CHECK(lang::to_program(*folded).source.find("SigmoidOutput := σ(SharedLinear WSigmoid + ZeroBias2D)") != std::string::npos);
    CHECK(train(plain, {}).values == train(folded, {}).values);
}

namespace {
std::map<std::string, std::vector<float>> returned(std::shared_ptr<ModelConfig> c) {
    std::map<std::string, std::vector<float>> r; std::ostringstream os; c->training.progress = false;
    dispatch_backend("std", [&]<class B>() { B b; for (auto& [n, v] : run_from_config<B>(c, os)) r[n] = b.to_vector(v); });
    return r;
}
}  // namespace

TEST_CASE("any tensor can be returned, also one in the middle of the graph and also when the JIT fuses around it", "[language]") {
    const std::string src = "program o:\nin: static X [b,2];\npar: rand with seed 1 W [2,3]\n     zero B [1,3];\nlin := X W + B\nh := tanh(lin)\nloss := Σ (h - 0.5)²\nout: AdamW(loss){lr=0.05}\n     lin\n     h\n     W\ntraining with 20 steps\n";
    auto p = compile(src); INFO(diag(p)); REQUIRE(p.ok()); CHECK(p.config->outputs == std::vector<std::string>{"lin", "h", "W"}); p.config->data["X"] = kX;
    auto jit = std::make_shared<ModelConfig>(*p.config); jit->training.jit = true; jit->outputs_dir = "out/returned";
    const auto a = returned(p.config), b = returned(jit); REQUIRE(a.size() == 3); CHECK(a == b);
    for (std::size_t i = 0; i < a.at("h").size(); ++i) CHECK(std::fabs(a.at("h")[i] - std::tanh(a.at("lin")[i])) < 1e-6f);        // both from the same, final parameters
    const auto file = load_tensor_file("out/returned/lin.npy", Shape{"b", 3}); CHECK(file.shape == IntShape{3, 3}); CHECK(file.values() == a.at("lin"));
}

TEST_CASE("training the compiled graph gives the parameters of the plain one", "[language]") {
    auto same = [&](std::shared_ptr<ModelConfig> c) { auto j = std::make_shared<ModelConfig>(*c); j->training.jit = true; CHECK(train(c, {}).values == train(j, {}).values); };
    auto m = ModelConfig::from_file(config_dir() + "model.yaml"); m->training.steps = 60; same(m);
    auto p = compile(kTwo + "out: fast := AdamW(lossA){lr=0.05}\n     slow := AdamW(lossB){lr=0.001}\ntraining with 30 steps\n"); p.config->data["X"] = kX; same(p.config);
    auto r = lang::load_model(std::string(LOGDS_LANG_EXAMPLES) + "/rnn.agree", {{"h", 4}, {"m", 3}}); r->training.steps = 20;
    r->data["x"] = {{1, 0, .5}, {0, 1, .2}, {.3, .3, 0}, {1, 1, 1}, {0, .5, 0}}; r->data["target"] = {{.1, -.2, .3, .05}}; same(r);
}

TEST_CASE("inputs from tensor files: dense and sparse .npy, coordinate CSV, or the calling program", "[language]") {
    namespace fs = std::filesystem; fs::create_directories("out/files"); const std::string d = "out/files/";
    const std::vector<float> x = {1, 0, 0, -2.5f, 0, 3, 0, 0};                       // [4,2]
    save_tensor_file(d + "x.npy", {4, 2}, x); save_tensor_file(d + "x.csv", {4, 2}, x);
    { const std::vector<std::int64_t> ij = {0, 0, 1, 1, 2, 1}; const std::vector<float> v = {1, -2.5f, 3}; coo::save_coo(d + "xs", coo::Coo::from_triplets({4, 2}, ij.data(), v.data(), 3)); }
    for (std::string f : {"x.npy", "xs", "xs.vals.npy"}) { INFO(f); const auto t = load_tensor_file(d + f, Shape{"b", 2}); CHECK(t.shape == IntShape{4, 2}); CHECK(t.values() == x); }
    CHECK(load_tensor_file(d + "x.csv", Shape{4, 2}).values() == x); CHECK(load_tensor_file(d + "x.csv", Shape{"b", 2}).shape == IntShape{3, 2});       // a CSV shows only the cells it has
    CHECK_THROWS(load_tensor_file(d + "x.npy", Shape{4, 3})); CHECK_THROWS(load_tensor_file(d + "x.csv", Shape{2, 2})); CHECK_THROWS(load_tensor_file(d + "none.npy", Shape{4, 2}));
    { std::ofstream(d + "bad.csv") << "0,0,1\n1,oops,2\n"; } try { load_tensor_file(d + "bad.csv", Shape{4, 2}); FAIL("accepted"); } catch (const std::invalid_argument& e) { CHECK(std::string(e.what()).find("line 2") != std::string::npos); }

    auto p = compile("program f:\nin: static X [4,2];\npar: rand with seed 1 W [2,3];\nY := X W\nloss := Σ Y²\nout: AdamW(loss){lr=0.01}\n     Y\ntraining with 5 steps\n"); REQUIRE(p.ok());
    auto with = [&](auto&& f) { auto c = std::make_shared<ModelConfig>(*p.config); f(*c); return returned(c).at("Y"); };
    const auto y = with([&](ModelConfig& c) { c.data["X"] = {{1, 0}, {0, -2.5}, {0, 3}, {0, 0}}; });
    CHECK(y == with([&](ModelConfig& c) { c.files["X"] = d + "x.npy"; })); CHECK(y == with([&](ModelConfig& c) { c.tensors["X"] = TensorValue{{4, 2}, x, nullptr}; }));
    for (std::string f : {"xs", "x.csv"}) { const auto s = with([&](ModelConfig& c) { c.files["X"] = d + f; }); for (std::size_t i = 0; i < y.size(); ++i) CHECK(std::fabs(s[i] - y[i]) < 1e-5f); }     // the sparse kernels sum in another order
    auto c = std::make_shared<ModelConfig>(*p.config); c->files["X"] = "x.npy"; { std::ofstream(d + "m.yaml") << c->to_yaml(); } auto l = ModelConfig::from_file(d + "m.yaml"); CHECK(returned(l).at("Y") == y);                  // a path in a YAML file is relative to it
    auto z = std::make_shared<ModelConfig>(*p.config); z->files["X"] = d + "x.npy"; save_tensor_file(d + "w.npy", {2, 3}, {0, 0, 0, 0, 0, 0}); z->files["W"] = d + "w.npy"; z->optimizers.clear(); CHECK(returned(z).at("Y") == std::vector<float>(12, 0.f));     // first values of a parameter
}

TEST_CASE("testing runs the saved model forward and changes nothing; a stopped run leaves a model to continue from", "[language]") {
    auto p = compile(kTwo + "out: AdamW(lossA, lossB){lr=0.05}\n     lossA\n     W\ntraining with 40 steps\n"); INFO(diag(p)); REQUIRE(p.ok()); p.config->data["X"] = kX; std::filesystem::create_directories("out");
    auto with = [&](auto&& f) { auto c = std::make_shared<ModelConfig>(*p.config); f(*c); return c; };
    const auto trained = returned(with([&](ModelConfig& c) { c.save = "out/model.yaml"; }));
    for (bool jit : {false, true}) { const auto t = returned(with([&](ModelConfig& c) { c.training.train = false; c.training.jit = jit; c.resume = "out/model.yaml"; })); CHECK(t == trained); }
    const auto fresh = returned(with([&](ModelConfig& c) { c.training.train = false; })), again = returned(with([&](ModelConfig& c) { c.training.train = false; })); CHECK(fresh == again); CHECK(fresh.at("W") != trained.at("W")); CHECK(fresh.at("lossA")[0] > trained.at("lossA")[0]);

    // stopped after 15 steps, the model is saved there; continuing gives the uninterrupted run
    auto c = with([&](ModelConfig& c) { c.save = "out/stopped.yaml"; c.training.progress = false; }); int n = 0; std::ostringstream os;
    dispatch_backend("std", [&]<class B>() { run_from_config<B>(c, os, nullptr, [&] { return n++ == 15; }); });
    CHECK(YAML::LoadFile("out/stopped.yaml")["step"].as<int>() == 15); CHECK(returned(with([&](ModelConfig& c) { c.resume = "out/stopped.yaml"; })) == trained);

    // dumped while training
    auto every = with([&](ModelConfig& c) { c.save = "out/every.yaml"; c.training.save_every = 10; }); std::vector<int> seen; every->training.progress = false;
    dispatch_backend("std", [&]<class B>() { using A = typename B::tensor_type; run_from_config<B>(every, os, [&](std::size_t s, GradientTape<A>&, const std::vector<double>&) { if (s == 25) seen.push_back(YAML::LoadFile("out/every.yaml")["step"].as<int>()); }); }); CHECK(seen == std::vector<int>{20});

    // a recurrence saves and loads too, and a model without one of the parameters is refused
    auto r = lang::load_model(std::string(LOGDS_LANG_EXAMPLES) + "/rnn.agree", {{"h", 4}, {"m", 3}}); r->training.steps = 10; r->outputs = {"y"}; r->data["x"] = {{1, 0, .5}, {0, 1, .2}, {.3, .3, 0}, {1, 1, 1}, {0, .5, 0}}; r->data["target"] = {{.1, -.2, .3, .05}};
    auto s = std::make_shared<ModelConfig>(*r); s->save = "out/rnn.yaml"; const auto y = returned(s); auto t = std::make_shared<ModelConfig>(*r); t->training.train = false; t->resume = "out/rnn.yaml"; CHECK(returned(t) == y);
    CHECK_THROWS(returned(with([&](ModelConfig& c) { c.training.train = false; c.resume = "out/rnn.yaml"; })));
}

TEST_CASE("cells written in the program", "[language]") {
    using namespace logds::AGREE;
    const std::string src = "program cells:\nin: static X [b,2];\npar: M := [1, 2; -3, 4.5e-1]\n     gradless C [1,h] := [0,\n 2.5]\n     v [h] := [7, 8]\n     zero W [2,h];\nY := X M + C\nZ := (Y W) v\nout: Z\n";
    const auto p = lang::compile(src, {{"h", 2}});
    for (auto& d : p.diagnostics) UNSCOPED_INFO(d.line << ":" << d.column << " " << d.message);
    REQUIRE(p.ok());
    CHECK(p.config->data.at("M") == std::vector<std::vector<double>>{{1, 2}, {-3, 0.45}}); CHECK(p.config->data.at("C") == std::vector<std::vector<double>>{{0, 2.5}});
    CHECK(p.config->parameters[0].shape == IntShape{2, 2}); CHECK(p.config->parameters[0].requires_grad); CHECK_FALSE(p.config->parameters[1].requires_grad); CHECK(p.config->parameters[2].shape == IntShape{2});
    const auto e = lang::to_program(*p.config);                                            // and back, names of the axes kept
    CHECK(e.source.find("M [2,2] := [1, 2; -3, 0.45]") != std::string::npos); CHECK(e.source.find("gradless C [1,h] := [0, 2.5]") != std::string::npos); CHECK(e.source.find("v [h] := [7, 8]") != std::string::npos);
    CHECK(lang::compile(e.source, {{"h", 2}}).config->to_yaml() == p.config->to_yaml());

    auto edited = lang::compile("program cells:\nin: static X [b,2];\npar: zero M [2,2];\nY := X M\nout: Y\n");          // cells taken out of the text are gone; what the text cannot show stays
    REQUIRE(edited.ok()); ModelConfig from = *p.config; from.data["X"] = {{1, 2}}; lang::carry_over(from, *edited.config);
    CHECK_FALSE(edited.config->data.count("M")); CHECK(edited.config->data.count("X"));

    CHECK(lang::compile("program a:\npar: M := [1, 2; 3];\nY := M\nout: Y\n").diagnostics.at(0).message.find("row 2 of 'M' has 1 numbers") != std::string::npos);
    CHECK(lang::compile("program a:\npar: M [3,1] := [1, 2];\nY := M\nout: Y\n").diagnostics.at(0).message.find("the numbers given are 1 x 2") != std::string::npos);
}

TEST_CASE("a test runs without the target of a loss written as an expression", "[language]") {
    using namespace logds::AGREE;
    const auto p = lang::compile("program t:\nin: static X [b,2] static y [b,1];\npar: W := [1; 2];\nz := X W\nloss := Σ (z - y)²\nout: AdamW(loss){lr=0.1}\n  z\ntraining with 3 steps\ntrack: loss, z\n");
    for (auto& d : p.diagnostics) UNSCOPED_INFO(d.line << ":" << d.column << " " << d.message);
    REQUIRE(p.ok()); auto c = p.config; c->training.progress = false; c->tensors["X"] = {.shape = {2, 2}, .dense = {1, 1, 0, 3}, .sparse = nullptr};
    std::ostringstream log; CHECK_THROWS(run_from_config<StdBackend>(c, log));                 // training needs it
    c->training.train = false; const auto r = run_from_config<StdBackend>(c, log); CHECK(StdBackend().to_vector(r.at("z")) == std::vector<float>{3, 6});
    CHECK(c->operations.size() > 1);                                                             // the caller's model is not changed
    c->outputs = {"loss"}; CHECK_THROWS_WITH(run_from_config<StdBackend>(c, log), Catch::Matchers::ContainsSubstring("needs the input 'y'"));
}

TEST_CASE("a sum over a product of any number of indexed tensors is ONE EinsteinSum, however it is bracketed", "[language]") {
    const std::string head = "program t:\nin: static A [i,k] static B [k,l] static C [l,j] static S [n,n];\n";
    for (const char* e : {"Σ_{k,l} A[i,k] B[k,l] C[l,j]", "Σ_k A[i,k] Σ_l B[k,l] C[l,j]", "Σ_l (Σ_k A[i,k] B[k,l]) C[l,j]", "Σ_k Σ_l (A[i,k] B[k,l]) C[l,j]", "Σ_{k,l} A B C", "\\sum_{k,l} A[i,k] B[k,l] C[l,j]"}) {
        auto p = compile(head + "Y := " + e + "\n"); INFO(e); INFO(diag(p)); REQUIRE(p.ok());
        REQUIRE(p.config->operations.size() == 1); CHECK(p.config->operations[0].type == "EinsteinSum");
        CHECK(p.config->operations[0].params.get_string("equation", "") == "ik,kl,lj->ij"); round_trip(*p.config);
    }
    auto p = compile(head + "t := Σ_n S[n,n]\n"); INFO(diag(p)); REQUIRE(p.ok()); CHECK(find_op(*p.config, "t")->params.get_string("equation", "") == "nn->"); round_trip(*p.config);
    p = compile(head + "R := Σ_i A[i,k] Σ_i A[i,k]\n"); INFO(diag(p)); REQUIRE(p.ok());     // the inner i is its own index
    CHECK(find_op(*p.config, "R")->params.get_string("equation", "") == "ab,cb->b"); round_trip(*p.config);
    p = compile(head + "c := A = 1\n"); INFO(diag(p)); REQUIRE(p.ok()); CHECK(find_op(*p.config, "c")->params.get_string("mode", "") == "="); round_trip(*p.config);
}

TEST_CASE("tensors written out, values as indices and as operator lists", "[language]") {
    const std::string matrix = "program t:\nin: static h int;\nA := \\begin{bmatrix}\n1 & 2 & 3 \\\\\n4 & 5 & 6\n\\end{bmatrix};\n";
    auto p = compile(matrix + "v := [h,0];\nw := [A[v], A[v+1]];\n"); INFO(diag(p)); REQUIRE(p.ok()); const auto& c = *p.config;
    REQUIRE(c.data.count("A")); CHECK(c.data.at("A") == std::vector<std::vector<double>>{{1, 2, 3}, {4, 5, 6}});
    CHECK(find_op(c, "v")->type == "Stack"); CHECK(find_op(c, "w")->type == "Stack");
    CHECK(std::count_if(c.operations.begin(), c.operations.end(), [](const OpSpec& o) { return o.type == "GatherNd"; }) == 2);
    round_trip(c);
    p = compile("program t:\nA := [1,2,3; 4,5,6]\nr := A[1]\ns := [3,2]\nk := 4\nq := Reshape(A; new_shape=s)\nf := Reshape(A; new_shape=[k, 2])\no := OneHot(s; depth=k)\nP := [[1,0];[0,1]]\n");
    INFO(diag(p)); REQUIRE(p.ok()); const auto& d = *p.config;
    CHECK(d.data.at("P") == std::vector<std::vector<double>>{{1, 0}, {0, 1}}); CHECK(find_op(d, "q")->params.get_ints("new_shape", {}) == Ints{3, 2});
    CHECK(find_op(d, "f")->params.get_ints("new_shape", {}) == Ints{4, 2}); CHECK(find_op(d, "o")->params.get_int("depth", 0) == 4);
    // an axis name stays an axis label, even next to a tensor of the same name; a named size used as a value is a number
    p = compile("program t:\nin: static W [h,m] static x [m];\nstates: zero h [h];\nrecurrent loop\nh[t] := tanh(Σ_m W[h,m] x[m] + h[t-1])\nend loop\n", {{"h", 2}, {"m", 3}});
    INFO(diag(p)); REQUIRE(p.ok()); CHECK(std::none_of(p.config->operations.begin(), p.config->operations.end(), [](const OpSpec& o) { return o.type == "GatherNd"; }));
    p = compile("program t:\nin: static W [h,m];\nv := [h, 0]\n", {{"h", 2}}); INFO(diag(p)); REQUIRE(p.ok()); CHECK(p.config->data.at("v") == std::vector<std::vector<double>>{{2, 0}});
    for (auto [body, what] : {std::pair{"w = [1]\n", ":="}, {"A := [1,2;3,4]\nb := A[2,0]\n", "not a position"}, {"A := [1,2;3]\n", "row 2"}, {"v := [1,0]\nA := [1,2;3,4]\nb := A[v,1]\n", "stands alone"}}) {
        auto bad = compile(std::string("program t:\n") + body); INFO(body); CHECK(!bad.ok()); CHECK(diag(bad).find(what) != std::string::npos);
    }
}

TEST_CASE("sums over tensors of any rank, and index lists that mix axis names and values", "[language]") {
    const std::string head = "program t:\nin: static A [i,j,k] static B [j,k,t,q] static C [q,n] static h int;\n";
    auto p = compile(head + "Z := \\sum_{j} A[i,j,k] B[j,k,t,q] C[q,5]\n"); INFO(diag(p)); REQUIRE(p.ok());
    CHECK(find_op(*p.config, "Z")->params.get_string("equation", "") == "ijk,jktq,q->iktq");
    auto types = [](const ModelConfig& c) { std::vector<std::string> r; for (auto& o : c.operations) r.push_back(o.type); return r; };
    CHECK(types(*p.config) == std::vector<std::string>{"Slice", "Squeeze", "EinsteinSum"}); round_trip(*p.config);
    p = compile(head + "y := A[i,h,k]\n"); INFO(diag(p)); REQUIRE(p.ok()); CHECK(types(*p.config) == std::vector<std::string>{"Permute", "Reshape", "GatherNd"});
    for (auto [body, what] : {std::pair{"y := A[i,0]\n", "covers 2 axes"}, {"y := C[q,-1]\n", "not a position"}}) {
        auto bad = compile(head + body); INFO(body); INFO(diag(bad)); CHECK(!bad.ok()); CHECK(diag(bad).find(what) != std::string::npos);
    }
}
