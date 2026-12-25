// test_language.cpp - the program language: text -> ModelConfig. The notation -> node contract is gui/language/NOTATION.md.
#include <catch2/catch_test_macros.hpp>
#include <algorithm>
#include <fstream>
#include <sstream>
#include "logds/AGREE/language/program.hpp"

using namespace logds::AGREE;
using lang::compile;

namespace {
const OpSpec* find_op(const ModelConfig& c, const std::string& name) { for (auto& o : c.operations) if (o.name == name) return &o; return nullptr; }
std::string diag(const lang::Program& p) { std::string s; for (auto& d : p.diagnostics) s += std::format("{}:{} {}\n", d.line, d.column, d.message); return s; }
const std::string kHead = "program t:\nin: static A [i,j] static B [j,k] static v [i] static w [i] static c [i,j];\n";
}  // namespace

TEST_CASE("index notation is an EinsteinSum, a sum over one tensor an Aggregate, a reordered assignment a Permute", "[language]") {
    auto p = compile(kHead + "Y[i,k] := Σ_j A[i,j] B[j,k]\nZ := Σ_{i,j} A[i,j]\nM := max _i A[i,j]\nQ[j,i] := A[i,j]\nS := Σ_j A[i,j]\n");
    INFO(diag(p)); REQUIRE(p.ok()); const auto& c = *p.config;
    auto* y = find_op(c, "Y"); REQUIRE(y); CHECK(y->type == "EinsteinSum"); CHECK(y->inputs == std::vector<std::string>{"A", "B"}); CHECK(y->params.get_string("equation", "") == "ab,bc->ac");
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
    CHECK(c.feedbacks[0].state == "h"); CHECK(c.feedbacks[0].producer == "h_next"); CHECK(c.feedbacks[0].delay == 1); CHECK(c.feedbacks[0].steps == 5);
    REQUIRE(c.loop); CHECK(c.loop->mode == LoopMode::Recurrence);
    CHECK(c.optimizer.name == "AdamW"); CHECK(*c.optimizer.params.lr == 0.01); CHECK(c.minimize == std::vector<std::string>{"loss"});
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
    p = compile("program z:\npar: zero W [n,n];\nY := W\n"); CHECK(diag(p).find("size of the axis 'n'") != std::string::npos);
}
