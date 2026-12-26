// emit.cpp - ModelConfig -> program text (see program.hpp). The inverse of lower.cpp: notation wherever lower.cpp reads it back as the same node, the call form otherwise.
#include <cctype>
#include <cmath>
#include <format>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include "logds/AGREE/language/program.hpp"
#include "logds/AGREE/utilities/catalog.hpp"
#include "common.hpp"

namespace logds::AGREE::lang {
namespace {

// how tightly an expression binds: the levels of the grammar's rules, loosest first
enum Level { kIf, kImpl, kOr, kAnd, kCmp, kAdd, kMul, kProd, kUnary, kPow, kPostfix, kAtom };
struct Text { std::string s; int level = kAtom; };
std::string wrap(const Text& t, int need) { return t.level >= need ? t.s : "(" + t.s + ")"; }
std::string number(double v) { return std::format("{}", v); }
// the cells of a parameter or state that the program shows, `C [1,h] := [0, 2.5, 0]`: a scalar, vector or matrix of at most 8 x 8 given in `data` (a file or a caller's tensor of that name comes first)
bool written_cells(const ModelConfig& c, const std::string& name, const IntShape& shape) {
    const auto d = c.data.find(name); if (d == c.data.end() || d->second.empty() || c.files.count(name) || c.tensors.count(name) || shape.size() > 2) return false;
    const std::size_t rows = d->second.size(), cols = d->second.front().size(); std::int64_t n = 1; for (auto e : shape) n *= e;
    if (!cols || rows > 8 || cols > 8 || static_cast<std::int64_t>(rows * cols) != n || (shape.size() == 2 && shape[0] != static_cast<std::int64_t>(rows)) || (shape.size() < 2 && rows > 1 && cols > 1)) return false;
    return std::all_of(d->second.begin(), d->second.end(), [&](const auto& r) { return r.size() == cols && std::all_of(r.begin(), r.end(), [](double v) { return std::isfinite(v); }); });
}

bool implicit_name(const std::string& n) {
    return n.size() > 2 && n[0] == '_' && n[1] == 'n' && std::all_of(n.begin() + 2, n.end(), [](unsigned char c) { return std::isdigit(c); });
}

class Emitter {
public:
    explicit Emitter(const ModelConfig& c) : c_(c) {
        for (auto& e : Catalog::instance().entries()) if (e.kind == CatalogKind::Operator) for (auto& p : e.params) defaults_[e.name][p.name] = p.default_text;
        for (auto& o : c_.operations) { op_[o.name] = &o; for (auto& i : o.inputs) ++uses_[i]; }
        for (auto& i : c_.inputs) { rank_[i.name] = i.shape.size(); if (i.shape.size() == 2 && i.shape[0] == Dim{std::int64_t{1}}) row_.insert(i.name); if (i.kind == InputKind::Sequence) seq_.insert(i.name); }
        auto fixed = [&](const std::string& n, const IntShape& s) { rank_[n] = s.size(); if (s.size() == 2 && s[0] == 1) row_.insert(n); };
        for (auto& p : c_.parameters) fixed(p.name, p.shape);
        for (auto& s : c_.states) fixed(s.name, s.shape);
        for (auto& o : c_.operations) {
            std::vector<std::optional<std::size_t>> in; for (auto& i : o.inputs) in.push_back(rank_of(i));
            if (auto r = rank_after(o.type, o.params, in)) rank_[o.name] = *r;
            if (o.inputs.size() == 1 && unary_elementwise(o.type) && row_.count(o.inputs[0])) row_.insert(o.name);
        }
        for (auto& f : c_.feedbacks) feedback_[f.state] = &f;
        regions();
        // referenced by name outside the expressions: these keep a statement of their own
        for (auto& l : c_.losses) { named_.insert(l.node); if (l.target) named_.insert(*l.target); }
        for (auto& o : c_.optimizers) named_.insert(o.minimize.begin(), o.minimize.end());
        for (auto* v : {&c_.outputs, &c_.tracked, &c_.record}) named_.insert(v->begin(), v->end());
        for (auto& f : c_.feedbacks) if (f.producer != f.state + "Next" || std::count_if(c_.feedbacks.begin(), c_.feedbacks.end(), [&](const FeedbackSpec& g) { return g.producer == f.producer; }) > 1) named_.insert(f.producer);
            else short_[f.producer] = f.state;
    }

    Emitted run() {
        out_ += "program " + (c_.name.empty() ? std::string("model") : c_.name) + ":\n";
        inputs(); par("par: ", c_.parameters); par("states: ", c_.states);
        for (auto& o : c_.operations) if (region_.at(o.name) < 0) statement(o, "");
        for (std::size_t g = 0; g < loops_.size(); ++g) loop(g);
        for (auto& o : c_.operations) if (region_.at(o.name) == kAfter) statement(o, "");
        tail();
        if (c_.operations.size() && std::any_of(c_.operations.begin(), c_.operations.end(), [&](const OpSpec& o) { return std::any_of(o.parents.begin(), o.parents.end(), [&](const std::string& p) { return std::find(o.inputs.begin(), o.inputs.end(), p) == o.inputs.end(); }); }))
            warnings_.push_back("a parent that is not an input is an ordering-only edge: a program has no notation for it");
        return {out_, warnings_};
    }

private:
    static constexpr int kAfter = 1 << 20;
    struct Loop { std::vector<const FeedbackSpec*> fb; bool fixpoint; int steps; double tol; int max_iter; };
    const ModelConfig& c_;
    std::string out_; std::vector<std::string> warnings_;
    std::map<std::string, std::map<std::string, std::string>> defaults_;
    std::map<std::string, const OpSpec*> op_;
    std::map<std::string, int> uses_, region_;                  // region: -1 before the loops, k = loop k, kAfter
    std::map<std::string, std::size_t> rank_;
    std::map<std::string, const FeedbackSpec*> feedback_;
    std::map<std::string, std::string> short_;                  // producer hNext -> state h (written `h[t] := ...`)
    std::set<std::string> row_, seq_, named_;
    std::vector<Loop> loops_;
    bool in_loop_ = false;

    std::optional<std::size_t> rank_of(const std::string& n) const { auto r = rank_.find(n); return r == rank_.end() ? std::nullopt : std::optional(r->second); }

    // ---- which operations belong to a loop: those between a state (or a sequence) and a producer; operations they need stay before it, operations that need them come after
    void regions() {
        for (auto& f : c_.feedbacks) {
            const LoopConfig d = c_.loop.value_or(LoopConfig{});
            Loop l; l.fixpoint = f.delay == 0 || (f.delay < 0 && d.mode == LoopMode::FixedPoint);
            l.steps = f.steps != -1 ? f.steps : d.steps; l.tol = f.tol != -1 ? f.tol : d.tol; l.max_iter = f.max_iter != -1 ? f.max_iter : d.max_iter;
            auto same = std::find_if(loops_.begin(), loops_.end(), [&](const Loop& x) { return x.fixpoint == l.fixpoint && (l.fixpoint ? x.tol == l.tol && x.max_iter == l.max_iter : x.steps == l.steps); });
            if (same == loops_.end()) { loops_.push_back(l); same = loops_.end() - 1; }
            same->fb.push_back(&f);
        }
        for (auto& o : c_.operations) region_[o.name] = -1;
        for (std::size_t g = 0; g < loops_.size(); ++g) {
            std::set<std::string> need; std::vector<std::string> todo;       // everything the producers of this loop depend on
            for (auto* f : loops_[g].fb) todo.push_back(f->producer);
            while (!todo.empty()) { auto n = todo.back(); todo.pop_back(); if (!op_.count(n) || !need.insert(n).second) continue; for (auto& i : op_[n]->inputs) todo.push_back(i); }
            std::set<std::string> changing; for (auto* f : loops_[g].fb) changing.insert(f->state);
            for (auto& o : c_.operations)
                if (need.count(o.name) && region_[o.name] == -1 && std::any_of(o.inputs.begin(), o.inputs.end(), [&](const std::string& i) { return changing.count(i) || (!loops_[g].fixpoint && seq_.count(i)); })) { region_[o.name] = static_cast<int>(g); changing.insert(o.name); }
        }
        for (auto& o : c_.operations)
            if (region_[o.name] == -1 && std::any_of(o.inputs.begin(), o.inputs.end(), [&](const std::string& i) { auto r = region_.find(i); return r != region_.end() && r->second >= 0; })) region_[o.name] = kAfter;
    }

    // ---- expressions
    bool is_default(const OpSpec& o, const std::string& key) const {
        const ParamValue* v = o.params.find(key); if (!v) return true;
        auto t = defaults_.find(o.type); if (t == defaults_.end()) return false;
        auto d = t->second.find(key); if (d == t->second.end()) return false;
        if (auto* x = std::get_if<std::int64_t>(&v->variant())) { try { return std::stod(d->second) == static_cast<double>(*x); } catch (...) { return false; } }
        return Catalog::param_of(key, *v).default_text == d->second;
    }
    bool only(const OpSpec& o, std::initializer_list<const char*> written) const {   // every parameter the notation does not write has its default
        for (auto& [k, _] : o.params.items()) if (!one_of(k, written) && !is_default(o, k)) return false;
        return true;
    }
    bool inlined(const std::string& n, int region) const {
        auto o = op_.find(n);
        if (o == op_.end() || !implicit_name(n) || named_.count(n)) return false;
        const auto u = uses_.find(n); const int r = region_.at(n);
        return u != uses_.end() && u->second == 1 && (r == region || r == -1);      // what does not depend on a loop may be written inside or after it
    }
    Text ref(const std::string& n, int region) {
        if (inlined(n, region)) return expression(*op_.at(n), region, false);
        if (auto f = feedback_.find(n); f != feedback_.end()) return {std::format("{}[t-{}]", n, std::max(1, f->second->delay)), kPostfix};
        if (auto s = short_.find(n); s != short_.end()) return region >= 0 && region != kAfter ? Text{s->second + "[t]", kPostfix} : Text{s->second, kAtom};
        if (seq_.count(n) && region >= 0 && region != kAfter) return {n + "[t]", kPostfix};
        return {n, kAtom};
    }
    static std::string value(const ParamValue& v) {
        struct V {
            std::string operator()(double d) const { return number(d); }
            std::string operator()(std::int64_t i) const { return std::to_string(i); }
            std::string operator()(bool b) const { return b ? "true" : "false"; }
            std::string operator()(const std::string& s) const { return "\"" + s + "\""; }
            std::string operator()(const std::vector<std::int64_t>& l) const { std::string s = "["; for (std::size_t i = 0; i < l.size(); ++i) s += (i ? "," : "") + std::to_string(l[i]); return s + "]"; }
        };
        return std::visit(V{}, v.variant());
    }
    Text call(const OpSpec& o, int region) {
        std::string s = o.type + "(";
        for (std::size_t i = 0; i < o.inputs.size(); ++i) s += (i ? ", " : "") + ref(o.inputs[i], region).s;
        bool first = true;
        for (auto& [k, v] : o.params.items()) { s += (first ? "; " : ", ") + k + "=" + value(v); first = false; }
        return {s + ")", kAtom};
    }
    static std::string braces(const std::vector<std::string>& l) { std::string s; for (auto& x : l) s += (s.empty() ? "" : ",") + x; return l.size() == 1 ? s : "{" + s + "}"; }
    static std::vector<std::string> axes(std::size_t n) { static const char* names = "ijklmnpqrsuvwabcdfgh"; std::vector<std::string> v; for (std::size_t i = 0; i < n; ++i) v.emplace_back(1, names[i % 20]); return v; }
    std::string indexed(const std::string& n, int region, const std::vector<std::string>& l) { std::string s; for (auto& x : l) s += (s.empty() ? "" : ",") + x; return wrap(ref(n, region), kPostfix) + "[" + s + "]"; }

    std::optional<Text> einsum(const OpSpec& o, int region, bool top, std::string& lhs) {
        if (o.inputs.size() < 2 || !only(o, {"equation"})) return std::nullopt;
        auto e = parse_equation(o.params.get_string("equation", "")); if (!e || e->in.size() != o.inputs.size()) return std::nullopt;
        std::vector<std::size_t> ranks; bool plain = true;
        for (std::size_t i = 0; i < e->in.size(); ++i) {
            if (e->in[i].empty()) return std::nullopt;
            for (char c : e->in[i]) if (!std::isalpha(static_cast<unsigned char>(c))) return std::nullopt;
            const auto r = rank_of(o.inputs[i]); if (r && *r != e->in[i].size()) return std::nullopt;
            plain = plain && r && *r <= 2; ranks.push_back(e->in[i].size());
        }
        if (plain) plain = text(canonical(*e)) == text(chain_equation(ranks));
        if (plain) {                                                                  // W h : plain juxtaposition
            std::string s; bool paren = false;
            for (auto& i : o.inputs) { const std::string f = wrap(ref(i, region), kPow); paren = paren || (!s.empty() && f[0] == '('); s += (s.empty() ? "" : " ") + f; }
            if (!paren || o.inputs.size() == 2) return Text{s, kProd};
        }
        std::string free, summed;
        for (auto& f : e->in) for (char c : f) { auto& where = e->out.find(c) != std::string::npos ? free : summed; if (where.find(c) == std::string::npos) where += c; }
        if (free.size() != e->out.size()) return std::nullopt;
        if (free != e->out) { if (!top) return std::nullopt; for (char c : e->out) lhs += (lhs.empty() ? "" : ",") + label(c, *e); lhs = "[" + lhs + "]"; }
        std::string s;
        if (!summed.empty()) { std::vector<std::string> l; for (char c : summed) l.push_back(label(c, *e)); s = "Σ_" + braces(l) + " "; }
        for (std::size_t i = 0; i < o.inputs.size(); ++i) { std::vector<std::string> l; for (char c : e->in[i]) l.push_back(label(c, *e)); s += (i ? " " : "") + indexed(o.inputs[i], region, l); }
        return Text{s, summed.empty() ? kProd : kUnary};
    }
    static std::string label(char c, const Equation& e) {                              // `t` is the time index
        if (c != 't') return std::string(1, c);
        for (char k = 'a'; k <= 'z'; ++k) { bool used = k == 't' || k == 'e'; for (auto& f : e.in) used = used || f.find(k) != std::string::npos; if (!used) return std::string(1, k); }
        return "axisT";
    }

    Text expression(const OpSpec& o, int region, bool top) { std::string none; Text t = expression(o, region, top, none); return t; }
    Text expression(const OpSpec& o, int region, bool top, std::string& lhs) {
        const std::string& T = o.type; const std::size_t n = o.inputs.size(); const auto& P = o.params;
        auto in = [&](std::size_t i, int need) { return wrap(ref(o.inputs[i], region), need); };
        auto operand = [&](std::size_t i, int need) { const Text t = ref(o.inputs[i], region); return wrap(t, t.level == kCmp ? kAdd : need); };      // (a < 1) ∧ b: the parentheses are for the reader
        auto binary = [&](const std::string& op, int level) { return Text{operand(0, level) + " " + op + " " + operand(1, level + 1), level}; };

        if (T == "EinsteinSum") { if (auto t = einsum(o, region, top, lhs)) return *t; return call(o, region); }
        if (T == "Linear" && n == 3 && only(o, {}) && row_.count(o.inputs[2]) && rank_of(o.inputs[0]) == 2 && rank_of(o.inputs[1]) == 2)
            return {in(0, kPow) + " " + in(1, kPow) + " + " + in(2, kMul), kAdd};
        if (T == "CellWiseSum" && n >= 2) {
            // X W + B with a row bias is read back as a Linear: a sum that is not one says so by name
            bool product = false, bias = false;
            for (auto& i : o.inputs) { bias = bias || row_.count(i); if (inlined(i, region)) product = product || matrix_product(*op_.at(i)); }
            if (product && bias) return call(o, region);
            std::string s;
            for (std::size_t i = 0; i < n; ++i) {
                const std::string f = in(i, kMul);
                if (i && f.size() > 1 && f[0] == '-' && !(std::isdigit(static_cast<unsigned char>(f[1])) || f[1] == '.')) s += " - " + f.substr(1);
                else s += (i ? " + " : "") + f;
            }
            return {s, kAdd};
        }
        if (T == "HadamardProduct" && n >= 2) { std::string s; for (std::size_t i = 0; i < n; ++i) s += (i ? " ⊙ " : "") + in(i, kProd); return {s, kMul}; }
        if (T == "ScalarAlgebra" && n == 1 && only(o, {"mode", "scalar", "lhs"})) {
            std::string m = P.get_string("mode", "MUL"); for (char& c : m) c = static_cast<char>(std::toupper(static_cast<unsigned char>(c)));
            const double s = P.get_double("scalar", 1.0); const bool l = P.get_bool("lhs", true);
            const Text x = ref(o.inputs[0], region);
            const bool sum = inlined(o.inputs[0], region) && op_.at(o.inputs[0])->type == "CellWiseSum" && x.level == kAdd;
            if (m == "MUL") {
                if (s == 1.0) return top && !inlined(o.inputs[0], region) && x.level == kAtom ? x : call(o, region);
                if (s == -1.0) return {"-" + wrap(x, kProd), kProd};
                return {number(s) + " · " + wrap(x, kProd), kMul};
            }
            if (s == 0.0) return call(o, region);
            if (m == "ADD") return {(sum ? x.s : wrap(x, kMul)) + " + " + number(s), kAdd};
            if (m == "SUB") return l ? Text{(sum ? x.s : wrap(x, kMul)) + " - " + number(s), kAdd} : Text{number(s) + " - " + wrap(x, kMul), kAdd};
        }
        if (n == 1 && only(o, {})) {
            if (T == "Square") return {in(0, kPostfix) + "²", kPow};
            if (T == "Sqrt") return {"√(" + in(0, kIf) + ")", kAtom};
            if (T == "Exp") return {"e^{" + in(0, kIf) + "}", kPow};
            if (T == "Exp2") return {"2^{" + in(0, kIf) + "}", kPow};
            if (T == "Log") return {"ln(" + in(0, kIf) + ")", kAtom};
            if (T == "Log2") return {"log₂(" + in(0, kIf) + ")", kAtom};
            if (T == "Log10") return {"log₁₀(" + in(0, kIf) + ")", kAtom};
            if (T == "Tanh") return {"tanh(" + in(0, kIf) + ")", kAtom};
            if (T == "Sigmoid") return {"σ(" + in(0, kIf) + ")", kAtom};
            if (T == "Abs") { const std::string x = in(0, kIf); if (x.find('|') == std::string::npos) return {"|" + x + "|", kAtom}; }
        }
        if (T == "Clip" && n == 1 && only(o, {"min_val", "max_val"})) return {"[" + in(0, kIf) + "]_{" + number(P.get_double("min_val", -1)) + "}^{" + number(P.get_double("max_val", 1)) + "}", kUnary};
        if (T == "Filter" && n == 1 && only(o, {"mode", "constant", "temperature"})) {
            std::string m = P.get_string("mode", ">"); if (m == "==") m = "=";
            return {in(0, kAdd) + " " + m + (is_default(o, "temperature") ? "" : "_{" + number(P.get_double("temperature", 0.1)) + "}") + " " + number(P.get_double("constant", 0)), kCmp};
        }
        if (n == 2 && only(o, {})) {
            if (T == "ProductAnd") return binary("∧_P", kAnd);
            if (T == "GoedelAnd") return binary("∧_G", kAnd);
            if (T == "LukasiewiczAnd") return binary("⊗", kAnd);
            if (T == "ProductOr") return binary("∨_P", kOr);
            if (T == "GoedelOr") return binary("∨_G", kOr);
        }
        if (T == "LukasiewiczOr" && n == 2 && only(o, {"eps"})) return binary(is_default(o, "eps") ? "⊕" : "⊕_{" + number(P.get_double("eps", 1e-4)) + "}", kOr);
        if (T == "Logical" && only(o, {"mode"})) {
            const std::string m = P.get_string("mode", "and");
            if (m == "not" && n == 1) return {"¬" + in(0, kUnary), kUnary};
            if (n == 2 && m == "and") return binary("∧", kAnd);
            if (n == 2 && m == "or") return binary("∨", kOr);
        }
        if (T == "AlternativeFuzzy" && n == 2 && only(o, {"t_norm", "op_type"})) {
            const std::string g = P.get_string("t_norm", "Product") == "Goedel" ? "_G" : "_P";
            return P.get_string("op_type", "AND") == "OR" ? binary("\\tilde\\vee" + g, kOr) : binary("\\tilde\\wedge" + g, kAnd);
        }
        if (T == "FuzzyImplication" && n == 2 && only(o, {"mode"})) return {in(0, kOr) + (P.get_string("mode", "Lukasiewicz") == "Goedel" ? " ⇒_G " : " ⇒_L ") + in(1, kImpl), kImpl};
        if (T == "Where" && n == 3 && only(o, {})) return {"if " + in(0, kImpl) + " then " + in(1, kImpl) + " else " + in(2, kImpl), kIf};
        if (T == "Aggregate" && n == 1 && only(o, {"mode", "retained_axes"})) {
            std::string m = P.get_string("mode", "SUM"); for (char& c : m) c = static_cast<char>(std::toupper(static_cast<unsigned char>(c)));
            const std::string sym = m == "PRODUCT" ? "Π" : m == "MAX" ? "max" : m == "MIN" ? "min" : "Σ";
            const auto keep = P.get_ints("retained_axes", {}); const auto r = rank_of(o.inputs[0]);
            if (keep.empty()) return {sym + " " + in(0, kPow), kUnary};
            if (r && std::is_sorted(keep.begin(), keep.end()) && keep.front() >= 0 && keep.back() < static_cast<std::int64_t>(*r) && keep.size() < *r) {
                const auto l = axes(*r); std::vector<std::string> red;
                for (std::size_t a = 0; a < *r; ++a) if (std::find(keep.begin(), keep.end(), static_cast<std::int64_t>(a)) == keep.end()) red.push_back(l[a]);
                return {sym + "_" + braces(red) + " " + indexed(o.inputs[0], region, l), kUnary};
            }
        }
        if (T == "LogicalQuantifier" && n == 1 && only(o, {"mode", "reduce_axes"})) {
            const auto red = P.get_ints("reduce_axes", {0}); const auto r = rank_of(o.inputs[0]);
            if (r && !red.empty() && std::is_sorted(red.begin(), red.end()) && red.front() >= 0 && red.back() < static_cast<std::int64_t>(*r)) {
                const auto l = axes(*r); std::vector<std::string> names; for (auto a : red) names.push_back(l[static_cast<std::size_t>(a)]);
                return {(P.get_string("mode", "AllCount") == "AllExist" ? "∃_" : "∀_") + braces(names) + " " + indexed(o.inputs[0], region, l), kUnary};
            }
        }
        if (T == "Permute" && n == 1 && top) {
            const auto perm = P.get_ints("permutation", {}); const auto l = axes(perm.size());
            if (!perm.empty() && !std::is_sorted(perm.begin(), perm.end()) && std::all_of(perm.begin(), perm.end(), [&](std::int64_t a) { return a >= 0 && a < static_cast<std::int64_t>(perm.size()); }) && (!rank_of(o.inputs[0]) || rank_of(o.inputs[0]) == perm.size())) {
                for (auto a : perm) lhs += (lhs.empty() ? "" : ",") + l[static_cast<std::size_t>(a)];
                lhs = "[" + lhs + "]"; return {indexed(o.inputs[0], region, l), kPostfix};
            }
        }
        if (T == "Slice" && n == 1 && only(o, {"dim", "start", "end"})) {
            const auto d = P.get_int("dim", 0), a = P.get_int("start", 0), b = P.get_int("end", 1);
            if (d >= 0 && a >= 0 && b >= 0) return {in(0, kPostfix) + std::format("[{}; {}:{}]", d, a, b), kPostfix};
        }
        return call(o, region);
    }

    // ---- sections
    static std::string shape_text(const Shape& s, bool sequence = false) {
        if (s.empty() && !sequence) return "float";
        std::string r = sequence ? "T" : "";
        for (auto& d : s) r += (r.empty() ? "" : ",") + (std::holds_alternative<std::string>(d) ? std::get<std::string>(d) : std::to_string(std::get<std::int64_t>(d)));
        return "[" + r + "]";
    }
    void section(const std::string& head, const std::vector<std::string>& items) {
        if (items.empty()) return;
        std::string pad(head.size(), ' ');
        for (std::size_t i = 0; i < items.size(); ++i) out_ += (i ? pad : head) + items[i] + (i + 1 == items.size() ? ";\n" : "\n");
    }
    void inputs() {
        std::vector<std::string> v;
        for (auto& i : c_.inputs) v.push_back((i.kind == InputKind::Sequence ? (i.requires_grad ? "grad sequence " : "sequence ") : "static ") + i.name + " " + shape_text(i.declared.empty() ? i.shape : i.declared, i.kind == InputKind::Sequence));
        // a target known only by its data is a tensor of the program too
        for (auto& l : c_.losses) if (l.target && !op_.count(*l.target) && !rank_.count(*l.target)) {
            rank_[*l.target] = 2; auto d = c_.data.find(*l.target);
            if (d == c_.data.end()) { warnings_.push_back("the target '" + *l.target + "' has no data and no declared shape"); v.push_back("static " + *l.target + " float"); }
            else v.push_back(std::format("static {} [{},{}]", *l.target, d->second.size(), d->second.empty() ? 0 : d->second[0].size()));
        }
        section("in: ", v);
    }
    template <class Spec> void par(const std::string& head, const std::vector<Spec>& ps) {
        std::vector<std::string> v;
        for (auto& p : ps) {
            std::string s = "zero "; const bool given = written_cells(c_, p.name, p.shape);
            if (given) s.clear();
            else if (p.init.type == "randn") { s = "rand "; if (p.init.seed) s += std::format("with seed {} ", *p.init.seed); if (p.init.scale != 1.0) s += "scale " + number(p.init.scale) + " "; }
            if constexpr (std::is_same_v<Spec, StateSpec>) { if (p.requires_grad) s += "grad "; } else if (!p.requires_grad) s += "gradless ";
            s += p.name + " " + shape_text(p.declared.empty() ? Shape(p.shape.begin(), p.shape.end()) : p.declared);
            if (given) {
                std::string m; const auto& cells = c_.data.at(p.name); const bool column = p.shape.size() < 2 && cells.size() > 1;      // a vector is written as one row
                for (auto& r : cells) { if (!m.empty()) m += column ? ", " : "; "; for (std::size_t j = 0; j < r.size(); ++j) m += (j ? ", " : "") + number(r[j]); }
                s += " := [" + m + "]";
            }
            v.push_back(s);
        }
        section(head, v);
    }
    void statement(const OpSpec& o, const std::string& indent) {
        const int region = region_.at(o.name);
        if (inlined(o.name, consumer_region(o.name))) return;                          // printed where it is used
        std::string lhs; const Text t = expression(o, region, true, lhs);
        if (auto s = short_.find(o.name); s != short_.end() && region >= 0 && region != kAfter) {
            std::string none; out_ += indent + s->second + "[t] := " + (lhs.empty() ? t.s : expression(o, region, false, none).s) + "\n"; return;
        }
        if (implicit_name(o.name) && !uses_.count(o.name) && !named_.count(o.name)) { std::string none; out_ += indent + expression(o, region, false, none).s + "\n"; return; }   // an expression nobody reads
        out_ += indent + o.name + lhs + " := " + t.s + "\n";
    }
    int consumer_region(const std::string& n) const { for (auto& o : c_.operations) for (auto& i : o.inputs) if (i == n) return region_.at(o.name); return -2; }
    void loop(std::size_t g) {
        const Loop& l = loops_[g]; const LoopConfig d = c_.loop.value_or(LoopConfig{});
        out_ += l.fixpoint ? "fixpoint " : "recurrent ";
        if (d.warm_start) out_ += "warm-start ";
        out_ += "loop";
        if (l.fixpoint) out_ += " tol " + number(l.tol) + std::format(" for steps {}", l.max_iter); else out_ += std::format(" for steps {}", std::max(0, l.steps));
        out_ += "\n";
        for (auto& o : c_.operations) if (region_.at(o.name) == static_cast<int>(g)) statement(o, "  ");
        for (auto* f : l.fb) if (!short_.count(f->producer)) out_ += "  " + f->state + "[t] := " + ref(f->producer, static_cast<int>(g)).s + "\n";
        out_ += std::string("end loop") + (d.throw_if_not_converged && l.fixpoint ? " throw @not converged" : "") + "\n";
    }
    std::string external(const std::string& n) const { auto s = short_.find(n); return s == short_.end() ? n : s->second; }      // a tensor named outside the body
    std::string list(const std::vector<std::string>& v) const { std::string s; for (auto& n : v) s += (s.empty() ? "" : ", ") + external(n); return s; }
    void tail() {
        std::vector<std::string> v;
        auto params = [](const std::vector<std::pair<std::string, std::string>>& ps) { std::string s; for (auto& [k, x] : ps) s += (s.empty() ? "{" : ", ") + k + "=" + x; return s.empty() ? s : s + "}"; };
        for (auto& o : c_.optimizers) {
            std::vector<std::string> nodes = o.minimize;
            if (c_.optimizers.size() == 1 && nodes.empty()) for (auto& l : c_.losses) if (std::find(nodes.begin(), nodes.end(), l.node) == nodes.end()) nodes.push_back(l.node);
            if (nodes.empty()) { warnings_.push_back("the optimizer " + o.id() + " minimises nothing: not written"); continue; }
            std::vector<std::pair<std::string, std::string>> ps; for (auto& [k, x] : o.params.named()) if (*x) ps.emplace_back(k, number(**x));
            v.push_back((o.name.empty() ? "" : o.name + " := ") + o.type + "(" + list(nodes) + ")" + params(ps));
        }
        for (auto& l : c_.losses) {
            std::vector<std::pair<std::string, std::string>> ps; for (auto& [k, x] : l.params.items()) ps.emplace_back(k, value(x));
            const std::string fmt = !l.input ? "" : *l.input == loss_coo::LossInput::Coo ? "coo " : *l.input == loss_coo::LossInput::Stream ? "stream " : "dense ";
            v.push_back(fmt + l.type + "(" + external(l.node) + (l.target ? ", " + *l.target : "") + ")" + params(ps));
        }
        for (auto& n : c_.outputs) v.push_back(external(n));
        for (std::size_t i = 0; i < v.size(); ++i) out_ += (i ? "     " : "out: ") + v[i] + "\n";
        const TrainingSpec& t = c_.training;
        std::string clip;
        if (c_.grad_clip) { auto side = [](double x) { return std::isinf(x) ? std::string("off") : number(x); }; clip = " grad clip contribution " + side(c_.grad_clip->contribution) + " node " + side(c_.grad_clip->node); }
        std::vector<std::string> tr = c_.tracked; for (auto& r : c_.record) if (std::find(tr.begin(), tr.end(), r) == tr.end()) tr.push_back(r);
        if (!c_.optimizers.empty() || !c_.losses.empty() || !clip.empty() || !tr.empty()) {
            out_ += std::format("training with {} steps", t.steps);
            if (t.log_every) out_ += std::format(" logging every {} steps", t.log_every);
            out_ += " max norm " + number(t.max_norm) + clip + "\n";
        }
        if (!tr.empty()) out_ += "track: " + list(tr) + "\n";
    }
};

const std::set<std::string>& reserved() {
    static const std::set<std::string> r = {"program", "in", "par", "states", "out", "track", "static", "sequence", "grad", "zero", "rand", "fixpoint", "recurrent", "loop", "end", "training", "if", "then", "else",
        "dense", "coo", "stream", "int", "float", "true", "false", "max", "min", "ln", "tanh", "e", "σ", "t", "with", "seed", "scale", "gradless", "tol", "for", "steps", "do", "throw", "logging", "every", "norm", "clip", "contribution", "node", "off", "inf"};
    return r;
}
std::string camel(const std::string& s) {
    std::string r; bool up = false;
    for (unsigned char c : s) {
        if (std::isalnum(c) || (c & 0x80)) { r += up && !r.empty() ? static_cast<char>(std::toupper(c)) : static_cast<char>(c); up = false; }
        else up = true;
    }
    if (r.empty() || std::isdigit(static_cast<unsigned char>(r[0]))) r = "x" + r;
    return r;
}

}  // namespace

std::map<std::string, std::string> camel_names(ModelConfig& c) {
    std::set<std::string> taken = reserved();
    for (auto& e : Catalog::instance().entries()) if (e.kind == CatalogKind::Operator) { taken.insert(e.name); taken.insert(e.aliases.begin(), e.aliases.end()); }
    std::map<std::string, int> uses; for (auto& o : c.operations) for (auto& i : o.inputs) ++uses[i];
    std::set<std::string> named; for (auto& l : c.losses) named.insert(l.node);
    for (auto& o : c.optimizers) named.insert(o.minimize.begin(), o.minimize.end());
    for (auto* v : {&c.outputs, &c.tracked, &c.record}) named.insert(v->begin(), v->end());
    for (auto& f : c.feedbacks) named.insert(f.producer);
    std::map<std::string, std::string> to;
    auto pick = [&](const std::string& n) {
        if (to.count(n)) return;
        std::string b = camel(n), r = b; if (taken.count(r)) { b += "Value"; r = b; }
        for (int k = 2; taken.count(r); ++k) r = b + std::to_string(k);
        taken.insert(r); to[n] = r;
    };
    auto good = [&](const std::string& n) { return camel(n) == n && !taken.count(n); };
    auto each = [&](auto&& f) {                                                        // names that are already right keep priority over renamed ones
        for (auto& i : c.inputs) f(i.name);
        for (auto& p : c.parameters) f(p.name);
        for (auto& s : c.states) f(s.name);
        for (auto& o : c.operations) if (!(implicit_name(o.name) && uses[o.name] <= 1 && !named.count(o.name))) f(o.name);
        for (auto& l : c.losses) if (l.target) f(*l.target);
        for (auto& [k, _] : c.data) f(k);
        for (auto& [k, _] : c.files) f(k);
    };
    each([&](const std::string& n) { if (good(n)) pick(n); });
    each([&](const std::string& n) { pick(n); });
    auto ren = [&](std::string& n) { if (auto f = to.find(n); f != to.end()) n = f->second; };
    auto all = [&](std::vector<std::string>& v) { for (auto& n : v) ren(n); };
    auto axis = [](Shape& sh) { for (auto& d : sh) if (auto* s = std::get_if<std::string>(&d)) *s = camel(*s); };
    { std::map<std::string, std::int64_t> ax; for (auto& [k, v] : c.axes) ax[camel(k)] = v; c.axes = std::move(ax); }
    for (auto& i : c.inputs) { ren(i.name); axis(i.shape); axis(i.declared); }
    for (auto& p : c.parameters) { ren(p.name); axis(p.declared); }
    for (auto& s : c.states) { ren(s.name); axis(s.declared); }
    for (auto& o : c.operations) { ren(o.name); all(o.inputs); all(o.parents); }
    for (auto& f : c.feedbacks) { ren(f.state); ren(f.producer); }
    for (auto& l : c.losses) { ren(l.node); if (l.target) ren(*l.target); }
    for (auto& o : c.optimizers) all(o.minimize);
    { std::set<std::string> ids; for (auto& o : c.optimizers) if (!o.name.empty()) { std::string b = camel(o.name); if (reserved().count(b)) b += "Optimizer"; std::string n = b; for (int k = 2; !ids.insert(n).second; ++k) n = b + std::to_string(k); if (n != o.name) to["optimizer " + o.name] = n; o.name = n; } }
    all(c.outputs); all(c.tracked); all(c.record); ren(c.training.watch);
    std::map<std::string, std::vector<std::vector<double>>> data; for (auto& [k, v] : c.data) { std::string n = k; ren(n); data.emplace(n, std::move(v)); }
    c.data = std::move(data);
    { std::map<std::string, std::string> f; for (auto& [k, v] : c.files) { std::string n = k; ren(n); f.emplace(n, v); } c.files = std::move(f); }
    { std::map<std::string, TensorValue> f; for (auto& [k, v] : c.tensors) { std::string n = k; ren(n); f.emplace(n, std::move(v)); } c.tensors = std::move(f); }
    if (!c.name.empty()) { c.name = camel(c.name); if (reserved().count(c.name)) c.name += "Model"; }
    for (auto it = to.begin(); it != to.end();) it = it->first == it->second ? to.erase(it) : std::next(it);
    return to;
}

std::map<std::string, std::string> fold_names(ModelConfig& c) {
    std::map<std::string, int> uses, produces; std::set<std::string> taken, named;
    for (auto& i : c.inputs) taken.insert(i.name);
    for (auto& p : c.parameters) taken.insert(p.name);
    for (auto& s : c.states) taken.insert(s.name);
    for (auto& o : c.operations) { taken.insert(o.name); for (auto& i : o.inputs) ++uses[i]; }
    for (auto& f : c.feedbacks) ++produces[f.producer];
    for (auto& l : c.losses) { named.insert(l.node); if (l.target) named.insert(*l.target); }
    for (auto& o : c.optimizers) named.insert(o.minimize.begin(), o.minimize.end());
    for (auto* v : {&c.outputs, &c.tracked, &c.record}) named.insert(v->begin(), v->end());
    if (!c.training.watch.empty()) named.insert(c.training.watch);
    std::map<std::string, std::string> to; int k = 0;
    for (auto& f : c.feedbacks) if (produces[f.producer] == 1 && f.producer != f.state + "Next" && !taken.count(f.state + "Next")) { to[f.producer] = f.state + "Next"; taken.insert(f.state + "Next"); }
    for (auto& o : c.operations) {
        if (implicit_name(o.name) || uses[o.name] != 1 || named.count(o.name) || produces.count(o.name)) continue;
        std::string n; do n = "_n" + std::to_string(++k); while (taken.count(n));
        taken.insert(n); to[o.name] = n;
    }
    auto ren = [&](std::string& n) { if (auto f = to.find(n); f != to.end()) n = f->second; };
    auto all = [&](std::vector<std::string>& v) { for (auto& n : v) ren(n); };
    for (auto& o : c.operations) { ren(o.name); all(o.inputs); all(o.parents); }
    for (auto& f : c.feedbacks) ren(f.producer);
    for (auto& l : c.losses) ren(l.node);
    for (auto& o : c.optimizers) all(o.minimize);
    all(c.outputs); all(c.tracked); all(c.record); ren(c.training.watch);
    return to;
}

Emitted to_program(const ModelConfig& c) { return Emitter(c).run(); }

void carry_over(const ModelConfig& from, ModelConfig& to) {
    for (auto& [k, v] : from.axes) to.axes.emplace(k, v);          // the sizes given with the program win
    auto written = [&](const std::string& n) {          // cells the text would show: when it does not give them, they were taken out of it
        for (auto& p : to.parameters) if (p.name == n) return written_cells(from, n, p.shape);
        for (auto& s : to.states) if (s.name == n) return written_cells(from, n, s.shape);
        return false;
    };
    for (auto& [n, cells] : from.data) if (!written(n)) to.data.emplace(n, cells);
    to.backend = from.backend; to.files = from.files; to.tensors = from.tensors; to.outputs_dir = from.outputs_dir; to.training.jit = from.training.jit; to.training.train = from.training.train; to.training.save_every = from.training.save_every; to.save = from.save; to.resume = from.resume; to.dot = from.dot;
    to.training.watch = from.training.watch; to.training.progress = from.training.progress;
    std::set<std::string> inputs; for (auto& i : from.inputs) inputs.insert(i.name);       // a loss target declared by the program only to have a name stays data, not an input of the graph
    std::set<std::string> read; for (auto& o : to.operations) read.insert(o.inputs.begin(), o.inputs.end());
    std::erase_if(to.inputs, [&](const InputSpec& i) { return !inputs.count(i.name) && !read.count(i.name) && (from.data.count(i.name) || from.files.count(i.name)) && std::any_of(to.losses.begin(), to.losses.end(), [&](const LossSpec& l) { return l.target == i.name; }); });
}

std::shared_ptr<ModelConfig> load_model(const std::string& path, const std::map<std::string, std::int64_t>& dims, Sizes when) {
    if (!path.ends_with(".agree")) return ModelConfig::from_file(path, when);
    std::ifstream f(path); if (!f) throw std::invalid_argument("cannot read " + path);
    std::stringstream ss; ss << f.rdbuf(); Program p = compile(ss.str(), dims, when);
    if (p.ok()) return p.config;
    std::string msg = path + " does not compile:"; for (auto& d : p.diagnostics) msg += std::format("\n  {}:{} {}", d.line, d.column + 1, d.message);
    throw std::invalid_argument(msg);
}

}  // namespace logds::AGREE::lang
