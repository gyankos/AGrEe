// common.hpp - facts shared by the two directions of the language (lower.cpp: text -> ModelConfig, emit.cpp: ModelConfig -> text), so that what one prints the other reads back as the same graph.
#pragma once
#include <algorithm>
#include <optional>
#include <set>
#include <string>
#include <vector>
#include "logds/AGREE/data/model_config.hpp"

namespace logds::AGREE::lang {

inline bool one_of(const std::string& s, std::initializer_list<const char*> l) { return std::any_of(l.begin(), l.end(), [&](const char* x) { return s == x; }); }
// one input, applied cell by cell: the output has the input's axes
inline bool unary_elementwise(const std::string& t) {
    return one_of(t, {"Abs", "Square", "Sqrt", "Exp", "Exp2", "Log", "Log2", "Log10", "Tanh", "Sigmoid", "ReLU", "LeakyReLU", "GELU", "SiLU", "Logit", "Softmax", "Clip", "ScalarAlgebra", "Filter"});
}
// the subscripts of the factors and of the output of "ab,bc->ac"; nullopt without an explicit output
struct Equation { std::vector<std::string> in; std::string out; };
inline std::optional<Equation> parse_equation(const std::string& eq) {
    Equation e; std::string t; for (char c : eq) if (c != ' ') t += c;
    const auto ar = t.find("->"); if (ar == std::string::npos) return std::nullopt;
    e.out = t.substr(ar + 2); std::string cur;
    for (std::size_t i = 0; i < ar; ++i) { if (t[i] == ',') { e.in.push_back(cur); cur.clear(); } else cur += t[i]; }
    e.in.push_back(cur); return e;
}
inline Equation canonical(const Equation& e) {   // letters renamed a, b, c, ... in order of appearance
    std::string seen; auto ren = [&](const std::string& s) { std::string r; for (char c : s) { auto p = seen.find(c); if (p == std::string::npos) { p = seen.size(); seen += c; } r += static_cast<char>(p < 26 ? 'a' + p : 'A' + (p - 26)); } return r; };
    Equation c; for (auto& s : e.in) c.in.push_back(ren(s)); c.out = ren(e.out); return c;
}
inline std::string text(const Equation& e) { std::string s; for (std::size_t i = 0; i < e.in.size(); ++i) s += (i ? "," : "") + e.in[i]; return s + "->" + e.out; }
// plain juxtaposition `A B v`: the last axis of a factor meets the first axis of the next one
inline Equation chain_equation(const std::vector<std::size_t>& ranks) {
    Equation e; char next = 'a';
    for (std::size_t i = 0; i < ranks.size(); ++i) { std::string s; for (std::size_t a = 0; a < ranks[i]; ++a) s += (a == 0 && i > 0) ? e.in.back().back() : next++; e.in.push_back(s); }
    if (ranks.front() == 2) e.out += e.in.front().front();
    if (ranks.back() == 2) e.out += e.in.back().back();
    return e;
}
inline bool matrix_product(const OpSpec& o) {   // X W: the product a Linear node contains
    if (o.type != "EinsteinSum" || o.inputs.size() != 2) return false;
    for (auto& [k, v] : o.params.items()) if (k != "equation") return false;
    const auto e = parse_equation(o.params.get_string("equation", ""));
    return e && text(canonical(*e)) == "ab,bc->ac";
}
// number of axes of an operation's output, from the ranks of its inputs (nullopt = unknown)
inline std::optional<std::size_t> rank_after(const std::string& t, const OpParams& p, const std::vector<std::optional<std::size_t>>& in) {
    if (t == "EinsteinSum") { const auto e = parse_equation(p.get_string("equation", "")); return e ? std::optional(e->out.size()) : std::nullopt; }
    if (t == "Aggregate") return p.get_ints("retained_axes", {}).size();
    if (t == "Permute") return p.get_ints("permutation", {}).size();
    if (t == "Reshape") return p.get_ints("new_shape", {}).size();
    if (t == "Linear" || t == "Conv1D") return 2;
    if (t == "GatherNd" || in.empty()) return std::nullopt;
    if (t == "Where") return in.size() > 1 ? in[1] : std::nullopt;
    if (!in[0]) return std::nullopt;
    if (t == "LogicalQuantifier") { const auto n = p.get_ints("reduce_axes", {0}).size(); return *in[0] >= n ? std::optional(*in[0] - n) : std::nullopt; }
    if (t == "Squeeze") return *in[0] ? std::optional(*in[0] - 1) : std::nullopt;
    if (t == "Stack" || t == "OneHot") return *in[0] + 1;
    return in[0];
}

}  // namespace logds::AGREE::lang
