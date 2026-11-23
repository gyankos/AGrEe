// cart.hpp - a regret-minimising decision tree over ENUMERATED features, the fast meta-model that runs before the cost models.
//
//   enum class F { Nops, LogFlops, Density, ... };   // one enumerator per feature: the id IS the cell of the row   (first enumerator = cell 0)
//   enum class C { Legacy, Auto };                   // the choices (classes)
//   meta::Row<F>            = std::array<double, enum_count<F>()>       a row holds one number per enumerator
//   meta::Sample<F, C>      = { Row<F> x; std::array<double, enum_count<C>()> cost; }     cost[c] = measured time if choice c is taken (inf = not available)
//   meta::RegretTree<F, C>  tree; tree.train(samples); tree.predict(row) -> {choice, margin}
//
// Adding a feature = adding an enumerator (and filling the cell where rows are built); the tree code never changes. The same holds for the RELATIONS between variables a split may use:
// every operation is an enumerator of meta::Op (Value: x_a; Ratio: x_a / x_b; Product; Sum; Diff) and `apply()` is the only place that knows what each one computes - a new relation is one
// enumerator and one `case`. A split is  `op(a, b) <= threshold`  (left) or `>` (right); NaN fails the comparison and goes right.
// The objective is TOTAL REGRET: a leaf takes the choice with the smallest summed cost of its samples (a choice with an infinite cost on any sample is unavailable there), and a split is
// kept when the children's summed costs beat the parent's by `min_gain` (relative). Picking a route that is 3% slower therefore costs 3%, not "one error" as in a classifier's accuracy.
// Names (magic_enum) are what is stored on disk, so reordering or extending the enums does not invalidate a saved tree: unknown names fail loudly on load.
// Provenance (ALGORITHMS.md): CART (Breiman et al. 1984) with a total-cost (regret) split criterion as in cost-sensitive learning (Elkan 2001); the enum-indexed rows and relations are our design; enum names via magic_enum (library).
#pragma once
#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <format>
#include <fstream>
#include <limits>
#include <numeric>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include <magic_enum/magic_enum.hpp>

namespace logds::AGREE::meta {

enum class Op { Value, Ratio, Product, Sum, Diff };   // relations between variables: add an enumerator here and a case in apply()

template <class E> inline constexpr std::size_t count_v = magic_enum::enum_count<E>();
template <class F> using Row = std::array<double, count_v<F>>;
template <class F> inline constexpr std::size_t idx(F f) { return *magic_enum::enum_index(f); }

constexpr bool binary(Op o) { return o != Op::Value; }
inline double apply(Op o, double a, double b) {
    switch (o) {
        case Op::Value: return a;
        case Op::Ratio: return b != 0.0 ? a / b : std::numeric_limits<double>::quiet_NaN();
        case Op::Product: return a * b;
        case Op::Sum: return a + b;
        case Op::Diff: return a - b;
    }
    return std::numeric_limits<double>::quiet_NaN();
}

template <class F> struct Expr { Op op = Op::Value; F a{}, b{}; };
template <class F> double eval(const Expr<F>& e, const Row<F>& x) { return apply(e.op, x[idx(e.a)], binary(e.op) ? x[idx(e.b)] : 0.0); }
template <class F> std::string text(const Expr<F>& e) {
    const auto A = std::string(magic_enum::enum_name(e.a)), B = std::string(magic_enum::enum_name(e.b));
    switch (e.op) { case Op::Value: return A; case Op::Ratio: return A + " / " + B; case Op::Product: return A + " * " + B; case Op::Sum: return A + " + " + B; case Op::Diff: return A + " - " + B; }
    return A;
}

template <class F, class C> struct Sample { Row<F> x{}; std::array<double, count_v<C>> cost{}; };
template <class C> struct Prediction { C choice{}; double margin = 0; std::size_t samples = 0; int leaf = -1; };   // margin: (second best - best summed cost) / best, i.e. how clear the leaf is
struct TrainParams { int max_depth = 4; std::size_t min_samples = 6; double min_gain = 0.01; bool ratios = true, products = true, sums = true, diffs = true; };

template <class F, class C>
class RegretTree {
public:
    using Smp = Sample<F, C>;
    struct Node {
        bool leaf = true; Expr<F> e{}; double thr = 0; int left = -1, right = -1;
        C choice{}; double margin = 0; std::size_t n = 0; double total = 0;   // leaf: chosen class, margin, samples, summed cost of the chosen class
    };

    void train(const std::vector<Smp>& s, const TrainParams& p = {}) {
        nodes_.clear(); params_ = p;
        std::vector<std::size_t> all(s.size()); std::iota(all.begin(), all.end(), std::size_t{0});
        build(s, all, 0);
    }
    Prediction<C> predict(const Row<F>& x) const {
        if (nodes_.empty()) throw std::logic_error("RegretTree: not trained / loaded");
        int i = 0;
        while (!nodes_[i].leaf) { const double v = eval(nodes_[i].e, x); i = (v <= nodes_[i].thr) ? nodes_[i].left : nodes_[i].right; }   // NaN: v <= thr is false -> right
        return {nodes_[i].choice, nodes_[i].margin, nodes_[i].n, i};
    }
    bool empty() const { return nodes_.empty(); }
    std::size_t size() const { return nodes_.size(); }
    const std::vector<Node>& nodes() const { return nodes_; }

    // summed cost of the tree's choices, of the oracle (best class per sample) and of the best single class, over a sample set
    struct Report { double tree = 0, oracle = 0, best_constant = 0; C constant{}; std::size_t wrong = 0, n = 0; };
    Report evaluate(const std::vector<Smp>& s) const {
        Report r; r.n = s.size(); std::array<double, count_v<C>> sums{};
        for (const Smp& m : s) {
            const double best = *std::min_element(m.cost.begin(), m.cost.end());
            const auto p = predict(m.x); const double c = m.cost[idx(p.choice)];
            r.tree += c; r.oracle += best; r.wrong += c > best * 1.0000001;
            for (std::size_t k = 0; k < sums.size(); ++k) sums[k] += m.cost[k];
        }
        const auto it = std::min_element(sums.begin(), sums.end()); r.best_constant = *it; r.constant = magic_enum::enum_value<C>(static_cast<std::size_t>(it - sums.begin()));
        return r;
    }
    // k-fold cross validation of the whole procedure (train on k-1 folds, evaluate on the held-out one); folds are interleaved by index
    static Report cross_validate(const std::vector<Smp>& s, int k, const TrainParams& p = {}) {
        Report tot; std::array<double, count_v<C>> sums{};
        for (int f = 0; f < k; ++f) {
            std::vector<Smp> tr, te;
            for (std::size_t i = 0; i < s.size(); ++i) (static_cast<int>(i % k) == f ? te : tr).push_back(s[i]);
            if (tr.empty() || te.empty()) continue;
            RegretTree t; t.train(tr, p); const Report r = t.evaluate(te);
            tot.tree += r.tree; tot.oracle += r.oracle; tot.wrong += r.wrong; tot.n += r.n;
            for (const Smp& m : te) for (std::size_t c = 0; c < sums.size(); ++c) sums[c] += m.cost[c];
        }
        const auto it = std::min_element(sums.begin(), sums.end()); tot.best_constant = *it; tot.constant = magic_enum::enum_value<C>(static_cast<std::size_t>(it - sums.begin()));
        return tot;
    }

    std::string rules() const {   // readable form
        std::ostringstream os; if (!nodes_.empty()) dump(os, 0, 0); return os.str();
    }
    std::string serialize() const {   // names, pre-order: "S Op A B thr" / "L Choice margin n"
        std::ostringstream os; os.precision(17);
        std::vector<int> st{0};
        while (!st.empty()) {
            const int i = st.back(); st.pop_back(); const Node& n = nodes_[i];
            if (n.leaf) os << "L " << magic_enum::enum_name(n.choice) << ' ' << n.margin << ' ' << n.n << '\n';
            else { os << "S " << magic_enum::enum_name(n.e.op) << ' ' << magic_enum::enum_name(n.e.a) << ' ' << magic_enum::enum_name(n.e.b) << ' ' << n.thr << '\n'; st.push_back(n.right); st.push_back(n.left); }
        }
        return os.str();
    }
    void deserialize(const std::string& txt) {
        nodes_.clear(); std::istringstream is(txt); std::string tag;
        std::vector<std::pair<int, int>> open;   // (node, side): children still to fill, innermost last
        while (is >> tag) {
            Node n;
            if (tag == "S") {
                std::string op, a, b; is >> op >> a >> b >> n.thr; n.leaf = false;
                const auto o = magic_enum::enum_cast<Op>(op); const auto fa = magic_enum::enum_cast<F>(a), fb = magic_enum::enum_cast<F>(b);
                if (!o || !fa || !fb) throw std::runtime_error(std::format("RegretTree: unknown name in '{} {} {}'", op, a, b));
                n.e = {*o, *fa, *fb};
            } else if (tag == "L") {
                std::string c; is >> c >> n.margin >> n.n; const auto cc = magic_enum::enum_cast<C>(c);
                if (!cc) throw std::runtime_error(std::format("RegretTree: unknown choice '{}'", c));
                n.choice = *cc;
            } else throw std::runtime_error("RegretTree: malformed tree text");
            const int id = static_cast<int>(nodes_.size()); nodes_.push_back(n);
            if (!open.empty()) { auto& [par, side] = open.back(); (side == 0 ? nodes_[par].left : nodes_[par].right) = id; if (++side == 2) open.pop_back(); }
            if (!n.leaf) open.push_back({id, 0});
        }
        if (nodes_.empty() || !open.empty()) throw std::runtime_error("RegretTree: truncated tree text");
    }
    void save(const std::string& path) const { std::ofstream(path) << serialize(); }
    void load(const std::string& path) { std::ifstream f(path); if (!f) throw std::runtime_error("RegretTree: cannot read " + path); std::stringstream ss; ss << f.rdbuf(); deserialize(ss.str()); }

private:
    std::vector<Node> nodes_;
    TrainParams params_;

    struct Best { double cost = 0; std::size_t cls = 0, bad = 0; };
    static std::pair<double, std::size_t> leaf_cost(const std::array<double, count_v<C>>& sum) {   // (smallest summed cost, its class); infinite = unavailable
        std::size_t k = 0; for (std::size_t c = 1; c < sum.size(); ++c) if (sum[c] < sum[k]) k = c;
        return {sum[k], k};
    }
    int build(const std::vector<Smp>& s, const std::vector<std::size_t>& ids, int depth) {
        const int me = static_cast<int>(nodes_.size()); nodes_.emplace_back();
        std::array<double, count_v<C>> sum{}; for (std::size_t i : ids) for (std::size_t c = 0; c < sum.size(); ++c) sum[c] += s[i].cost[c];
        const auto lc = leaf_cost(sum); const double best = lc.first; const std::size_t bc = lc.second;   // plain names: clang/icx cannot capture a structured binding in the OpenMP region below
        auto make_leaf = [&] {
            Node& n = nodes_[me]; n.leaf = true; n.choice = magic_enum::enum_value<C>(bc); n.n = ids.size(); n.total = best;
            double second = std::numeric_limits<double>::infinity(); for (std::size_t c = 0; c < sum.size(); ++c) if (c != bc) second = std::min(second, sum[c]);
            n.margin = (std::isfinite(second) && best > 0) ? (second - best) / best : (std::isfinite(second) ? 0.0 : std::numeric_limits<double>::infinity());
            return me;
        };
        if (depth >= params_.max_depth || ids.size() < 2 * params_.min_samples || !std::isfinite(best)) return make_leaf();
        // candidate expressions
        std::vector<Expr<F>> ex;
        constexpr auto fs = magic_enum::enum_values<F>();
        for (F a : fs) ex.push_back({Op::Value, a, a});
        for (F a : fs) for (F b : fs) {
            if (a == b) continue;
            if (params_.ratios) ex.push_back({Op::Ratio, a, b});
            if (a < b) { if (params_.products) ex.push_back({Op::Product, a, b}); if (params_.sums) ex.push_back({Op::Sum, a, b}); if (params_.diffs) ex.push_back({Op::Diff, a, b}); }
        }
        double bestc = best; Expr<F> be{}; double bthr = 0; bool found = false;
        std::vector<std::pair<double, std::size_t>> v; v.reserve(ids.size());
        for (const Expr<F>& e : ex) {
            v.clear(); for (std::size_t i : ids) { const double x = eval(e, s[i].x); v.push_back({std::isnan(x) ? std::numeric_limits<double>::infinity() : x, i}); }   // NaN sorts last (right side)
            std::sort(v.begin(), v.end());
            std::array<double, count_v<C>> L{}, R = sum;
            for (std::size_t k = 0; k + 1 < v.size(); ++k) {
                const Smp& m = s[v[k].second];
                for (std::size_t c = 0; c < L.size(); ++c) { L[c] += m.cost[c]; R[c] -= m.cost[c]; }
                if (!(v[k].first < v[k + 1].first) || !std::isfinite(v[k].first)) continue;   // equal values do not separate; the NaN block is not split further
                if (k + 1 < params_.min_samples || v.size() - k - 1 < params_.min_samples) continue;
                const double tot = leaf_cost(L).first + leaf_cost(R).first;
                if (tot < bestc) { bestc = tot; be = e; bthr = std::isfinite(v[k + 1].first) ? 0.5 * (v[k].first + v[k + 1].first) : v[k].first; found = true; }
            }
        }
        if (!found || !(bestc < best * (1.0 - params_.min_gain))) return make_leaf();
        std::vector<std::size_t> li, ri;
        for (std::size_t i : ids) (eval(be, s[i].x) <= bthr ? li : ri).push_back(i);
        if (li.empty() || ri.empty()) return make_leaf();
        nodes_[me].leaf = false; nodes_[me].e = be; nodes_[me].thr = bthr;
        const int l = build(s, li, depth + 1); const int r = build(s, ri, depth + 1);
        nodes_[me].left = l; nodes_[me].right = r;
        return me;
    }
    void dump(std::ostringstream& os, int i, int ind) const {
        const Node& n = nodes_[i]; const std::string pad(static_cast<std::size_t>(ind) * 2, ' ');
        if (n.leaf) { os << pad << "-> " << magic_enum::enum_name(n.choice) << "   (n=" << n.n << ", margin " << n.margin << ")\n"; return; }
        os << pad << "if " << text(n.e) << " <= " << n.thr << ":\n"; dump(os, n.left, ind + 1);
        os << pad << "else:\n"; dump(os, n.right, ind + 1);
    }
};

}  // namespace logds::AGREE::meta
