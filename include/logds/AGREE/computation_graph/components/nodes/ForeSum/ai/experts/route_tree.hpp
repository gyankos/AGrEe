// route_tree.hpp - a regret-minimising decision tree over NAMED features whose classes are the routes (algorithms): the table-driven route selector.
//
// cart.hpp is the enumerated tree of the 3-way gate (features and choices fixed at compile time). This one reads its features and its classes from the table, so every pre-run column of table.csv
// can be an input and every registered route a class, without touching the code when one is added: the names are stored with the tree.
//   sample  : x[f] = value of feature f, cost[c] = the objective of taking class c on this sample (infinite = the class was not applicable / failed)
//   train   : greedy splits `op(a, b) <= thr` (Op::Value, Ratio, Product), kept when the summed leaf cost beats the parent's by `min_gain`; a leaf stores the MEAN cost of EVERY class over its samples
//   predict : the leaf of a row; `scores(leaf)` ranks all classes, the caller picks the best among the classes that are applicable to its query (an unavailable class never wins by being unavailable)
// An unavailable class on a sample counts as the sample's worst finite cost during training (`penalty`), so a class that applies to a fraction of a leaf's samples only wins the leaf when it is much better there.
// Provenance (ALGORITHMS.md): CART (Breiman et al. 1984) with a total-cost split criterion (cost-sensitive learning, Elkan 2001) and per-leaf ranking of all classes (algorithm selection, Rice 1976); named features and classes are our design.
#pragma once
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <fstream>
#include <limits>
#include <numeric>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>
#include "logds/AGREE/computation_graph/components/nodes/ForeSum/ai/experts/cart.hpp"   // Op, apply

namespace logds::AGREE::meta {

struct TreeSample { std::vector<double> x, cost; };   // cost: finite objective, or +infinity when the class is unavailable
struct TreeParams { int max_depth = 8; std::size_t min_samples = 4; double min_gain = 0.002; bool ratios = true, products = true; };

class RouteTree {
public:
    struct Node { bool leaf = true; Op op = Op::Value; int a = 0, b = 0; double thr = 0; int left = -1, right = -1; std::size_t n = 0; int best = 0; std::vector<float> score; };
    std::vector<std::string> features, classes;

    void train(const std::vector<TreeSample>& raw, const TreeParams& p = {}) {
        nodes_.clear(); params_ = p;
        const std::size_t C = classes.size();
        s_ = raw;
        for (TreeSample& s : s_) {   // unavailable classes cost the worst finite class of the sample
            double worst = 0; for (double c : s.cost) if (std::isfinite(c)) worst = std::max(worst, c);
            for (double& c : s.cost) if (!std::isfinite(c)) c = worst;
            s.cost.resize(C, worst);
        }
        std::vector<std::size_t> all(s_.size()); std::iota(all.begin(), all.end(), std::size_t{0});
        build(all, 0);
        s_.clear(); s_.shrink_to_fit();
    }
    int leaf_of(const std::vector<double>& x) const {
        if (nodes_.empty()) throw std::logic_error("RouteTree: not trained / loaded");
        int i = 0;
        while (!nodes_[static_cast<std::size_t>(i)].leaf) { const Node& n = nodes_[static_cast<std::size_t>(i)]; const double v = value(n, x); i = (v <= n.thr) ? n.left : n.right; }   // NaN goes right
        return i;
    }
    const Node& node(int i) const { return nodes_[static_cast<std::size_t>(i)]; }
    // the class with the lowest score among those `usable` (indices into classes) at the leaf of x; -1 when none is usable
    int pick(const std::vector<double>& x, const std::vector<char>& usable) const {
        const Node& n = node(leaf_of(x)); int b = -1;
        for (std::size_t c = 0; c < usable.size() && c < n.score.size(); ++c) if (usable[c] && (b < 0 || n.score[c] < n.score[static_cast<std::size_t>(b)])) b = static_cast<int>(c);
        return b;
    }
    int class_index(const std::string& name) const { for (std::size_t c = 0; c < classes.size(); ++c) if (classes[c] == name) return static_cast<int>(c); return -1; }
    bool empty() const { return nodes_.empty(); }
    std::size_t size() const { return nodes_.size(); }
    int depth() const { return nodes_.empty() ? 0 : depth_of(0); }

    std::string rules(std::size_t top = 3) const { std::ostringstream os; if (!nodes_.empty()) dump(os, 0, 0, top); return os.str(); }
    std::string serialize() const {
        std::ostringstream os; os.precision(9);
        os << "features"; for (const auto& f : features) os << ' ' << f; os << '\n';
        os << "classes"; for (const auto& c : classes) os << ' ' << c; os << '\n';
        std::vector<int> st{0};
        while (!st.empty()) {
            const int i = st.back(); st.pop_back(); const Node& n = nodes_[static_cast<std::size_t>(i)];
            if (n.leaf) { os << "L " << n.n; for (float s : n.score) os << ' ' << s; os << '\n'; }
            else { os << "S " << static_cast<int>(n.op) << ' ' << n.a << ' ' << n.b << ' ' << n.thr << '\n'; st.push_back(n.right); st.push_back(n.left); }
        }
        return os.str();
    }
    void deserialize(const std::string& txt) {
        nodes_.clear(); features.clear(); classes.clear(); std::istringstream is(txt); std::string line;
        auto words = [](const std::string& l, std::vector<std::string>& o) { std::istringstream w(l); std::string t; w >> t; while (w >> t) o.push_back(t); };
        std::getline(is, line); words(line, features); std::getline(is, line); words(line, classes);
        std::vector<std::pair<int, int>> open;
        while (std::getline(is, line)) {
            if (line.empty()) continue;
            std::istringstream w(line); std::string tag; w >> tag; Node n;
            if (tag == "S") { int op; w >> op >> n.a >> n.b >> n.thr; n.op = static_cast<Op>(op); n.leaf = false; if (n.a < 0 || n.a >= static_cast<int>(features.size()) || n.b < 0 || n.b >= static_cast<int>(features.size())) throw std::runtime_error("RouteTree: feature index out of range"); }
            else if (tag == "L") { w >> n.n; float s; while (w >> s) n.score.push_back(s); if (n.score.size() != classes.size()) throw std::runtime_error("RouteTree: leaf with a wrong number of scores"); }
            else throw std::runtime_error("RouteTree: malformed tree text");
            const int id = static_cast<int>(nodes_.size()); nodes_.push_back(n);
            if (!open.empty()) { auto& [par, side] = open.back(); (side == 0 ? nodes_[static_cast<std::size_t>(par)].left : nodes_[static_cast<std::size_t>(par)].right) = id; if (++side == 2) open.pop_back(); }
            if (!n.leaf) open.push_back({id, 0});
        }
        if (nodes_.empty() || !open.empty()) throw std::runtime_error("RouteTree: truncated tree text");
    }
    void save(const std::string& path) const { std::ofstream(path) << serialize(); }
    void load(const std::string& path) { std::ifstream f(path); if (!f) throw std::runtime_error("RouteTree: cannot read " + path); std::stringstream ss; ss << f.rdbuf(); deserialize(ss.str()); }

private:
    std::vector<Node> nodes_;
    TreeParams params_;
    std::vector<TreeSample> s_;   // training only

    double value(const Node& n, const std::vector<double>& x) const {
        const double a = x[static_cast<std::size_t>(n.a)], b = n.op == Op::Value ? 0.0 : x[static_cast<std::size_t>(n.b)];
        return apply(n.op, a, b);
    }
    int depth_of(int i) const { const Node& n = nodes_[static_cast<std::size_t>(i)]; return n.leaf ? 1 : 1 + std::max(depth_of(n.left), depth_of(n.right)); }
    static double best_of(const std::vector<double>& sum) { return *std::min_element(sum.begin(), sum.end()); }
    int build(const std::vector<std::size_t>& ids, int depth) {
        const std::size_t C = classes.size(), F = features.size();
        const int me = static_cast<int>(nodes_.size()); nodes_.emplace_back();
        std::vector<double> sum(C, 0.0); for (std::size_t i : ids) for (std::size_t c = 0; c < C; ++c) sum[c] += s_[i].cost[c];
        const double best = best_of(sum);
        auto make_leaf = [&] {
            Node& n = nodes_[static_cast<std::size_t>(me)]; n.leaf = true; n.n = ids.size(); n.score.assign(C, 0.f);
            for (std::size_t c = 0; c < C; ++c) n.score[c] = static_cast<float>(sum[c] / static_cast<double>(std::max<std::size_t>(1, ids.size())));
            n.best = static_cast<int>(std::min_element(sum.begin(), sum.end()) - sum.begin());
            return me;
        };
        if (depth >= params_.max_depth || ids.size() < 2 * params_.min_samples) return make_leaf();
        struct Ex { Op op; int a, b; };
        std::vector<Ex> ex;
        for (std::size_t a = 0; a < F; ++a) ex.push_back({Op::Value, static_cast<int>(a), static_cast<int>(a)});
        for (std::size_t a = 0; a < F; ++a) for (std::size_t b = 0; b < F; ++b) {
            if (a == b || features[a] == "want" || features[b] == "want") continue;   // `want` is a category (0 any, 1 dense, 2 coo): only compared with a threshold, never divided or multiplied
            if (params_.ratios) ex.push_back({Op::Ratio, static_cast<int>(a), static_cast<int>(b)});
            if (params_.products && a < b) ex.push_back({Op::Product, static_cast<int>(a), static_cast<int>(b)});
        }
        double bestc = best; Ex be{}; double bthr = 0; bool found = false;
        std::vector<std::pair<double, std::size_t>> v; v.reserve(ids.size());
        std::vector<double> L(C), R(C);
        for (const Ex& e : ex) {
            v.clear();
            for (std::size_t i : ids) {
                const auto& x = s_[i].x; double val = apply(e.op, x[static_cast<std::size_t>(e.a)], e.op == Op::Value ? 0.0 : x[static_cast<std::size_t>(e.b)]);
                v.push_back({std::isnan(val) ? std::numeric_limits<double>::infinity() : val, i});
            }
            std::sort(v.begin(), v.end());
            if (!(v.front().first < v.back().first)) continue;   // constant: no split
            std::fill(L.begin(), L.end(), 0.0); R = sum;
            for (std::size_t k = 0; k + 1 < v.size(); ++k) {
                const auto& c = s_[v[k].second].cost;
                for (std::size_t q = 0; q < C; ++q) { L[q] += c[q]; R[q] -= c[q]; }
                if (!(v[k].first < v[k + 1].first) || !std::isfinite(v[k].first)) continue;
                if (k + 1 < params_.min_samples || v.size() - k - 1 < params_.min_samples) continue;
                const double tot = best_of(L) + best_of(R);
                if (tot < bestc) { bestc = tot; be = e; bthr = std::isfinite(v[k + 1].first) ? 0.5 * (v[k].first + v[k + 1].first) : v[k].first; found = true; }
            }
        }
        if (!found || !(bestc < best * (1.0 - params_.min_gain))) return make_leaf();
        std::vector<std::size_t> li, ri;
        for (std::size_t i : ids) { const auto& x = s_[i].x; const double val = apply(be.op, x[static_cast<std::size_t>(be.a)], be.op == Op::Value ? 0.0 : x[static_cast<std::size_t>(be.b)]); (val <= bthr ? li : ri).push_back(i); }
        if (li.empty() || ri.empty()) return make_leaf();
        nodes_[static_cast<std::size_t>(me)].leaf = false; nodes_[static_cast<std::size_t>(me)].op = be.op; nodes_[static_cast<std::size_t>(me)].a = be.a; nodes_[static_cast<std::size_t>(me)].b = be.b; nodes_[static_cast<std::size_t>(me)].thr = bthr;
        const int l = build(li, depth + 1); const int r = build(ri, depth + 1);
        nodes_[static_cast<std::size_t>(me)].left = l; nodes_[static_cast<std::size_t>(me)].right = r;
        return me;
    }
    void dump(std::ostringstream& os, int i, int ind, std::size_t top) const {
        const Node& n = nodes_[static_cast<std::size_t>(i)]; const std::string pad(static_cast<std::size_t>(ind) * 2, ' ');
        if (n.leaf) {
            std::vector<std::size_t> o(classes.size()); std::iota(o.begin(), o.end(), std::size_t{0}); std::sort(o.begin(), o.end(), [&](std::size_t x, std::size_t y) { return n.score[x] < n.score[y]; });
            os << pad << "->"; for (std::size_t k = 0; k < std::min(top, o.size()); ++k) os << ' ' << classes[o[k]] << '(' << n.score[o[k]] << ')'; os << "   n=" << n.n << '\n'; return;
        }
        const std::string A = features[static_cast<std::size_t>(n.a)], B = features[static_cast<std::size_t>(n.b)];
        os << pad << "if " << (n.op == Op::Value ? A : n.op == Op::Ratio ? A + " / " + B : A + " * " + B) << " <= " << n.thr << ":\n"; dump(os, n.left, ind + 1, top);
        os << pad << "else:\n"; dump(os, n.right, ind + 1, top);
    }
};

}  // namespace logds::AGREE::meta
