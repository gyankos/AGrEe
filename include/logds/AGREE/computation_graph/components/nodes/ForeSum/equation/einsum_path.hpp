// einsum_path.hpp - query planner for n-ary einsum, the way a relational optimiser plans a multi-way join.
//
// Analogy. Every operand is a "table" whose columns are its index labels (cardinality = the label sizes); a label shared by
// two operands is a join column; a label that is summed out is a column that is projected away (aggregated) as soon as no
// other table and not the output needs it ("projection push-down"). Backend::einsum of NdVec loops over the product of ALL
// label ranges, i.e. it is a naive nested-loop join over every table at once: "ij,jk,kl->il" costs i*j*k*l instead of
// i*j*k + i*k*l. A merged EinsteinSum (FusedMergedOp) would be much SLOWER than the chain it replaces if handed to the
// backend as it is, so it is planned first.
//
// Projection push-down. A label that occurs in ONE operand only and not in the output is aggregated away before any join
// (a unary einsum "sa->s"), which turns "sa,sb,sc->s" from 50*20*20 + 50*20 into 3 reductions of 50*20 plus element-wise
// products.
//
// Planner. Selinger-style dynamic programming over subsets of operands (bushy trees allowed, up to kMaxDp operands, greedy
// beyond that). For a subset S the intermediate result keeps only the labels that something outside S (or the output) still
// needs. Cost of joining L and R = number of multiply-adds = product of the sizes of the union of their (projected) labels;
// ties are broken by the size of the intermediate result (memory). The plan is a binary tree evaluated with pairwise
// Backend::einsum calls, so it works unchanged on every backend.
#pragma once
#include <algorithm>
#include <functional>
#include <map>
#include <string>
#include <vector>

#include "logds/AGREE/computation_graph/operands/backends/backend.hpp"
#include "logds/AGREE/computation_graph/components/nodes/ForeSum/equation/einsum_equation.hpp"

namespace logds::AGREE {

struct EinsumPlan {
    struct Node {
        int left = -1, right = -1;  // leaf: -1/-1 (operand `leaf`); unary projection: right == -1 (sum out labels private to the operand)
        int leaf = -1;
        std::string labels;         // labels of the result of this node (the output equation of the pair for inner nodes)
    };
    std::vector<Node> nodes;  // children before parents; the root is last
    double flops = 0;         // multiply-adds of the whole plan
    double naive_flops = 0;   // what Backend::einsum would do with the whole equation (product of all label sizes)
    bool dp = false;          // exact (dynamic programming) or greedy
    std::string describe() const {
        std::function<std::string(int)> rec = [&](int i) -> std::string {
            const auto& n = nodes[static_cast<std::size_t>(i)];
            if (n.leaf >= 0) return std::to_string(n.leaf);
            if (n.right < 0) return "~" + rec(n.left);  // projection (aggregation) before any join
            return "(" + rec(n.left) + " " + rec(n.right) + ")";
        };
        return nodes.empty() ? "" : rec(static_cast<int>(nodes.size()) - 1);
    }
};

class EinsumPlanner {
public:
    static constexpr std::size_t kMaxDp = 10;

    // `inputs`: label string per operand, `output`: output labels, `size`: extent of every label.
    static EinsumPlan plan(const std::vector<std::string>& inputs, const std::string& output, const std::map<char, double>& size) {
        const std::size_t n = inputs.size();
        EinsumPlan P;
        P.naive_flops = 1;
        for (auto& [c, s] : size) P.naive_flops *= s;
        const bool dp = n <= kMaxDp && n >= 2;
        P.dp = dp;
        // projection push-down: labels private to one operand (and not in the output) are summed out first
        std::vector<std::string> red(n);
        for (std::size_t i = 0; i < n; ++i) {
            for (char c : inputs[i]) {
                bool needed = output.find(c) != std::string::npos;
                for (std::size_t j = 0; j < n && !needed; ++j)
                    if (j != i && inputs[j].find(c) != std::string::npos) needed = true;
                if (needed) red[i] += c;
            }
            if (red[i] != inputs[i]) {
                double full_size = 1;
                for (char c : inputs[i]) full_size *= size.at(c);
                P.flops += full_size;
            }
        }
        // operand i enters the join order through its reduced labels; returns the node index of the (possibly projected) leaf
        auto push_leaf = [&](std::size_t i) {
            P.nodes.push_back({-1, -1, static_cast<int>(i), inputs[i]});
            if (red[i] != inputs[i]) P.nodes.push_back({static_cast<int>(P.nodes.size()) - 1, -1, -1, red[i]});
            return static_cast<int>(P.nodes.size()) - 1;
        };
        auto prod = [&](const std::string& labels) {
            double r = 1;
            for (char c : labels) r *= size.at(c);
            return r;
        };
        auto unite = [](std::string a, const std::string& b) {
            for (char c : b)
                if (a.find(c) == std::string::npos) a += c;
            return a;
        };
        // labels of subset S that something outside S, or the output, still needs
        auto projected = [&](std::uint32_t S) {
            std::string u;
            for (std::size_t i = 0; i < n; ++i)
                if (S >> i & 1u) u = unite(u, red[i]);
            std::string keep;
            for (char c : u) {
                bool needed = output.find(c) != std::string::npos;
                for (std::size_t j = 0; j < n && !needed; ++j)
                    if (!(S >> j & 1u) && red[j].find(c) != std::string::npos) needed = true;
                if (needed) keep += c;
            }
            return keep;
        };
        const std::uint32_t full = (n >= 32) ? ~0u : ((1u << n) - 1u);
        if (n == 1) {
            push_leaf(0);
            return P;
        }
        struct Entry {
            double cost = 0, mem = 0;
            std::uint32_t left = 0;
            std::string labels;
            bool ok = false;
        };
        if (dp) {
            std::vector<Entry> best(static_cast<std::size_t>(full) + 1);
            for (std::size_t i = 0; i < n; ++i) best[1u << i] = {0, prod(red[i]), 0, red[i], true};
            for (std::uint32_t S = 1; S <= full; ++S) {
                if ((S & (S - 1)) == 0) continue;
                const std::string res = S == full ? output : projected(S);
                Entry e;
                const std::uint32_t low = S & (~S + 1u);
                // all splits S = L + R with the lowest operand in L (each unordered split once)
                for (std::uint32_t L = (S - 1) & S; L > 0; L = (L - 1) & S) {
                    if (!(L & low)) continue;
                    const std::uint32_t R = S ^ L;
                    if (R == 0) continue;
                    const Entry &a = best[L], &b = best[R];
                    const double join = prod(unite(a.labels, b.labels));
                    const double cost = a.cost + b.cost + join;
                    const double mem = a.mem + b.mem + prod(res);
                    if (!e.ok || cost < e.cost || (cost == e.cost && mem < e.mem)) e = {cost, mem, L, res, true};
                }
                best[S] = e;
            }
            std::function<int(std::uint32_t)> build = [&](std::uint32_t S) -> int {
                if ((S & (S - 1)) == 0) {
                    int leaf = 0;
                    while (!(S >> leaf & 1u)) ++leaf;
                    return push_leaf(static_cast<std::size_t>(leaf));
                }
                const int l = build(best[S].left), r = build(S ^ best[S].left);
                P.nodes.push_back({l, r, -1, best[S].labels});
                return static_cast<int>(P.nodes.size()) - 1;
            };
            build(full);
            P.flops += best[full].cost;
            return P;
        }
        // greedy fallback: cheapest pair first
        struct Live { int node; std::uint32_t set; std::string labels; };
        std::vector<Live> live;
        for (std::size_t i = 0; i < n; ++i) live.push_back({push_leaf(i), 1u << i, red[i]});
        while (live.size() > 1) {
            std::size_t bi = 0, bj = 1;
            double bc = -1;
            for (std::size_t i = 0; i < live.size(); ++i)
                for (std::size_t j = i + 1; j < live.size(); ++j) {
                    const double c = prod(unite(live[i].labels, live[j].labels));
                    if (bc < 0 || c < bc) bc = c, bi = i, bj = j;
                }
            const std::uint32_t S = live[bi].set | live[bj].set;
            const std::string res = live.size() == 2 ? output : projected(S);
            P.nodes.push_back({live[bi].node, live[bj].node, -1, res});
            P.flops += bc;
            Live m{static_cast<int>(P.nodes.size()) - 1, S, res};
            live.erase(live.begin() + static_cast<std::ptrdiff_t>(bj));
            live[bi] = m;
        }
        return P;
    }
};

// mask of the operands of the gradient einsum  [upstream, the other operands in order, ...]  of operand `i`: the upstream gradient is always
// measured, the others keep the bit they have in the forward mask
inline std::uint32_t einsum_grad_mask(std::uint32_t fwd, std::size_t i, std::size_t n) {
    std::uint32_t m = 1u;
    std::size_t pos = 1;
    for (std::size_t j = 0; j < n; ++j) {
        if (j == i) continue;
        if (j < 32 && (fwd >> j & 1u) && pos < 32) m |= 1u << pos;
        ++pos;
    }
    return m;
}

template <class A>
A einsum_planned(const Backend<A>& b, const std::string& equation, const std::vector<A>& operands, std::uint32_t sparse_candidates = ~0u) {
    if (operands.size() <= 2 || b.plans_einsum()) return b.einsum_hinted(equation, operands, sparse_candidates);
    const auto spec = EinsumSpec::parse(equation, operands.size());
    std::map<char, double> size;
    for (std::size_t o = 0; o < operands.size(); ++o) {
        const auto shp = b.shape(operands[o]);
        for (std::size_t k = 0; k < spec.inputs[o].size(); ++k) size[spec.inputs[o][k]] = static_cast<double>(shp[k]);
    }
    const EinsumPlan plan = EinsumPlanner::plan(spec.inputs, spec.output, size);
    std::vector<A> value(plan.nodes.size());
    for (std::size_t i = 0; i < plan.nodes.size(); ++i) {
        const auto& nd = plan.nodes[i];
        if (nd.leaf >= 0) {
            value[i] = operands[static_cast<std::size_t>(nd.leaf)];
            continue;
        }
        if (nd.right < 0) {  // projection: sum out the labels private to the operand
            const auto& l = plan.nodes[static_cast<std::size_t>(nd.left)];
            value[i] = b.einsum(l.labels + "->" + nd.labels, {value[static_cast<std::size_t>(nd.left)]});
            continue;
        }
        const auto &l = plan.nodes[static_cast<std::size_t>(nd.left)], &r = plan.nodes[static_cast<std::size_t>(nd.right)];
        value[i] = b.einsum(l.labels + "," + r.labels + "->" + nd.labels, {value[static_cast<std::size_t>(nd.left)], value[static_cast<std::size_t>(nd.right)]});
    }
    return value.back();
}

}  // namespace logds::AGREE
