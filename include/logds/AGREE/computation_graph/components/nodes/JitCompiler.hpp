// JitCompiler.hpp - graph-level optimiser used by TapeBuilder::build(optimize = true).
//
// It rewrites a GraphState into a new, smaller one in three phases:
//   1. cluster detection (read-only, on the original graph);
//   2. kernel construction (FusedChainOp / FusedScalarAffineOp);
//   3. graph rebuild: a brand-new SmartDigraph (Lemon graphs cannot delete nodes), with arcs derived from the tensors
//      the surviving nodes really read.
// The original GraphState is never modified, so the same builder can produce a plain tape and an optimised one.
//
// Fusion families
//   pointwise (std backend only)  [Linear] -> unary element-wise stages (Sigmoid, Tanh, ReLU, LeakyReLU, SiLU, GELU,
//           Square, ScalarAlgebra): one loop forward / one loop backward, no intermediate tensors, bit-identical
//   chain   Linear -> {Sigmoid, GELU, SiLU, LeakyReLU, ReLU, Tanh}
//           Sigmoid -> Slice -> {ProductAnd, GoedelAnd, ProductOr, GoedelOr} -> Logit      (and any sub-chain of it)
//           exact: bit-identical to the un-fused graph (same operator objects, same clipping)
//   affine  [CellWiseSum] -> ScalarAlgebra -> ... -> ScalarAlgebra
//           scalars folded algebraically (sum of additions, product of multiplications); equal up to float rounding
//   merge   trees of the same associative n-ary family collapse into ONE explicit operator (FusedMergedOp): CellWiseSum,
//           Hadamard/ProductAnd, ProductOr, Goedel And/Or, EinsteinSum (equation rewritten), not(not(x)) -> x.
//           Prod / ProdOr / Einsum merges only when gradient clipping is OFF (grad_clip.hpp): clipping is a non-linear step on the
//           inner nodes that a merge removes. Sum / Min / Max / Not merges are exact whenever clip_node >= clip_contribution.
//           SumProd (clipping off): CellWiseSum(x, Hadamard tree) -> one operator x + f1*f2*... (the product's output tensor disappears).
//           Runs LAST, on the nodes left free by the other passes. Explicitly NOT done: Hadamard(Sigmoid(z), y) and any
//           other mix of a unary stage with a binary operator.
//
// Safety rules (the cause of the failures of the Python prototype)
//   * a node is absorbed only if ALL its consumers (by DATA, i.e. by the tensors they read, not by declared edges) are
//     inside the cluster, and it has at least one: a sink is an observable result (transform) and is never hidden;
//   * the node that survives is the LAST one and keeps its name, so transform() outputs, losses and external
//     gradients addressed to it keep working; asking for an absorbed name raises an explicit error;
//   * clusters are identified by node (not by tensor name), contraction is rejected if it would create a cycle, and
//     if the rebuilt graph is not acyclic the compiler returns the original graph unchanged.
#pragma once
#include <cstdlib>
#include <queue>
#include <set>

#include "logds/AGREE/computation_graph/graph/graph_state.hpp"
#include <type_traits>

#include "logds/AGREE/computation_graph/operands/backends/std/nd_vec_tensor.hpp"
#include "logds/AGREE/computation_graph/components/nodes/JitFusedChainOp.hpp"
#include "logds/AGREE/computation_graph/components/nodes/JitFusedMergedOp.hpp"
#include "logds/AGREE/computation_graph/components/nodes/JitFusedPointwiseOp.hpp"
#include "logds/AGREE/computation_graph/components/nodes/JitFusedScalarAffineOp.hpp"
#include "logds/AGREE/computation_graph/components/nodes/EinsteinSumOp.hpp"

namespace logds::AGREE {

// Switches of the JIT that are not part of the graph. Defaults come from the environment on first use and can be changed from code.
//   pointwise  single-loop kernels [Linear|EinsteinSum|Conv1D] -> unary stages (std backend only). OFF by default: with vectorised fused
//              activations, GEMM into persistent buffers and in-place accumulation the un-fused graph is faster (L4 H128 B2048: 50 ms vs 115 ms).
//              LOGDS_POINTWISE=1 turns it on; it stays tested (tests/test_jit) because it is exact.
//   inplace    buffer reuse (see Backend "in-place layer"); LOGDS_NO_INPLACE=1 turns it off.
struct JitOptions {
    bool pointwise = false;
    bool inplace = true;
    bool layers = false;  // run independent nodes of one DAG layer concurrently (LOGDS_LAYERS=1); see GradientTape::set_layer_parallel
};
inline JitOptions& jit_options() {
    static JitOptions o = [] {
        auto on = [](const char* n) { const char* v = std::getenv(n); return v && *v && *v != '0'; };
        JitOptions x;
        x.pointwise = on("LOGDS_POINTWISE");
        x.inplace = !on("LOGDS_NO_INPLACE");
        x.layers = on("LOGDS_LAYERS");
        return x;
    }();
    return o;
}

template <class A>
class JitCompiler {
public:
    using Node = Digraph::Node;
    using BackendPtr = std::shared_ptr<const Backend<A>>;
    using OpPtr = std::shared_ptr<OpNode<A>>;

    static std::shared_ptr<GraphState<A>> compile(const std::shared_ptr<GraphState<A>>& g, const BackendPtr& backend) {
        JitCompiler c(*g, backend);
        auto result = c.run(g);
        // In-place pass: not a graph rewrite but a property of the execution -- temporaries are overwritten instead of reallocated,
        // gradients / node outputs keep their buffers across steps, GEMMs accumulate in place (see Backend, "in-place layer").
        // It is numerically transparent (same float operations). The flag lives on the Backend instance, i.e. on the builder.
        // Escape hatch: LOGDS_NO_INPLACE=1 keeps the value-semantic execution (A/B measurements, bisecting a numerical difference).
        if (!jit_options().inplace) {
            result->jit_log.push_back("inplace: disabled (JitOptions::inplace / LOGDS_NO_INPLACE)");
            return result;
        }
        backend->set_inplace(true);
        result->jit_log.push_back("inplace: buffer reuse on (rvalue temporaries, persistent outputs/grads, fused gradient accumulation, GEMM beta=1)");
        return result;
    }

private:
    struct Cluster {
        enum class Kind { Chain, Affine, Pointwise, Merge } kind;
        std::vector<Node> members;  // topological order, exit last
        std::size_t head_sum = 0;   // Affine: 1 if members[0] is a CellWiseSum
        // Merge: the new n-ary operator
        typename FusedMergedOp<A>::Kind merge_kind = FusedMergedOp<A>::Kind::Sum;
        std::string merge_equation;
        std::vector<std::shared_ptr<Tensor<A>>> merge_leaves;
    };

    JitCompiler(const GraphState<A>& g, BackendPtr b) : g_(g), b_(std::move(b)) {
        nodes_ = g_.nodes();
        topo_ = g_.topological_order();
        for (std::size_t i = 0; i < topo_.size(); ++i) topo_pos_[g_.graph.id(topo_[i])] = i;
        for (auto n : nodes_) producer_[g_.op_of[n]->output().get()] = n;
        for (auto n : nodes_) {
            for (auto& t : g_.op_of[n]->inputs())
                if (auto p = producer_.find(t.get()); p != producer_.end()) {
                    auto& v = consumers_[g_.graph.id(p->second)];
                    if (std::find(v.begin(), v.end(), n) == v.end()) v.push_back(n);
                    auto& w = producers_[g_.graph.id(n)];
                    if (std::find(w.begin(), w.end(), p->second) == w.end()) w.push_back(p->second);
                }
        }
        assigned_.assign(static_cast<std::size_t>(g_.graph.maxNodeId() + 1), -1);
    }

    std::string type_of(Node n) const { return std::string(g_.op_of[n]->type_name()); }
    const std::vector<Node>& consumers(Node n) const {
        static const std::vector<Node> none;
        auto it = consumers_.find(g_.graph.id(n));
        return it == consumers_.end() ? none : it->second;
    }
    const std::vector<Node>& producers(Node n) const {
        static const std::vector<Node> none;
        auto it = producers_.find(g_.graph.id(n));
        return it == producers_.end() ? none : it->second;
    }

    static bool is_activation(const std::string& t) {
        return t == "Sigmoid" || t == "GELU" || t == "SiLU" || t == "LeakyReLU" || t == "ReLU" || t == "Tanh";
    }
    static bool is_logic2(const std::string& t) { return t == "ProductAnd" || t == "GoedelAnd" || t == "ProductOr" || t == "GoedelOr"; }
    // producer type -> consumer type pairs that may live in one chain
    static bool pair_ok(const std::string& p, const std::string& c) {
        if (p == "Linear") return is_activation(c);
        if (p == "Sigmoid") return c == "Slice";
        if (p == "Slice") return is_logic2(c);
        if (is_logic2(p)) return c == "Logit";
        return false;
    }

    // Would contracting `s` create a cycle? (a path leaving the set and coming back)
    bool creates_cycle(const std::set<int>& s) const {
        std::queue<Node> q;
        std::set<int> seen;
        for (int id : s)
            for (Digraph::OutArcIt a(g_.graph, g_.graph.nodeFromId(id)); a != lemon::INVALID; ++a) {
                Node t = g_.graph.target(a);
                if (!s.contains(g_.graph.id(t)) && seen.insert(g_.graph.id(t)).second) q.push(t);
            }
        while (!q.empty()) {
            Node u = q.front();
            q.pop();
            for (Digraph::OutArcIt a(g_.graph, u); a != lemon::INVALID; ++a) {
                Node t = g_.graph.target(a);
                if (s.contains(g_.graph.id(t))) return true;
                if (seen.insert(g_.graph.id(t)).second) q.push(t);
            }
        }
        return false;
    }

    void commit(Cluster::Kind kind, std::set<int> ids, std::size_t head_sum = 0) {
        Cluster c{kind, {}, head_sum};
        for (int id : ids) c.members.push_back(g_.graph.nodeFromId(id));
        std::sort(c.members.begin(), c.members.end(), [&](Node a, Node b) { return topo_pos_.at(g_.graph.id(a)) < topo_pos_.at(g_.graph.id(b)); });
        for (int id : ids) assigned_[static_cast<std::size_t>(id)] = static_cast<int>(clusters_.size());
        clusters_.push_back(std::move(c));
    }

    void find_chains() {
        constexpr std::size_t kMaxChain = 8;
        for (auto it = topo_.rbegin(); it != topo_.rend(); ++it) {
            Node exit = *it;
            if (assigned_[static_cast<std::size_t>(g_.graph.id(exit))] >= 0) continue;
            const std::string et = type_of(exit);
            if (et != "Logit" && !is_activation(et)) continue;
            std::set<int> s{g_.graph.id(exit)};
            for (bool grew = true; grew && s.size() < kMaxChain;) {
                grew = false;
                for (int id : std::vector<int>(s.begin(), s.end())) {
                    for (Node p : producers(g_.graph.nodeFromId(id))) {
                        const int pid = g_.graph.id(p);
                        if (s.contains(pid) || assigned_[static_cast<std::size_t>(pid)] >= 0 || s.size() >= kMaxChain) continue;
                        const auto& cons = consumers(p);
                        bool ok = !cons.empty();
                        for (Node c : cons) ok = ok && s.contains(g_.graph.id(c)) && pair_ok(type_of(p), type_of(c));
                        if (ok) { s.insert(pid); grew = true; }
                    }
                }
            }
            if (s.size() >= 2 && !creates_cycle(s)) commit(Cluster::Kind::Chain, s);
        }
    }

    void find_affine_runs() {
        auto is_scalar = [&](Node n) { return type_of(n) == "ScalarAlgebra"; };
        auto is_sum = [&](Node n) { return type_of(n) == "CellWiseSum"; };
        auto free_node = [&](Node n) { return assigned_[static_cast<std::size_t>(g_.graph.id(n))] < 0; };
        auto sole_next = [&](Node n) -> std::optional<Node> {  // the only data consumer, if it is a free ScalarAlgebra
            const auto& c = consumers(n);
            if (c.size() == 1 && is_scalar(c[0]) && free_node(c[0]) && g_.op_of[c[0]]->inputs().size() == 1 &&
                g_.op_of[c[0]]->inputs()[0].get() == g_.op_of[n]->output().get())
                return c[0];
            return std::nullopt;
        };
        for (Node n : topo_) {
            if (!free_node(n) || !(is_scalar(n) || is_sum(n))) continue;
            // a head is a node that is not itself the continuation of another run
            if (is_scalar(n))
                if (producers(n).size() == 1) {
                    Node p = producers(n)[0];
                    if (free_node(p) && (is_scalar(p) || is_sum(p)) && sole_next(p) && *sole_next(p) == n) continue;
                }
            std::set<int> ids{g_.graph.id(n)};
            Node last = n;
            while (auto nx = sole_next(last)) {
                ids.insert(g_.graph.id(*nx));
                last = *nx;
            }
            const std::size_t scalars = ids.size() - (is_sum(n) ? 1 : 0);
            if (scalars >= 1 && ids.size() >= 2 && !creates_cycle(ids)) commit(Cluster::Kind::Affine, ids, is_sum(n) ? 1 : 0);
        }
    }

    // Pointwise clusters: a linear chain  [Linear] -> stage -> ... -> stage  where every member but the exit has the next
    // member as its ONLY data consumer. Only for the std backend (the kernel works on NdVec memory directly).
    void find_pointwise() {
        if constexpr (std::is_same_v<A, NdVec>) {
            if (!jit_options().pointwise) return;  // off by default: measured slower than the un-fused graph, see JitOptions
            using PW = FusedPointwiseOp<A>;
            auto stage = [&](Node n) { return PW::stage_of(*g_.op_of[n]).has_value(); };
            auto free_node = [&](Node n) { return assigned_[static_cast<std::size_t>(g_.graph.id(n))] < 0; };
            for (auto it = topo_.rbegin(); it != topo_.rend(); ++it) {
                Node exit = *it;
                if (!free_node(exit) || !stage(exit)) continue;
                std::vector<Node> rev{exit};
                Node cur = exit;
                while (rev.size() < PW::kMaxStages + 1) {
                    const auto& ps = producers(cur);
                    if (ps.size() != 1) break;
                    Node p = ps[0];
                    const auto& cons = consumers(p);
                    const bool sole = cons.size() == 1 && cons[0] == cur && g_.op_of[cur]->inputs().size() == 1 &&
                                      g_.op_of[cur]->inputs()[0].get() == g_.op_of[p]->output().get();
                    if (!free_node(p) || !sole) break;
                    const bool is_linear = PW::is_head(type_of(p));
                    if (!is_linear && !stage(p)) break;
                    rev.push_back(p);
                    cur = p;
                    if (is_linear) break;
                }
                if (rev.size() < 2) continue;
                std::set<int> ids;
                for (Node n : rev) ids.insert(g_.graph.id(n));
                if (!creates_cycle(ids)) commit(Cluster::Kind::Pointwise, ids);
            }
        }
    }

    // ---- merge pass -------------------------------------------------------------------------------------------------
    using MK = typename FusedMergedOp<A>::Kind;

    std::optional<MK> family_of(Node n) const {
        const OpNode<A>& op = *g_.op_of[n];
        const std::string t(op.type_name());
        if (t == "CellWiseSum") return MK::Sum;
        if (t == "HadamardProduct" || t == "ProductAnd") return MK::Prod;
        if (t == "ProductOr") return MK::ProdOr;
        if (t == "GoedelAnd") return MK::Min;
        if (t == "GoedelOr") return MK::Max;
        if (t == "EinsteinSum") return MK::Einsum;
        if (t == "AlternativeFuzzy") {
            const auto& P = op.effective_params();
            const bool prod = P.get_string("t_norm", "Product") == "Product", land = P.get_string("op_type", "AND") == "AND";
            return prod ? (land ? MK::Prod : MK::ProdOr) : (land ? MK::Min : MK::Max);
        }
        if (t == "Logical" && op.effective_params().get_string("mode", "and") == "not") return MK::Not;
        return std::nullopt;
    }

    // Can the producer of input `idx` of `n` be absorbed (family, single consumer, used once, free)? Position rules are applied by the caller.
    std::optional<Node> absorbable(Node n, std::size_t idx, MK fam, const std::set<int>& taken) const {
        const auto& ins = g_.op_of[n]->inputs();
        auto pit = producer_.find(ins[idx].get());
        if (pit == producer_.end()) return std::nullopt;
        Node p = pit->second;
        const int pid = g_.graph.id(p);
        if (assigned_[static_cast<std::size_t>(pid)] >= 0 || taken.contains(pid)) return std::nullopt;
        if (family_of(p) != fam) return std::nullopt;
        const auto& cons = consumers(p);
        if (cons.size() != 1 || cons[0] != n) return std::nullopt;
        if (std::count_if(ins.begin(), ins.end(), [&](const auto& t) { return t.get() == ins[idx].get(); }) != 1) return std::nullopt;
        return p;
    }

    struct MergeBuild {
        std::set<int> ids;
        std::vector<std::shared_ptr<Tensor<A>>> leaves;
    };

    // Leaves in evaluation order; an inner operator is absorbed only where the float association order is preserved.
    void collect_leaves(Node n, MK fam, MergeBuild& mb) const {
        const auto& ins = g_.op_of[n]->inputs();
        std::vector<std::size_t> order(ins.size());
        for (std::size_t i = 0; i < ins.size(); ++i) order[i] = i;
        const bool order_free = fam == MK::Min || fam == MK::Max;
        std::optional<Node> a0 = absorbable(n, 0, fam, mb.ids);
        std::optional<Node> a1 = ins.size() == 2 ? absorbable(n, 1, fam, mb.ids) : std::nullopt;
        std::vector<std::optional<Node>> take(ins.size());
        if (order_free) {
            for (std::size_t i = 0; i < ins.size(); ++i) take[i] = absorbable(n, i, fam, mb.ids);
        } else if (a0) {
            take[0] = a0;
        } else if (a1) {  // x*y == y*x and x+y == y+x bitwise: the inner operand may go first
            take[1] = a1;
            order = {1, 0};
        }
        for (std::size_t i : order) {
            if (take[i]) {
                mb.ids.insert(g_.graph.id(*take[i]));
                collect_leaves(*take[i], fam, mb);
            } else mb.leaves.push_back(ins[i]);
        }
    }

    // ---- einsum: build one term list with a rewritten equation --------------------------------------------------------
    struct EinTerm {
        std::vector<std::string> labels;
        std::vector<std::shared_ptr<Tensor<A>>> leaves;
        std::string out;
    };
    static std::optional<char> fresh_label(std::string& used) {
        for (char c = 'a'; c <= 'z'; ++c)
            if (used.find(c) == std::string::npos) return used += c, c;
        for (char c = 'A'; c <= 'Z'; ++c)
            if (used.find(c) == std::string::npos) return used += c, c;
        return std::nullopt;
    }
    std::optional<EinTerm> ein_collect(Node n, std::set<int>& ids, std::string& used) const {
        const auto& ins = g_.op_of[n]->inputs();
        EinsumSpec spec;
        try { spec = EinsumSpec::parse(g_.op_of[n]->effective_params().get_string("equation", ""), ins.size()); } catch (const std::exception&) { return std::nullopt; }
        for (auto& s : spec.inputs) for (char c : s) if (used.find(c) == std::string::npos) used += c;
        for (char c : spec.output) if (used.find(c) == std::string::npos) used += c;
        EinTerm T;
        T.out = spec.output;
        for (std::size_t k = 0; k < ins.size(); ++k) {
            std::optional<EinTerm> inner;
            std::set<int> sub;
            if (auto p = absorbable(n, k, MK::Einsum, ids)) {
                sub = ids;
                sub.insert(g_.graph.id(*p));
                std::string used_try = used;
                inner = ein_collect(*p, sub, used_try);
                if (inner && inner->out.size() == spec.inputs[k].size()) {
                    std::map<char, char> rename;
                    bool ok = true;
                    for (std::size_t m = 0; m < inner->out.size() && ok; ++m) {
                        auto [it, fresh] = rename.emplace(inner->out[m], spec.inputs[k][m]);
                        ok = fresh;  // two output labels mapped onto one = diagonal: not merged
                    }
                    for (auto& L : inner->labels)
                        for (char c : L)
                            if (ok && !rename.contains(c)) {
                                auto f = fresh_label(used_try);
                                if (!f) ok = false; else rename[c] = *f;
                            }
                    if (ok) {
                        for (auto& L : inner->labels) {
                            std::string r;
                            for (char c : L) r += rename.at(c);
                            T.labels.push_back(r);
                        }
                        for (auto& t : inner->leaves) T.leaves.push_back(t);
                        ids = sub;
                        used = used_try;
                        continue;
                    }
                }
            }
            T.labels.push_back(spec.inputs[k]);
            T.leaves.push_back(ins[k]);
        }
        return T;
    }

    // CellWiseSum(x, Prod-tree) -> ONE operator  out = x + f1*f2*...  (FusedMergedOp::Kind::SumProd). The product's own output (and its gradient) disappears:
    // one forward pass instead of two, and the Sum's backward is folded into the product's. Needs clipping OFF (the removed node would clip its gradient).
    void find_sum_prod() {
        if (g_.grad_clip.active()) return;
        if (const char* off = std::getenv("LOGDS_NO_SUMPROD"); off && *off && *off != '0') return;  // A/B switch
        auto free_node = [&](Node n) { return assigned_[static_cast<std::size_t>(g_.graph.id(n))] < 0; };
        for (auto it = topo_.rbegin(); it != topo_.rend(); ++it) {
            Node exit = *it;
            if (!free_node(exit) || family_of(exit) != MK::Sum || g_.op_of[exit]->inputs().size() != 2) continue;
            for (std::size_t k : {std::size_t{1}, std::size_t{0}}) {  // the product operand: the last one first
                std::set<int> taken{g_.graph.id(exit)};
                auto p = absorbable(exit, k, MK::Prod, taken);
                if (!p) continue;
                MergeBuild mb;
                mb.ids = {g_.graph.id(exit), g_.graph.id(*p)};
                collect_leaves(*p, MK::Prod, mb);
                if (mb.leaves.size() < 2) continue;
                Cluster c;
                c.kind = Cluster::Kind::Merge;
                c.merge_kind = MK::SumProd;
                c.merge_leaves.push_back(g_.op_of[exit]->inputs()[1 - k]);
                for (auto& t : mb.leaves) c.merge_leaves.push_back(t);
                if (creates_cycle(mb.ids)) continue;
                for (int id : mb.ids) c.members.push_back(g_.graph.nodeFromId(id));
                std::sort(c.members.begin(), c.members.end(), [&](Node a, Node b) { return topo_pos_.at(g_.graph.id(a)) < topo_pos_.at(g_.graph.id(b)); });
                for (int id : mb.ids) assigned_[static_cast<std::size_t>(id)] = static_cast<int>(clusters_.size());
                clusters_.push_back(std::move(c));
                break;
            }
        }
    }

    void find_merges() {
        auto free_node = [&](Node n) { return assigned_[static_cast<std::size_t>(g_.graph.id(n))] < 0; };
        for (auto it = topo_.rbegin(); it != topo_.rend(); ++it) {
            Node exit = *it;
            if (!free_node(exit)) continue;
            auto fam = family_of(exit);
            if (!fam) continue;
            // Clipping is a non-linear step between the operators of a tree. Removing inner nodes removes their clips:
            //   * Prod / ProdOr / Einsum (the gradient of an inner node is a product of the others): only when clipping is OFF;
            //   * Sum / Min / Max / Not (masks and sums): exact whenever clip_node >= clip_contribution (idempotent nesting).
            if (*fam == MK::Prod || *fam == MK::ProdOr || *fam == MK::Einsum) {
                if (g_.grad_clip.active()) continue;
            } else if (!g_.grad_clip.nested_idempotent()) continue;
            Cluster c;
            c.kind = Cluster::Kind::Merge;
            std::set<int> ids;
            if (*fam == MK::Einsum) {
                std::string used;
                std::set<int> taken{g_.graph.id(exit)};
                auto T = ein_collect(exit, taken, used);
                if (!T || taken.size() < 2) continue;
                std::string eq;
                for (std::size_t i = 0; i < T->labels.size(); ++i) eq += (i ? "," : "") + T->labels[i];
                c.merge_equation = eq + "->" + T->out;
                c.merge_leaves = T->leaves;
                c.merge_kind = MK::Einsum;
                ids = taken;
            } else {
                MergeBuild mb;
                mb.ids.insert(g_.graph.id(exit));
                collect_leaves(exit, *fam, mb);
                if (mb.ids.size() < 2) continue;
                c.merge_leaves = mb.leaves;
                c.merge_kind = *fam;
                if (*fam == MK::Not) {
                    c.merge_kind = mb.ids.size() % 2 == 0 ? MK::Identity : MK::Not;
                }
                ids = mb.ids;
            }
            if (creates_cycle(ids)) continue;
            for (int id : ids) c.members.push_back(g_.graph.nodeFromId(id));
            std::sort(c.members.begin(), c.members.end(), [&](Node a, Node b) { return topo_pos_.at(g_.graph.id(a)) < topo_pos_.at(g_.graph.id(b)); });
            for (int id : ids) assigned_[static_cast<std::size_t>(id)] = static_cast<int>(clusters_.size());
            clusters_.push_back(std::move(c));
        }
    }

    // ---- sparsity analysis (einsum) --------------------------------------------------------------------------------------
    // Which operands of an EinsteinSum may hold many exact zeros? Only those are worth MEASURING (one pass over the operand) by the einsum
    // engine, which then converts them to Compressed Sparse Fibers if its cost model says so. A tensor "may be sparse" if
    //   * it is a graph INPUT (data arrive at run time, the engine measures them), or a PARAMETER whose initial value already is sparse;
    //   * it is produced by an op that keeps zeros at zero from sparse operands: ReLU, LeakyReLU, Tanh, SiLU, GELU, Square, Abs, Sqrt, views
    //     (Reshape / Permute / Squeeze / Slice) of a sparse tensor; HadamardProduct / ProductAnd of ANY sparse factor (0 * y = 0);
    //     CellWiseSum / EinsteinSum only if ALL operands are sparse.
    // Sigmoid, Exp, Log, Softmax, Linear (bias) and everything unknown yield dense tensors, so an einsum fed by them is never scanned.
    // The mask only decides what is measured; the value of the einsum never depends on it beyond float rounding of the chosen plan.
    bool leaf_may_be_sparse(const std::shared_ptr<Tensor<A>>& t) {
        if (auto it = may_sparse_.find(t.get()); it != may_sparse_.end()) return it->second;
        bool s = false;
        if (t->kind == TensorKind::Input) s = true;
        else if (t->kind == TensorKind::Parameter && t->has_data()) {
            const auto v = b_->to_vector(t->data);
            std::size_t nz = 0;
            for (float f : v) nz += f != 0.f;
            s = !v.empty() && static_cast<double>(nz) <= 0.5 * static_cast<double>(v.size());
        }
        return may_sparse_[t.get()] = s;
    }
    void annotate_sparsity() {
        static const std::set<std::string> keep_one = {"ReLU", "LeakyReLU", "Tanh", "SiLU", "GELU", "Square", "Abs", "Sqrt", "Reshape", "PermuteAxes", "SqueezeAxes", "SliceTensor"};
        for (Node n : topo_) {
            const auto& op = g_.op_of[n];
            const std::string t(op->type_name());
            bool any = false, all = !op->inputs().empty();
            std::uint32_t mask = 0;
            for (std::size_t k = 0; k < op->inputs().size(); ++k) {
                const bool s = leaf_may_be_sparse(op->inputs()[k]);
                any = any || s;
                all = all && s;
                if (s && k < 32) mask |= 1u << k;
            }
            bool out = false;
            if (keep_one.contains(t)) out = op->inputs().size() == 1 && all;
            else if (t == "HadamardProduct" || t == "ProductAnd") out = any;
            else if (t == "CellWiseSum" || t == "EinsteinSum") out = all;
            may_sparse_[op->output().get()] = out;
            if (t == "EinsteinSum") {
                if (auto* e = dynamic_cast<EinsteinSumOp<A>*>(op.get())) e->set_sparse_candidates(mask);
                if (mask != 0) sparsity_log_.push_back(std::format("sparsity[EinsteinSum {}]: operands that may be sparse = 0x{:x} of {}", g_.name_of[n], mask, op->inputs().size()));
            }
        }
    }

    std::shared_ptr<GraphState<A>> run(const std::shared_ptr<GraphState<A>>& original) {
        annotate_sparsity();
        find_affine_runs();  // exact algebraic folding first: it beats looping over scalar stages
        find_pointwise();
        find_chains();
        find_sum_prod();  // before the plain merges: they would split Sum and Prod into two kernels
        find_merges();  // last: only on nodes the other passes left free
        if (clusters_.empty()) {
            original->jit_log.clear();
            return original;
        }
        // (the sparsity lines of a graph without fusion are not reported: nothing in the report changed)
        auto ng = std::make_shared<GraphState<A>>();
        ng->grad_clip = g_.grad_clip;
        ng->tensors = g_.tensors;
        ng->tracked = g_.tracked;

        // phase 2: kernels
        std::vector<OpPtr> kernel(clusters_.size());
        for (std::size_t ci = 0; ci < clusters_.size(); ++ci) {
            auto& c = clusters_[ci];
            const std::string exit_name = g_.name_of[c.members.back()];
            if (c.kind == Cluster::Kind::Chain || c.kind == Cluster::Kind::Pointwise) {
                std::vector<OpPtr> ops;
                for (Node m : c.members) ops.push_back(g_.op_of[m]);
                if (c.kind == Cluster::Kind::Pointwise) {
                    if constexpr (std::is_same_v<A, NdVec>) kernel[ci] = std::make_shared<FusedPointwiseOp<A>>(exit_name, std::move(ops), b_);
                } else kernel[ci] = std::make_shared<FusedChainOp<A>>(exit_name, std::move(ops), b_);
            } else if (c.kind == Cluster::Kind::Merge) {
                std::vector<OpPtr> ops;
                for (Node m : c.members) ops.push_back(g_.op_of[m]);
                auto merged = std::make_shared<FusedMergedOp<A>>(exit_name, c.merge_kind, c.merge_equation, c.merge_leaves, std::move(ops), b_);
                if (c.merge_kind == MK::Einsum) {
                    std::uint32_t mask = 0;
                    for (std::size_t k = 0; k < c.merge_leaves.size() && k < 32; ++k)
                        if (leaf_may_be_sparse(c.merge_leaves[k])) mask |= 1u << k;
                    merged->set_sparse_candidates(mask);
                    for (Node m : c.members) if (auto* e = dynamic_cast<EinsteinSumOp<A>*>(g_.op_of[m].get())) if (e->grad_pattern()) merged->set_grad_pattern(true);   // the merged node inherits the flag of the einsums it absorbed
                    if (mask != 0) sparsity_log_.push_back(std::format("sparsity[Einsum {}]: operands that may be sparse = 0x{:x} of {}", exit_name, mask, c.merge_leaves.size()));
                }
                kernel[ci] = merged;
            } else {
                OpPtr head;
                std::vector<OpPtr> scalars;
                for (std::size_t k = 0; k < c.members.size(); ++k) (k < c.head_sum ? head : scalars.emplace_back()) = g_.op_of[c.members[k]];
                kernel[ci] = std::make_shared<FusedScalarAffineOp<A>>(exit_name, head, std::move(scalars), b_);
            }
            std::string line = std::format("{} <- ", exit_name);
            for (Node m : c.members) line += g_.name_of[m] + (m == c.members.back() ? "" : ", ");
            for (Node m : c.members) ng->expansion_names[exit_name].push_back(g_.name_of[m]);
            kernel[ci]->set_grad_clip(g_.grad_clip);
            ng->jit_log.push_back(std::format("{} {}", c.kind == Cluster::Kind::Chain ? "chain " : c.kind == Cluster::Kind::Pointwise ? "pointwise" : c.kind == Cluster::Kind::Merge ? std::format("merge[{}]", FusedMergedOp<A>::kind_name(c.merge_kind)) : "affine", line));
        }

        // phase 3: rebuild. New node for every untouched node (original position) and for every cluster (at its exit).
        std::unordered_map<int, Node> new_of;          // original node id -> new node (cluster members map to the fused node)
        std::vector<std::pair<Node, OpPtr>> created;   // new node, operator
        for (Node n : nodes_) {
            const int id = g_.graph.id(n);
            const int ci = assigned_[static_cast<std::size_t>(id)];
            if (ci >= 0 && clusters_[static_cast<std::size_t>(ci)].members.back() != n) continue;  // absorbed (not the exit)
            OpPtr op = ci >= 0 ? kernel[static_cast<std::size_t>(ci)] : g_.op_of[n];
            Node nn = ng->graph.addNode();
            ng->name_of[nn] = g_.name_of[n];
            ng->op_of[nn] = op;
            ng->node_by_name.emplace(g_.name_of[n], nn);
            ng->producer_of.emplace(op->output().get(), nn);
            new_of.emplace(id, nn);
            created.emplace_back(nn, op);
        }
        for (std::size_t ci = 0; ci < clusters_.size(); ++ci) {
            Node fused = new_of.at(g_.graph.id(clusters_[ci].members.back()));
            for (Node m : clusters_[ci].members) {
                new_of[g_.graph.id(m)] = fused;
                if (m != clusters_[ci].members.back()) ng->absorbed.emplace(g_.name_of[m], g_.name_of[clusters_[ci].members.back()]);
            }
        }
        // arcs: data producers of the surviving operators + the declared (ordering) edges of the original graph
        std::unordered_map<int, std::vector<Node>> parents_of;  // new node id -> parents (new nodes), deterministic order
        auto add_parent = [&](Node child, Node parent) {
            if (child == parent) return;
            auto& v = parents_of[ng->graph.id(child)];
            if (std::find(v.begin(), v.end(), parent) == v.end()) v.push_back(parent);
        };
        for (auto& [nn, op] : created)
            for (auto& t : op->inputs())
                if (auto p = ng->producer_of.find(t.get()); p != ng->producer_of.end()) add_parent(nn, p->second);
        for (Node n : nodes_)
            for (auto a : g_.in_arcs(n)) add_parent(new_of.at(g_.graph.id(n)), new_of.at(g_.graph.id(g_.graph.source(a))));
        for (auto& [nn, op] : created) {
            for (Node p : parents_of[ng->graph.id(nn)]) {
                auto arc = ng->graph.addArc(p, nn);
                const auto* out = ng->op_of[p]->output().get();
                auto& slots = ng->feeds[arc];
                for (std::size_t i = 0; i < op->inputs().size(); ++i)
                    if (op->inputs()[i].get() == out) slots.push_back(i);
            }
        }
        if (!ng->acyclic()) {  // the only place where a cycle can appear: contracting clusters
            original->jit_log = {"jit: contrazione rifiutata (ciclo), grafo lasciato invariato"};
            return original;
        }
        ng->jit_log.insert(ng->jit_log.begin(), std::format("jit: {} -> {} nodi", nodes_.size(), created.size()));
        for (auto& l : sparsity_log_) ng->jit_log.push_back(l);
        return ng;
    }

    const GraphState<A>& g_;
    BackendPtr b_;
    std::vector<Node> nodes_, topo_;
    std::unordered_map<int, std::size_t> topo_pos_;
    std::unordered_map<const Tensor<A>*, Node> producer_;
    std::unordered_map<int, std::vector<Node>> consumers_, producers_;
    std::unordered_map<const Tensor<A>*, bool> may_sparse_;  // sparsity analysis (annotate_sparsity)
    std::vector<std::string> sparsity_log_;
    std::vector<int> assigned_;
    std::vector<Cluster> clusters_;
};

}  // namespace logds::AGREE
