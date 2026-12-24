// graph_state.hpp - the DAG storage shared by TapeBuilder and GradientTape, built on a Lemon SmartDigraph.
//
//  * lemon::SmartDigraph                         the topology (nodes = operations, arcs = parent links)
//  * SmartDigraph::NodeMap<shared_ptr<OpNode>>   node -> operator instance   (python: op_map)
//  * SmartDigraph::NodeMap<std::string>          node -> operation name
//  * SmartDigraph::ArcMap<vector<size_t>>        arc  -> input slots of the child fed by the parent's output
#pragma once
#include <lemon/core.h>
#include <lemon/connectivity.h>
#include <lemon/smart_graph.h>

#include <algorithm>
#include <cmath>
#include <stdexcept>

#include "logds/AGREE/computation_graph/components/nodes/op_node.hpp"
#include "logds/AGREE/utilities/OrderedMap.hpp"

namespace logds::AGREE {

using Digraph = lemon::SmartDigraph;

template <class A>
struct GraphState {
    Digraph graph;
    Digraph::NodeMap<std::shared_ptr<OpNode<A>>> op_of{graph};
    Digraph::NodeMap<std::string> name_of{graph};
    Digraph::ArcMap<std::vector<std::size_t>> feeds{graph};
    std::unordered_map<std::string, Digraph::Node> node_by_name;
    std::unordered_map<const Tensor<A>*, Digraph::Node> producer_of;  // output tensor -> the node that computes it
    OrderedMap<std::shared_ptr<Tensor<A>>> tensors;  // tensors_registry
    OrderedMap<std::shared_ptr<Tensor<A>>> tracked;  // tracked_parameters
    std::unordered_map<std::string, std::string> absorbed;  // JIT: name of an original node -> name of the fused node that replaced it
    GradClip grad_clip;  // gradient clipping policy of the tape (see grad_clip.hpp)
    std::vector<std::string> jit_log;
    // fused node name -> names of the original nodes it replaces (topological order, exit last); same order as op->expanded()
    std::unordered_map<std::string, std::vector<std::string>> expansion_names;                       // JIT: one line per fusion performed
    // ---- cycles (feedback) --------------------------------------------------------------------------------------------------------------------------------
    // A cycle is declared, never inferred: a STATE tensor (declare_state) is read by its consumers like an input and is bound to the output of a producer node (feedback()), which closes the loop. The
    // binding adds an arc producer -> consumer marked `feedback_arc`; every DAG routine (topological order, layers) ignores those arcs, so the order of one iteration is still a topological one, and the
    // strongly connected components of the FULL graph (lemon::stronglyConnectedComponents; lemon::connectedComponents is for undirected graphs only) say which parts iterate.
    //   FixedPoint  the component is iterated until the state stops changing; backward solves the adjoint system of the same component (implicit differentiation, no history).
    //   Recurrence  the component runs `steps` times, the state of step t being the producer's output of step t-1; backward is BPTT over the stored states (the activations are recomputed per step).
    enum class LoopMode { FixedPoint, Recurrence };
    struct LoopSpec { LoopMode mode = LoopMode::FixedPoint; int steps = 1; double tol = 1e-6; int max_iter = 200; bool throw_if_not_converged = true; };
    struct Feedback { std::shared_ptr<Tensor<A>> state; Digraph::Node producer; A initial; };
    Digraph::ArcMap<char> feedback_arc{graph};
    std::vector<Feedback> feedbacks;
    LoopSpec loop;
    bool has_feedback() const { return !feedbacks.empty(); }
    GraphState() = default;
    GraphState(const GraphState&) = delete;
    GraphState& operator=(const GraphState&) = delete;

    // Nodes in insertion order (Lemon's NodeIt walks the ids backwards).
    std::vector<Digraph::Node> nodes() const {
        std::vector<Digraph::Node> v;
        for (int i = 0; i <= graph.maxNodeId(); ++i) v.push_back(graph.nodeFromId(i));
        return v;
    }
    // Lemon's OutArcIt/InArcIt enumerate the newest arc first; networkx walks insertion order.
    std::vector<Digraph::Arc> out_arcs(Digraph::Node n) const {
        std::vector<Digraph::Arc> v;
        for (Digraph::OutArcIt a(graph, n); a != lemon::INVALID; ++a) v.push_back(a);
        std::reverse(v.begin(), v.end());
        return v;
    }
    std::vector<Digraph::Arc> in_arcs(Digraph::Node n) const {
        std::vector<Digraph::Arc> v;
        for (Digraph::InArcIt a(graph, n); a != lemon::INVALID; ++a) v.push_back(a);
        std::reverse(v.begin(), v.end());
        return v;
    }
    // Execution order. A DAG is guaranteed by construction (an operator can only consume tensors that already exist) and, for the one step
    // that could break it (JIT contraction), verified once with acyclic(): NO cycle check on the execution path.
    // Because producers are always inserted before their consumers, the node ids ARE a topological order: O(V), no sort. One O(E) pass
    // confirms it (every arc goes from a lower to a higher id); otherwise (clusters contracted out of order) a Kahn pass over flat arrays
    // builds the order. The result is cached (keyed on node / arc counts, so adding operations invalidates it).
    // NOTE: networkx.topological_sort (Python) orders by generations; the two orders can differ, which only changes the float summation
    // order of a gradient that has three or more consumers.
    bool acyclic() const { return lemon::dag(graph); }  // Lemon: O(V+E); false when a feedback is declared (the full graph has the cycle)
    const std::vector<Digraph::Node>& topological_order() const {
        if (topo_valid_ && topo_nodes_ == graph.nodeNum() && topo_arcs_ == graph.arcNum()) return topo_cache_;
        const int n = graph.nodeNum();
        bool by_id = true;
        for (Digraph::ArcIt a(graph); a != lemon::INVALID && by_id; ++a) if (!feedback_arc[a]) by_id = graph.id(graph.source(a)) < graph.id(graph.target(a));
        topo_cache_.clear();
        topo_cache_.reserve(static_cast<std::size_t>(n));
        if (by_id) {
            for (int i = 0; i <= graph.maxNodeId(); ++i) topo_cache_.push_back(graph.nodeFromId(i));
        } else {
            std::vector<int> indeg(static_cast<std::size_t>(graph.maxNodeId() + 1), 0);
            for (Digraph::ArcIt a(graph); a != lemon::INVALID; ++a) if (!feedback_arc[a]) ++indeg[static_cast<std::size_t>(graph.id(graph.target(a)))];
            for (int i = 0; i <= graph.maxNodeId(); ++i)
                if (indeg[static_cast<std::size_t>(i)] == 0) topo_cache_.push_back(graph.nodeFromId(i));
            for (std::size_t head = 0; head < topo_cache_.size(); ++head)  // the vector doubles as the Kahn queue
                for (Digraph::OutArcIt a(graph, topo_cache_[head]); a != lemon::INVALID; ++a) {
                    if (feedback_arc[a]) continue;
                    const auto c = graph.target(a);
                    if (--indeg[static_cast<std::size_t>(graph.id(c))] == 0) topo_cache_.push_back(c);
                }
        }
        topo_nodes_ = n;
        topo_arcs_ = graph.arcNum();
        topo_valid_ = true;
        return topo_cache_;
    }

    // Layered schedule of the DAG (cached with the order): layer(v) = 0 for sources, else 1 + max layer of the predecessors. All the
    // nodes of one layer are independent in the forward pass. In the backward pass two nodes of a layer conflict only if they share an
    // input tensor (both would accumulate into its gradient), which is precomputed in layer_conflict_free().
    struct Layers {
        std::vector<std::vector<Digraph::Node>> nodes;
        std::vector<char> conflict_free;
    };
    const Layers& layers() const {
        topological_order();  // refreshes the validity stamp
        if (layers_valid_ && layers_nodes_ == topo_nodes_ && layers_arcs_ == topo_arcs_) return layers_cache_;
        std::vector<int> level(static_cast<std::size_t>(graph.maxNodeId() + 1), 0);
        int top = -1;
        for (auto v : topo_cache_) {  // order => predecessors are final before v
            int l = 0;
            for (Digraph::InArcIt a(graph, v); a != lemon::INVALID; ++a) if (!feedback_arc[a]) l = std::max(l, level[static_cast<std::size_t>(graph.id(graph.source(a)))] + 1);
            level[static_cast<std::size_t>(graph.id(v))] = l;
            top = std::max(top, l);
        }
        layers_cache_.nodes.assign(static_cast<std::size_t>(top + 1), {});
        for (auto v : topo_cache_) layers_cache_.nodes[static_cast<std::size_t>(level[static_cast<std::size_t>(graph.id(v))])].push_back(v);
        layers_cache_.conflict_free.assign(layers_cache_.nodes.size(), 1);
        for (std::size_t l = 0; l < layers_cache_.nodes.size(); ++l) {
            std::vector<const void*> seen;
            for (auto v : layers_cache_.nodes[l])
                for (auto& t : op_of[v]->inputs()) seen.push_back(t.get());
            std::sort(seen.begin(), seen.end());
            if (std::adjacent_find(seen.begin(), seen.end()) != seen.end()) layers_cache_.conflict_free[l] = 0;
        }
        layers_nodes_ = topo_nodes_;
        layers_arcs_ = topo_arcs_;
        layers_valid_ = true;
        return layers_cache_;
    }

    // The schedule: the strongly connected components of the full graph in topological order of the condensation (which is a DAG), each with its nodes in the order of one iteration. A component
    // iterates (`cyclic`) when a feedback's producer is inside it. Cached with the order.
    struct Stage { std::vector<Digraph::Node> nodes; bool cyclic = false; std::vector<std::size_t> fb; };
    const std::vector<Stage>& stages() const {
        const auto& order = topological_order();
        if (stages_valid_ && stages_nodes_ == topo_nodes_ && stages_arcs_ == topo_arcs_ && stages_fb_ == feedbacks.size()) return stages_cache_;
        Digraph::NodeMap<int> comp(graph);
        const int nc = lemon::stronglyConnectedComponents(graph, comp);   // "no arc goes from a higher numbered component to a lower one": the numbering is a topological order
        stages_cache_.assign(static_cast<std::size_t>(nc), {});
        for (auto v : order) {
            auto& nodes = stages_cache_[static_cast<std::size_t>(comp[v])].nodes;
            group_[v] = comp[v]; order_in_group_[v] = static_cast<int>(nodes.size());   // every node knows its group (strongly connected component) and its place in the group's topological order
            nodes.push_back(v);
        }
        for (std::size_t i = 0; i < feedbacks.size(); ++i) { auto& st = stages_cache_[static_cast<std::size_t>(comp[feedbacks[i].producer])]; st.cyclic = true; st.fb.push_back(i); }
        stages_nodes_ = topo_nodes_; stages_arcs_ = topo_arcs_; stages_fb_ = feedbacks.size(); stages_valid_ = true;
        return stages_cache_;
    }
    // Group id of a node (the component it belongs to; groups are numbered in topological order of the condensation) and its position in the topological order of the group. A group of one node is an
    // ordinary node; a group that holds a feedback producer iterates.
    int group_of(Digraph::Node n) const { stages(); return group_[n]; }
    int order_in_group(Digraph::Node n) const { stages(); return order_in_group_[n]; }
    // The schedule seen by the optimisations: a cyclic stage is a segment of its own (it iterates); the maximal runs of consecutive acyclic stages are the acyclic regions, each with its own layered
    // schedule (levels counted inside the region, its predecessors outside are already done). Layer parallelism and the in-place execution live inside the acyclic regions.
    struct Segment { bool cyclic = false; std::size_t stage = 0; Layers layers; std::vector<Digraph::Node> nodes; };
    const std::vector<Segment>& segments() const {
        const auto& S = stages();
        if (segments_valid_ && segments_nodes_ == topo_nodes_ && segments_arcs_ == topo_arcs_ && segments_fb_ == feedbacks.size()) return segments_cache_;
        segments_cache_.clear();
        std::vector<int> level(static_cast<std::size_t>(graph.maxNodeId() + 1), 0);
        std::vector<char> in_region(static_cast<std::size_t>(graph.maxNodeId() + 1), 0);
        for (std::size_t i = 0; i < S.size();) {
            Segment seg; seg.cyclic = S[i].cyclic; seg.stage = i;
            if (S[i].cyclic) { seg.nodes = S[i].nodes; segments_cache_.push_back(std::move(seg)); ++i; continue; }
            for (; i < S.size() && !S[i].cyclic; ++i) for (auto v : S[i].nodes) { seg.nodes.push_back(v); in_region[static_cast<std::size_t>(graph.id(v))] = 1; }
            int top = -1;
            for (auto v : seg.nodes) {
                int l = 0;
                for (Digraph::InArcIt a(graph, v); a != lemon::INVALID; ++a) { const auto u = static_cast<std::size_t>(graph.id(graph.source(a))); if (in_region[u] && !feedback_arc[a]) l = std::max(l, level[u] + 1); }
                level[static_cast<std::size_t>(graph.id(v))] = l; top = std::max(top, l);
            }
            seg.layers.nodes.assign(static_cast<std::size_t>(top + 1), {});
            for (auto v : seg.nodes) seg.layers.nodes[static_cast<std::size_t>(level[static_cast<std::size_t>(graph.id(v))])].push_back(v);
            seg.layers.conflict_free.assign(seg.layers.nodes.size(), 1);
            for (std::size_t l = 0; l < seg.layers.nodes.size(); ++l) {
                std::vector<const void*> seen;
                for (auto v : seg.layers.nodes[l]) for (auto& t : op_of[v]->inputs()) seen.push_back(t.get());
                std::sort(seen.begin(), seen.end());
                if (std::adjacent_find(seen.begin(), seen.end()) != seen.end()) seg.layers.conflict_free[l] = 0;
            }
            for (auto v : seg.nodes) in_region[static_cast<std::size_t>(graph.id(v))] = 0;
            segments_cache_.push_back(std::move(seg));
        }
        segments_nodes_ = topo_nodes_; segments_arcs_ = topo_arcs_; segments_fb_ = feedbacks.size(); segments_valid_ = true;
        return segments_cache_;
    }
    // ids of the nodes inside a cyclic stage (what the optimisations must leave alone)
    std::vector<char> cyclic_node_mask() const {
        std::vector<char> m(static_cast<std::size_t>(graph.maxNodeId() + 1), 0);
        if (feedbacks.empty()) return m;
        for (const auto& st : stages()) if (st.cyclic) for (auto v : st.nodes) m[static_cast<std::size_t>(graph.id(v))] = 1;
        return m;
    }
    // does `to` reach `from` along the forward (non-feedback) arcs, or are they the same node: the condition for a feedback arc to close a real cycle
    bool reaches_forward(Digraph::Node from, Digraph::Node to) const {
        if (from == to) return true;
        std::vector<char> seen(static_cast<std::size_t>(graph.maxNodeId() + 1), 0); std::vector<Digraph::Node> st{from}; seen[static_cast<std::size_t>(graph.id(from))] = 1;
        while (!st.empty()) {
            const auto v = st.back(); st.pop_back();
            for (Digraph::OutArcIt a(graph, v); a != lemon::INVALID; ++a) {
                if (feedback_arc[a]) continue;
                const auto c = graph.target(a); if (c == to) return true;
                if (!seen[static_cast<std::size_t>(graph.id(c))]) { seen[static_cast<std::size_t>(graph.id(c))] = 1; st.push_back(c); }
            }
        }
        return false;
    }

private:
    mutable std::vector<Stage> stages_cache_;
    mutable int stages_nodes_ = 0, stages_arcs_ = 0; mutable std::size_t stages_fb_ = 0; mutable bool stages_valid_ = false;
    mutable Digraph::NodeMap<int> group_{graph, -1}, order_in_group_{graph, -1};
    mutable std::vector<Segment> segments_cache_;
    mutable int segments_nodes_ = 0, segments_arcs_ = 0; mutable std::size_t segments_fb_ = 0; mutable bool segments_valid_ = false;
    mutable Layers layers_cache_;
    mutable int layers_nodes_ = 0, layers_arcs_ = 0;
    mutable bool layers_valid_ = false;
    mutable std::vector<Digraph::Node> topo_cache_;
    mutable int topo_nodes_ = 0, topo_arcs_ = 0;
    mutable bool topo_valid_ = false;
};

}  // namespace logds::AGREE
