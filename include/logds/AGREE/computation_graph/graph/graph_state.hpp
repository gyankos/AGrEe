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
    bool acyclic() const { return lemon::dag(graph); }  // Lemon: O(V+E)
    const std::vector<Digraph::Node>& topological_order() const {
        if (topo_valid_ && topo_nodes_ == graph.nodeNum() && topo_arcs_ == graph.arcNum()) return topo_cache_;
        const int n = graph.nodeNum();
        bool by_id = true;
        for (Digraph::ArcIt a(graph); a != lemon::INVALID && by_id; ++a) by_id = graph.id(graph.source(a)) < graph.id(graph.target(a));
        topo_cache_.clear();
        topo_cache_.reserve(static_cast<std::size_t>(n));
        if (by_id) {
            for (int i = 0; i <= graph.maxNodeId(); ++i) topo_cache_.push_back(graph.nodeFromId(i));
        } else {
            std::vector<int> indeg(static_cast<std::size_t>(graph.maxNodeId() + 1), 0);
            for (Digraph::ArcIt a(graph); a != lemon::INVALID; ++a) ++indeg[static_cast<std::size_t>(graph.id(graph.target(a)))];
            for (int i = 0; i <= graph.maxNodeId(); ++i)
                if (indeg[static_cast<std::size_t>(i)] == 0) topo_cache_.push_back(graph.nodeFromId(i));
            for (std::size_t head = 0; head < topo_cache_.size(); ++head)  // the vector doubles as the Kahn queue
                for (Digraph::OutArcIt a(graph, topo_cache_[head]); a != lemon::INVALID; ++a) {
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
            for (Digraph::InArcIt a(graph, v); a != lemon::INVALID; ++a) l = std::max(l, level[static_cast<std::size_t>(graph.id(graph.source(a)))] + 1);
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

private:
    mutable Layers layers_cache_;
    mutable int layers_nodes_ = 0, layers_arcs_ = 0;
    mutable bool layers_valid_ = false;
    mutable std::vector<Digraph::Node> topo_cache_;
    mutable int topo_nodes_ = 0, topo_arcs_ = 0;
    mutable bool topo_valid_ = false;
};

}  // namespace logds::AGREE
