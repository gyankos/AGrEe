// tape_builder.hpp - TapeBuilder<A>: fluent builder that assembles the DAG declaratively by tensor names.
#pragma once
#include "logds/AGREE/grad_engine/gradient_tape.hpp"
#include "logds/AGREE/design_patterns/ioc.hpp"
#include "logds/AGREE/computation_graph/components/nodes/JitCompiler.hpp"

namespace logds::AGREE {

template <class A>
class TapeBuilder {
public:
    using TensorPtr = std::shared_ptr<Tensor<A>>;
    using BackendPtr = std::shared_ptr<const Backend<A>>;
    // constructor injection: the IoC container wires these three collaborators
    using Dependencies = ioc::Deps<Backend<A>, OpRegistry<A>, OptimizerRegistry<A>>;

    TapeBuilder(std::shared_ptr<Backend<A>> backend, std::shared_ptr<OpRegistry<A>> ops, std::shared_ptr<OptimizerRegistry<A>> opts)
        : g_(std::make_shared<GraphState<A>>()), b_(std::move(backend)), ops_(std::move(ops)), opts_(std::move(opts)) {}
    // convenience: default (global, self-populated) registries
    explicit TapeBuilder(std::shared_ptr<Backend<A>> backend)
        : TapeBuilder(std::move(backend), non_owning(OpRegistry<A>::instance()), non_owning(OptimizerRegistry<A>::instance())) {}

    TapeBuilder& register_parameter(const std::string& name, A data, ParamOptions opt = {}) {
        Shape proto = to_shape(b_->shape(data));
        auto t = std::make_shared<Tensor<A>>(std::move(data), name, opt.requires_grad, std::move(proto), TensorKind::Parameter);
        g_->tensors.set(name, t);
        if (opt.requires_grad) g_->tracked.set(name, t);
        return *this;
    }
    TapeBuilder& register_input(const std::string& name, Shape shape_prototype) {
        g_->tensors.set(name, std::make_shared<Tensor<A>>(std::nullopt, name, false, std::move(shape_prototype), TensorKind::Input));
        return *this;
    }

    // Python: add_operation(op_type, op_name, input_tensor_names, parent_op_names=None, **kwargs)
    // DISCREPANCY[D24]: in Python the DAG edges came ONLY from `parent_op_names`; forgetting one gave a wrong
    // topological order (the child could run before its producer and read empty data) while the shape check still
    // passed. Every input that is the output of another operation now creates its edge automatically; the
    // explicit `parents` list is still honoured and may add pure ordering edges.
    TapeBuilder& add_operation(const std::string& op_type, const std::string& op_name, const std::vector<std::string>& input_tensor_names,
                               const OpOptions& options = {}) {
        std::vector<TensorPtr> resolved;
        for (auto& n : input_tensor_names) {
            if (!g_->tensors.contains(n)) throw std::invalid_argument(std::format("Il tensore richiesto '{}' non è registrato nel Grafo.", n));
            resolved.push_back(g_->tensors.at(n));
        }
        if (g_->node_by_name.contains(op_name)) throw std::invalid_argument(std::format("L'operazione '{}' esiste già.", op_name));
        auto op = ops_->create(op_type, op_name, resolved, b_, options.params);
        if (!op) throw std::invalid_argument(std::format("Tipo operazione '{}' invalido.", op_type));
        for (auto& parent : options.parents)
            if (!g_->node_by_name.contains(parent)) throw std::invalid_argument(std::format("Il nodo genitore '{}' non esiste.", parent));

        op->set_grad_clip(g_->grad_clip);
        auto node = g_->graph.addNode();
        g_->name_of[node] = op_name;
        g_->op_of[node] = std::shared_ptr<OpNode<A>>(std::move(op));
        g_->node_by_name.emplace(op_name, node);
        g_->producer_of.emplace(g_->op_of[node]->output().get(), node);
        g_->tensors.set(op_name, g_->op_of[node]->output());

        std::vector<std::string> parents;  // declared first, then the inferred ones
        for (auto& p : options.parents) parents.push_back(p);
        for (auto& t : resolved)  // deterministic: in input order
            if (auto p = g_->producer_of.find(t.get()); p != g_->producer_of.end() && p->second != node)
                parents.push_back(g_->name_of[p->second]);
        for (auto& parent : parents) {
            auto pn = g_->node_by_name.at(parent);
            if (lemon::findArc(g_->graph, pn, node) != lemon::INVALID) continue;  // DiGraph: no parallel edges
            auto arc = g_->graph.addArc(pn, node);
            auto& slots = g_->feeds[arc];
            const auto* parent_out = g_->op_of[pn]->output().get();
            for (std::size_t i = 0; i < resolved.size(); ++i)
                if (resolved[i].get() == parent_out) slots.push_back(i);
        }
        return *this;
    }
    // Gradient clipping policy (grad_clip.hpp). Call it BEFORE build(): the tapes capture the policy when they are built.
    // The default {2, 5} is the Python behaviour; GradClip::off() disables clipping, which also allows the JIT to merge product /
    // einsum trees (those rewrites are only equivalent when no clip can fire on the removed inner nodes).
    TapeBuilder& set_grad_clip(const GradClip& c) {
        g_->grad_clip = c;
        for (auto n : g_->nodes()) g_->op_of[n]->set_grad_clip(c);
        return *this;
    }
    const GradClip& grad_clip() const { return g_->grad_clip; }
    // Python: build(optimize=False). With optimize = true the graph goes through the JIT compiler (jit/JitCompiler.hpp):
    // exact chain fusion + algebraic folding of scalar runs. The builder's own graph is left untouched, so build(false)
    // and build(true) can both be called (they share the parameter tensors, hence also their gradients).
    std::unique_ptr<GradientTape<A>> build(bool optimize = false) const {
        auto tape = std::make_unique<GradientTape<A>>(optimize ? JitCompiler<A>::compile(g_, b_) : g_, b_, opts_);
        if (optimize) tape->set_layer_parallel(jit_options().layers);
        return tape;
    }

private:
    template <class T>
    static std::shared_ptr<T> non_owning(T& ref) {
        return std::shared_ptr<T>(&ref, [](T*) {});
    }

    std::shared_ptr<GraphState<A>> g_;
    BackendPtr b_;
    std::shared_ptr<OpRegistry<A>> ops_;
    std::shared_ptr<OptimizerRegistry<A>> opts_;
};

}  // namespace logds::AGREE
