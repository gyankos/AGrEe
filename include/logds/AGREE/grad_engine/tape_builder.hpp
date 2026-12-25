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
    // A parameter given as a sparse tensor stays one: the tensor holds the Coo (no dense buffer), its stored cells are the mask the optimisers update. The builder owns `value` from here on.
    TapeBuilder& register_sparse_parameter(const std::string& name, std::shared_ptr<coo::Coo> value, ParamOptions opt = {}) {
        auto t = sparse_tensor(name, std::move(value), opt.requires_grad, TensorKind::Parameter);
        t->fixed_mask = true;
        g_->tensors.set(name, t);
        if (opt.requires_grad) g_->tracked.set(name, t);
        return *this;
    }
    TapeBuilder& register_input(const std::string& name, Shape shape_prototype) {
        g_->tensors.set(name, std::make_shared<Tensor<A>>(std::nullopt, name, false, std::move(shape_prototype), TensorKind::Input));
        return *this;
    }

    // ---- cycles -------------------------------------------------------------------------------------------------------------------------------------------
    // declare_state: a tensor the consumers read like an input and the engine fills from the PREVIOUS iteration / step of a producer (feedback). `initial` is its value at iteration 0 (and fixes its shape).
    // feedback: closes the loop: `state` := the output of operation `producer` of the previous iteration. Every consumer of `state` must reach `producer` along ordinary arcs (or be it): a feedback that
    // closes no cycle is rejected. set_loop: fixed point (iterate to convergence) or recurrence (a fixed number of steps) - see graph_state.hpp.
    TapeBuilder& declare_state(const std::string& name, A initial, bool requires_grad = false) {   // requires_grad: GradientTape::state_grad = the gradient w.r.t. `initial` (a recurrence; a fixed point does not depend on it: zero)
        if (requires_grad) trainable_states_.insert(name);
        Shape proto = to_shape(b_->shape(initial));
        auto t = std::make_shared<Tensor<A>>(initial, name, true, std::move(proto), TensorKind::Input);
        g_->tensors.set(name, t);
        states_.emplace(name, std::move(initial));
        return *this;
    }
    TapeBuilder& declare_sparse_state(const std::string& name, std::shared_ptr<coo::Coo> initial, bool requires_grad = false) {
        if constexpr (LayoutOps<A>::kSparse) {
            if (requires_grad) trainable_states_.insert(name);
            const IntShape shape(initial->dims.begin(), initial->dims.end());
            sparse_states_[name] = initial;
            g_->tensors.set(name, sparse_tensor(name, std::move(initial), true, TensorKind::Input));
            states_.emplace(name, A(shape, FloatBuf{}));
            return *this;
        } else throw std::invalid_argument("'" + name + "': this backend has no sparse tensors");
    }
    // delay: -1 = the mode of set_loop, 0 = fixed point, d >= 1 = the producer's output of d steps ago (a recurrence); steps / tol / max_iter: settings of the component (-1 = those of set_loop)
    struct FeedbackOptions { int delay = -1; int steps = -1; double tol = -1; int max_iter = -1; };
    TapeBuilder& feedback(const std::string& state_name, const std::string& producer_op, int delay) { return feedback(state_name, producer_op, FeedbackOptions{delay}); }
    TapeBuilder& feedback(const std::string& state_name, const std::string& producer_op, FeedbackOptions o = {}) {
        const auto st = states_.find(state_name);
        if (st == states_.end()) throw std::invalid_argument(std::format("'{}' non e' uno stato dichiarato (declare_state).", state_name));
        if (!g_->node_by_name.contains(producer_op)) throw std::invalid_argument(std::format("Il nodo produttore '{}' non esiste.", producer_op));
        for (auto& f : g_->feedbacks) if (f.state->name == state_name) throw std::invalid_argument(std::format("Lo stato '{}' ha gia' un feedback.", state_name));
        const auto state = g_->tensors.at(state_name); const auto producer = g_->node_by_name.at(producer_op);
        std::vector<Digraph::Node> consumers;
        for (auto n : g_->nodes()) for (auto& inp : g_->op_of[n]->inputs()) if (inp.get() == state.get()) { consumers.push_back(n); break; }
        if (consumers.empty()) throw std::invalid_argument(std::format("Nessuna operazione legge lo stato '{}'.", state_name));
        for (auto c : consumers) {
            if (!g_->reaches_forward(c, producer)) throw std::invalid_argument(std::format("Il feedback '{}' <- '{}' non chiude alcun ciclo (il consumatore '{}' non raggiunge il produttore).", state_name, producer_op, g_->name_of[c]));
            if (lemon::findArc(g_->graph, producer, c) != lemon::INVALID) throw std::invalid_argument(std::format("'{}' legge gia' direttamente l'output di '{}': stato e dato diretto sullo stesso arco non sono supportati.", g_->name_of[c], producer_op));
        }
        for (auto c : consumers) {
            auto arc = g_->graph.addArc(producer, c);
            g_->feedback_arc[arc] = 1;
            auto& slots = g_->feeds[arc];
            const auto& in = g_->op_of[c]->inputs();
            for (std::size_t i = 0; i < in.size(); ++i) if (in[i].get() == state.get()) slots.push_back(i);
        }
        g_->feedbacks.push_back({state, producer, st->second, o.delay, o.steps, o.tol, o.max_iter, trainable_states_.contains(state_name), sparse_states_.contains(state_name) ? sparse_states_.at(state_name) : nullptr});
        return *this;
    }
    // A sequence input: the tensor read by the operations has the shape of ONE time step; forward() receives the whole sequence (leading time axis) under the same name and step t reads slice t. Valid only for
    // the nodes of a recurrence (validate_loops). Without this declaration an input is static: the same tensor at every step. record_sequence: keep the output of a node of a recurrence at every step
    // (GradientTape::sequence), and backward_with_sequence_grads applies a gradient per step to it.
    TapeBuilder& declare_sequence(const std::string& name, Shape slice_shape, bool requires_grad = false) {   // requires_grad: the gradient w.r.t. the whole sequence (GradientTape::sequence_grad)
        register_input(name, std::move(slice_shape));
        g_->tensors.at(name)->requires_grad = requires_grad;
        g_->sequences[name].slot = g_->tensors.at(name); g_->sequences[name].requires_grad = requires_grad;
        return *this;
    }
    TapeBuilder& keep(const std::string& node_name) { g_->kept.insert(node_name); return *this; }   // stays readable by name after build(true)
    TapeBuilder& record_sequence(const std::string& node_name) { g_->recorded.insert(node_name); return *this; }
    TapeBuilder& set_loop(const typename GraphState<A>::LoopSpec& spec) { g_->loop = spec; return *this; }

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
    const GraphState<A>& graph() const { return *g_; }
    // Python: build(optimize=False). With optimize = true the graph goes through the JIT compiler (jit/JitCompiler.hpp):
    // exact chain fusion + algebraic folding of scalar runs. The builder's own graph is left untouched, so build(false)
    // and build(true) can both be called (they share the parameter tensors, hence also their gradients).
    std::unique_ptr<GradientTape<A>> build(bool optimize = false) const {
        g_->validate_loops();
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
    std::map<std::string, A> states_;
    std::map<std::string, std::shared_ptr<coo::Coo>> sparse_states_;
    static std::shared_ptr<Tensor<A>> sparse_tensor(const std::string& name, std::shared_ptr<coo::Coo> value, bool requires_grad, TensorKind kind) {
        if constexpr (LayoutOps<A>::kSparse) {
            auto t = std::make_shared<Tensor<A>>(std::nullopt, name, requires_grad, to_shape(IntShape(value->dims.begin(), value->dims.end())), kind);
            LayoutOps<A>::set_coo(*t, std::move(value));
            return t;
        } else throw std::invalid_argument("'" + name + "': this backend has no sparse tensors");
    }
    std::set<std::string> trainable_states_;   // declared states and their initial values
    BackendPtr b_;
    std::shared_ptr<OpRegistry<A>> ops_;
    std::shared_ptr<OptimizerRegistry<A>> opts_;
};

}  // namespace logds::AGREE
