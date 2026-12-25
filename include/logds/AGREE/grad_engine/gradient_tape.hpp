// gradient_tape.hpp - GradientTape<A>: forward / backward over the DAG, losses, optimiser factory, .dot export.
#pragma once
#include "logds/AGREE/sync.hpp"
#include <algorithm>
#include <array>
#include <chrono>
#include <exception>
#include <optional>
#include <unordered_set>
#include <format>
#include <iostream>
#if defined(_OPENMP) && LOGDS_CONCURRENCY
#include <omp.h>
#endif
#include <sstream>

#include "logds/AGREE/computation_graph/components/nodes/maths/dense_kernels.hpp"
#include "logds/AGREE/computation_graph/operands/intermediate/sparse_coo.hpp"
#include "logds/AGREE/computation_graph/components/nodes/sparse_ew.hpp"
#include "logds/AGREE/computation_graph/graph/graph_state.hpp"
#include "logds/AGREE/computation_graph/components/losses.hpp"
#include <set>
#include "logds/AGREE/computation_graph/components/optimizers.hpp"

namespace logds::AGREE {

template <class A>
class GradientTape {
public:
    using TensorPtr = std::shared_ptr<Tensor<A>>;
    using BackendPtr = std::shared_ptr<const Backend<A>>;
    using InputMap = std::map<std::string, A>;
    using SparseInputMap = std::map<std::string, std::shared_ptr<coo::Coo>>;   // sparse inputs: the COO tensor is the primary representation (see forward(dense, sparse))

    GradientTape(std::shared_ptr<GraphState<A>> g, BackendPtr b, std::shared_ptr<const OptimizerRegistry<A>> opt_registry)
        : g_(std::move(g)), b_(std::move(b)), opt_registry_(std::move(opt_registry)) {}

    // Python: create_optimizer(name, *args, **kwargs)  ->  create_optimizer(name, {.lr = ..., ...})
    // The registry holds AdamW, SGDMomentum, AdaGrad, GradMax, RMSprop, Lion and NSLion (each self-registered).
    std::unique_ptr<Optimizer<A>> create_optimizer(const std::string& optimizer_name, const OptimizerParams& params = {}) const {
        std::vector<TensorPtr> parameters;
        for (auto& [_, t] : g_->tracked) parameters.push_back(t);
        return create_optimizer(optimizer_name, params, parameters);
    }
    // an optimizer of some parameters only (several optimizers on one tape)
    std::unique_ptr<Optimizer<A>> create_optimizer(const std::string& optimizer_name, const OptimizerParams& params, const std::vector<TensorPtr>& parameters) const {
        auto opt = opt_registry_->create(optimizer_name, parameters, b_, params);
        if (!opt) throw std::invalid_argument(std::format("Ottimizzatore '{}' non riconosciuto.", optimizer_name));
        return opt;
    }

    // the trainable parameters the given nodes depend on (through states: also by way of the feedback arcs), in declaration order
    std::vector<TensorPtr> parameters_of(const std::vector<std::string>& nodes) const {
        std::set<const Tensor<A>*> seen; std::vector<const Tensor<A>*> todo;
        for (auto& n : nodes) todo.push_back(&tensor(n));
        while (!todo.empty()) {
            const Tensor<A>* t = todo.back(); todo.pop_back();
            if (!seen.insert(t).second) continue;
            if (auto p = g_->producer_of.find(t); p != g_->producer_of.end()) for (auto& i : g_->op_of[p->second]->inputs()) todo.push_back(i.get());
            for (auto& f : g_->feedbacks) if (f.state.get() == t) todo.push_back(g_->op_of[f.producer]->output().get());
        }
        std::vector<TensorPtr> r;
        for (auto& [_, t] : g_->tracked) if (seen.count(t.get())) r.push_back(t);
        return r;
    }
    // Explicit reset: afterwards every gradient really holds zeros.
    void zero_graph_grads() {
        reset_graph_grads();
        materialize_grads();
    }
    // Writes the zeros that the lazy reset (reset_graph_grads in in-place mode) postponed. Called at the end of every backward pass for the tensors
    // that received no contribution, and by readers that look at gradients between forward and backward (Python bindings).
    // true: the gradient of a sparse parameter with a fixed mask stays nnz floats after backward (Tensor::cg); the optimisers of this library materialise it on first read. false (default): densified at the end of backward.
    void set_keep_compact_grads(bool on) { keep_compact_ = on; }
    // true: the Coo gradient an intermediate tensor ends the backward pass with stays a Coo (no densification of activations' gradients nobody reads); parameters and inputs always get dense gradients.
    // false (default): every gradient is dense after backward, as before (readers of an intermediate's .grad rely on it). The YAML trainer turns it on.
    void set_keep_sparse_grads(bool on) { keep_sparse_grads_ = on; }
    void materialize_grads() {
        for_each_graph_tensor([&](Tensor<A>& t) {
            if (t.cg.valid) { if (!keep_compact_) t.materialize_compact(*b_); return; }   // keep_compact_: the nnz-sized gradient stays compact until somebody reads the dense one
            if (t.kind == TensorKind::Intermediate && !t.has_grad() && !t.has_grad_coo() && t.has_data() && !b_->inplace()) { t.set_grad(b_->zeros_like(t.data)); t.grad_stale = false; return; }
            if constexpr (LayoutOps<A>::kSparse) { if (t.has_grad_coo()) { if (!(keep_sparse_grads_ && t.kind == TensorKind::Intermediate)) sparse_ew::densify_grad(t); return; } }
            t.ensure_zero_grad(*b_);
        });
    }

    // Prints the "[Inizializzazione]/[Successo]" banners of the Python dry-run when verbose (default on).
    void set_verbose(bool v) { verbose_ = v; }

    // Geometric preprocessing (dry run): binds the symbolic dimensions to the real input shapes and propagates
    // the shapes through the DAG BEFORE any computation, so shape errors cannot happen during training.
    void check_compliance_before_forward(const InputMap& inputs_mapping, const SparseInputMap& sparse) const {
        std::map<std::string, IntShape> shapes;
        for (auto& [n, v] : inputs_mapping) shapes.emplace(n, b_->shape(v));
        for (auto& [n, c] : sparse) shapes[n] = IntShape(c->dims.begin(), c->dims.end());
        check_compliance_of_shapes(shapes);
    }
    void check_compliance_before_forward(const InputMap& inputs_mapping) const { check_compliance_before_forward(inputs_mapping, SparseInputMap{}); }
    void check_compliance_of_shapes(const std::map<std::string, IntShape>& inputs_mapping) const {
        if (verbose_) std::cout << "[Inizializzazione] Esecuzione del Preprocessing Geometrico (Compliance Check)..." << std::endl;
        std::map<std::string, std::int64_t> symbol_env;
        for (auto& [name, real_shape] : inputs_mapping) {
            if (!g_->tensors.contains(name)) continue;
            const Shape& proto = g_->tensors.at(name)->shape_prototype;
            IntShape real = real_shape;
            if (g_->sequences.contains(name)) { if (real.empty()) throw ShapeValidationError(std::format("La sequenza '{}' deve avere un asse temporale in testa.", name)); real.erase(real.begin()); }   // checked on one step
            if (proto.size() != real.size())
                throw ShapeValidationError(std::format("Rango fallito per l'input '{}': Atteso {}, Ricevuto {}", name, repr(proto), repr(real)));
            for (std::size_t i = 0; i < proto.size(); ++i) {
                if (auto* sym = std::get_if<std::string>(&proto[i])) {
                    bind_symbol(symbol_env, *sym, real[i]);
                } else if (std::get<std::int64_t>(proto[i]) != real[i]) {
                    throw ShapeValidationError(std::format("Dimensione rigida violata per '{}': Atteso {}, Ricevuto {}", name, std::get<std::int64_t>(proto[i]), real[i]));
                }
            }
        }
        std::unordered_map<std::string, Shape> virtual_shapes;
        for (auto& [name, t] : g_->tensors) {
            Shape resolved;
            for (auto& d : t->shape_prototype) {
                if (auto* sym = std::get_if<std::string>(&d)) {
                    auto it = symbol_env.find(*sym);
                    if (it == symbol_env.end()) throw ShapeValidationError(std::format("Parametro dinamico '{}' non risolto da alcun input", *sym));
                    resolved.emplace_back(it->second);
                } else resolved.push_back(d);
            }
            virtual_shapes[name] = std::move(resolved);
        }
        for (auto node : g_->topological_order()) {
            auto& op = g_->op_of[node];
            std::vector<Shape> parents;
            for (auto& inp : op->inputs()) {
                auto it = virtual_shapes.find(inp->name);
                parents.push_back(it != virtual_shapes.end() ? it->second : inp->shape_prototype);
            }
            try {
                // DISCREPANCY[D36]: Python stored the inferred shape under the node id ('<op>') but looked the parents up
                // by Tensor.name ('<op>_out'), so it never found them and kept using the SYMBOLIC prototype of every
                // intermediate tensor (the dry run only resolved inputs and parameters). Storing under both keys makes
                // intermediate shapes fully resolved, so symbolic and concrete dims can no longer disagree.
                Shape inferred = op->infer_output_shape(parents);
                virtual_shapes[op->output()->name] = inferred;
                virtual_shapes[g_->name_of[node]] = std::move(inferred);
            } catch (const ShapeValidationError& e) {
                throw ShapeValidationError(std::format("Errore di conformità strutturale sul nodo [{}]: {}", g_->name_of[node], e.what()));
            }
        }
        if (verbose_) std::cout << "[Successo] Grafo dichiarato conforme al 100%. Nessun errore geometrico possibile in addestramento.\n" << std::endl;
    }

    // The gradients are reset AFTER the forward sweep (same observable result: they are cleared before any backward pass), so their buffers are sized
    // from the values of THIS step. Resetting first used the previous step's shapes and broke a tape fed with a different batch size.
    // Forward with SPARSE tensors. Each one is bound AS IT IS: the tensor holds the Coo and no dense buffer (Layout::Coo); an operator that cannot read a Coo asks for the dense value (value_of, counted).
    // A sparse SEQUENCE is split into one Coo per time step. Rebinding the name with forward(dense) drops the sparse binding.
    void forward(const InputMap& dense, const SparseInputMap& sparse) { bind_sparse(sparse); forward(dense); }
    void bind_sparse(const SparseInputMap& sparse) {
        if constexpr (LayoutOps<A>::kSparse) {
            for (auto& [name, c] : sparse) {
                if (!g_->tensors.contains(name)) throw std::invalid_argument(std::format("L'input '{}' non esiste nel registro del grafo.", name));
                if (g_->sequences.contains(name)) { bind_sparse_sequence(name, *c); continue; }
                auto& t = *g_->tensors.at(name);
                { logds::sync::Guard<logds::sync::Mutex> lk(t.cache->mu); if (t.cache->pinned == c && t.has_value()) continue; }
                LayoutOps<A>::set_coo(t, c);
            }
        } else if (!sparse.empty()) throw std::invalid_argument("Questo backend non ha tensori sparsi.");
    }
    // Layout negotiation, once per graph (at the first forward; the graph is final by then): the output of an operator that can write a Coo is emitted as Coo only when EVERY
    // consumer can read one (so no conversion back is needed) and the node is not a sink (the sinks are what the caller reads: always dense). Which layout a value really has is
    // still decided at run time by the operators (a dense input simply gives a dense output); this only says where a Coo is welcome.
    // Allow Stream deliveries between operators (forward / inference graphs: a stream feeds one consumer and is not kept for the backward pass). Call before the first forward.
    // The layouts a sink (a node with no consumer) may deliver, as layout_bit masks of the sparse layouts (Dense is always possible): the preferred input format of whatever reads the output,
    // e.g. set from the YAML configuration. Default kDenseOnly. The tensor is then read with tensor(name) (its `layout` says what was delivered; value_of() densifies, counted).
    void set_sink_layouts(const std::string& node, std::uint32_t mask) { sink_layouts_[node] = mask; layouts_negotiated_ = false; }
    void set_default_sink_layouts(std::uint32_t mask) { default_sink_layouts_ = mask; layouts_negotiated_ = false; }
    void set_stream_delivery(bool on) { stream_delivery_ = on; layouts_negotiated_ = false; }
    void negotiate_layouts() {
        if (layouts_negotiated_) return;
        layouts_negotiated_ = true;
        deferred_sinks_.clear();
        if constexpr (LayoutOps<A>::kSparse) {
            const auto& topo = g_->topological_order();
            // (1) which nodes are downstream of an Einsum (its output layout is decided at run time: nothing there is fixed a priori)
            std::map<Digraph::Node, bool> after_blocker;
            for (auto node : topo) {
                bool f = false;
                for (auto a : g_->in_arcs(node)) { auto p = g_->graph.source(a); f = f || after_blocker[p] || g_->op_of[p]->blocks_layout(); }
                after_blocker[node] = f;
            }
            // (2) required layouts, backwards from the sinks; an Einsum (and everything after it) puts no requirement
            std::map<Digraph::Node, std::uint32_t> required;
            for (auto it = topo.rbegin(); it != topo.rend(); ++it) {
                const auto node = *it; auto& op = g_->op_of[node];
                const auto arcs = g_->out_arcs(node);
                std::uint32_t r = ~0u;
                if (!op->blocks_layout() && !after_blocker[node]) {
                    if (arcs.empty()) { r = sink_mask_of(g_->name_of[node]); }
                    for (auto a : arcs) r &= g_->op_of[g_->graph.target(a)]->input_mask_for(required[g_->graph.target(a)]);
                }
                required[node] = r;
            }
            // (3) the emit mask: what the node can deliver, every consumer can read, and the requirement allows
            for (auto node : topo) {
                auto& op = g_->op_of[node];
                std::uint32_t m = op->deliver_mask() & required[node];
                const auto arcs = g_->out_arcs(node);
                if (arcs.empty() && after_blocker[node]) {   // a sink behind an Einsum stays flexible; its declared format is applied when the value arrives (apply_sink_layouts)
                    const std::string& nm = g_->name_of[node];
                    const auto f = sink_layouts_.find(nm); const std::uint32_t own = f != sink_layouts_.end() ? f->second : default_sink_layouts_;
                    deferred_sinks_.push_back({op->output(), sink_mask_of(nm), (own & layout_bit(Layout::Coo)) == 0});   // accept_only: the Coo is welcome (a loss reads it) but a dense value is not compacted for it
                    m = op->deliver_mask();
                }
                for (auto a : arcs) m &= g_->op_of[g_->graph.target(a)]->accepts_mask();
                if (!stream_delivery_ || arcs.size() != 1) m &= ~layout_bit(Layout::Stream);   // a stream is re-run on each read: only for a single consumer, and only when asked for
                op->set_emit_mask(m);
            }
        }
    }
    // The format of a sink that sits behind an Einsum is applied on arrival: Dense wanted -> densify (counted), otherwise a Coo when one is allowed (a sparse layout is read as its Coo, a dense value is
    // compacted); a layout the sink allows is left alone.
    void apply_sink_layouts() {
        if constexpr (LayoutOps<A>::kSparse) {
            for (auto& [t, mask, accept_only] : deferred_sinks_) {
                if (!t->has_value() || (mask & layout_bit(t->layout))) continue;
                if (accept_only && t->layout == Layout::Dense) continue;
                if (mask & layout_bit(Layout::Dense)) { t->densify(); continue; }
                if (!(mask & layout_bit(Layout::Coo))) continue;
                if (t->layout == Layout::Dense) {
                    const auto sh = t->data.shape(); coo::Dims dims(sh.begin(), sh.end());
                    LayoutOps<A>::set_coo(*t, std::make_shared<coo::Coo>(coo::Coo::from_dense(t->data.values().data(), dims)));
                    layout_stats().converted.fetch_add(1, std::memory_order_relaxed);
                } else if (LayoutOps<A>::as_coo(*t)) t->layout = Layout::Coo;
            }
        }
    }
    void forward(const InputMap& inputs_mapping) {
        negotiate_layouts();
        bump_step_epoch();   // everything cached about the previous step's tensors (operand_cache.hpp) is stale
        for (auto& [name, batch] : inputs_mapping) {
            if (g_->sequences.contains(name)) { bind_sequence(name, batch); continue; }
            if (g_->tensors.contains(name)) { auto& t = *g_->tensors.at(name); t.set_data(batch); logds::sync::Guard<logds::sync::Mutex> lk(t.cache->mu); t.cache->pinned.reset(); }   // a dense rebind ends a sparse binding
        }
        if (g_->has_feedback()) forward_cyclic();
        else if (layer_parallel_) {
            const auto& L = g_->layers();
            for (const auto& layer : L.nodes) run_layer(layer, [&](Digraph::Node n) { g_->op_of[n]->forward(); });
        } else {
            for (auto node : g_->topological_order()) {
                if (!profile_) { g_->op_of[node]->forward(); continue; }
                const auto t0 = std::chrono::steady_clock::now();
                g_->op_of[node]->forward();
                auto& r = prof_[std::string(g_->op_of[node]->type_name())];
                r[0] += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
                r[2] += 1;
            }
        }
        apply_sink_layouts();
        reset_graph_grads();
    }

    // Layer-parallel execution (JIT option): independent nodes of one DAG layer run concurrently (OpenMP threads, one task per node).
    // Forward: always safe, every operator writes its own output only. Backward: only layers whose nodes share no input tensor.
    // Same results as the sequential order up to float rounding (a gradient with >= 3 consumers in different layers is summed in another order).
    void set_layer_parallel(bool on) { layer_parallel_ = on; }

    // Per-operator-type wall time (forward / backward), switched on by profile(true); profile_report() prints it sorted. Sequential schedule only.
    void profile(bool on) { profile_ = on; prof_.clear(); }
    std::string profile_report() const {
        std::vector<std::pair<std::string, std::array<double, 3>>> rows(prof_.begin(), prof_.end());
        std::sort(rows.begin(), rows.end(), [](auto& a, auto& b) { return a.second[0] + a.second[1] > b.second[0] + b.second[1]; });
        std::ostringstream os;
        for (auto& [k, v] : rows) os << std::format("  {:<22} fwd {:8.3f} ms  bwd {:8.3f} ms  ({:.0f} calls)\n", k, v[0], v[1], v[2]);
        return os.str();
    }
    bool layer_parallel() const { return layer_parallel_; }

    // Inference: runs the compliance check, then returns the outputs of the sink nodes (out-degree 0).
    // DISCREPANCY[D37]: Python's transform() runs the forward pass but, unlike forward(), never calls
    // zero_graph_grads(). Used as the forward step of a training loop (benchmark_nesy.py does exactly that) the
    // parameter gradients of ALL the previous epochs silently pile up (the reported gradient norm grows linearly),
    // and the stale intermediate gradients leak into the next backward pass. transform() now clears the gradients
    // exactly like forward(). Code that calls transform() once per step gets per-step gradients, as intended.
    std::map<std::string, A> transform(const InputMap& inputs) {
        check_compliance_before_forward(inputs);
        negotiate_layouts();
        bump_step_epoch();
        for (auto& [name, batch] : inputs) {
            if (!g_->tensors.contains(name)) throw std::invalid_argument(std::format("L'input '{}' non esiste nel registro del grafo.", name));
            if (g_->sequences.contains(name)) { bind_sequence(name, batch); continue; }
            g_->tensors.at(name)->set_data(batch);
        }
        const auto& topo = g_->topological_order();
        if (g_->has_feedback()) forward_cyclic(); else for (auto node : topo) g_->op_of[node]->forward();
        apply_sink_layouts();
        reset_graph_grads();  // after the forward sweep: see forward()
        std::map<std::string, A> outputs;
        for (auto node : topo)
            if (g_->out_arcs(node).empty()) outputs.emplace(g_->name_of[node], value_of(*g_->op_of[node]->output()));
        return outputs;
    }

    // Attaches a loss (gradient function) and its target to a node; `target` is empty for target-less losses.
    void add_loss(const std::string& node_name, LossFn<A> loss_backward_fn) { add_loss_impl(node_name, std::move(loss_backward_fn), nullptr); }
    void add_loss(const std::string& node_name, LossFn<A> loss_backward_fn, const A& target) { add_loss_impl(node_name, std::move(loss_backward_fn), &target); }
    void add_loss(const std::string& node_name, std::shared_ptr<const LossFunction<A>> loss) { add_loss_impl(node_name, loss_fn(loss), nullptr, loss); }
    void add_loss(const std::string& node_name, std::shared_ptr<const LossFunction<A>> loss, const A& target) { add_loss_impl(node_name, loss_fn(loss), &target, loss); }
    // A sparse target stays a Coo: a loss with a Coo kernel reads it as it is; one that needs a dense target gets a dense copy, made on first use and kept while the same Coo is registered.
    void add_loss(const std::string& node_name, LossFn<A> loss_backward_fn, std::shared_ptr<coo::Coo> target) { add_sparse_loss(node_name, std::move(loss_backward_fn), std::move(target), nullptr); }
    void add_loss(const std::string& node_name, std::shared_ptr<const LossFunction<A>> loss, std::shared_ptr<coo::Coo> target) { add_sparse_loss(node_name, loss_fn(loss), std::move(target), loss); }
    // The input format a loss on this node reads (default: the loss's own declaration, LossFunction::input(); YAML `input:` overrides it). Coo lets a sink deliver a Coo prediction and the loss
    // emit a Coo gradient (no dense prediction, no dense gradient, no dense target scan beyond the one conversion); Dense is the usual path. Call before the first forward (it sets the sink layouts).
    void declare_loss_input(const std::string& node_name, loss_coo::LossInput in) {
        loss_inputs_[node_name] = in;
        if (in == loss_coo::LossInput::Coo) { loss_accepts_[node_name] |= layout_bit(Layout::Coo); layouts_negotiated_ = false; }   // ACCEPTS a Coo: a dense value is never compacted for the loss (it stays dense and the dense loss runs)
        else if (auto f = loss_accepts_.find(node_name); f != loss_accepts_.end()) { loss_accepts_.erase(f); layouts_negotiated_ = false; }
    }

    // DISCREPANCY[D23] (graph backward, fan-out): Python distributed gradients with
    //     inter_node_grads[pred] += pred_op.output.grad
    // once per consumer, but `pred_op.output.grad` is ALREADY the running total accumulated by accumulate_grad() from
    // every consumer processed so far. With one consumer that is exact; with k >= 2 consumers of the same node the
    // contributions are counted 1, 2, ..., k times (e.g. 2*g1 + g2 for two consumers). Because the reverse-topological
    // order guarantees that all the consumers have run before a node is visited, the gradient that has accumulated on
    // its output tensor IS the complete upstream gradient, so it is simply read from there (inter_node_grads is gone).
    // The same over-count happens when ONE producer feeds SEVERAL input slots of the same consumer (e.g.
    // LukasiewiczAnd(A, A)): Python adds the already-complete total once per matching slot, i.e. twice.
    // For fan-out 1 with distinct inputs the results are identical.
    // KEPT: the per-node clip to [-5, 5] (together with the [-2, 2] clip in accumulate_grad) as in Python; both bounds are GradClip fields.
    void backward() { run_backward(nullptr); }

    // Injects an externally computed gradient (e.g. from a loss function) on one node and back-propagates it.
    void backward_with_external_grad(const std::string& target_node_name, const A& external_gradient) {
        backward_with_multiple_external_grads({{target_node_name, external_gradient}});
    }
    // Injects several external gradients simultaneously (one per node) and runs ONE aggregated backward pass.
    void backward_with_multiple_external_grads(const std::map<std::string, A>& external_grads_mapping) {
        for (auto& [name, _] : external_grads_mapping) {
            require_live_node(name);
            if (!g_->node_by_name.contains(name)) throw std::invalid_argument(std::format("Il nodo target '{}' non esiste nella topologia del grafo.", name));
        }
        run_backward(&external_grads_mapping);
    }

    Tensor<A>& tensor(const std::string& name) const {
        if (!g_->tensors.contains(name)) throw std::out_of_range(std::format("Tensore '{}' non registrato", name));
        return *g_->tensors.at(name);
    }
    const std::shared_ptr<GraphState<A>>& state() const { return g_; }
    // JIT: one line per fusion performed by build(optimize=true) (empty for a plain tape).
    const std::vector<std::string>& jit_report() const { return g_->jit_log; }
    const BackendPtr& backend() const { return b_; }

    // What the route decision chose for every operator that takes one (operator name -> {"route.fwd": ..., "route.bwd0": ...}), as cached by the nodes in the last runs. Empty before the first forward pass.
    std::map<std::string, std::vector<std::pair<std::string, std::string>>> decisions() const {
        std::map<std::string, std::vector<std::pair<std::string, std::string>>> out;
        for (auto n : g_->nodes()) { std::vector<std::pair<std::string, std::string>> notes; g_->op_of[n]->decision_notes(notes); if (!notes.empty()) out.emplace(g_->name_of[n], std::move(notes)); }
        return out;
    }

    // ---- Graphviz export: operator + *parametric* shapes known at topology-building time ----
    std::string to_dot(const std::string& graph_name = "mini_dnn") const {
        std::ostringstream os;
        auto q = [](const std::string& s) { return "\"" + s + "\""; };
        os << "digraph " << q(graph_name) << " {\n  rankdir=TB;\n  node [fontname=\"Helvetica\"];\n  edge [fontname=\"Helvetica\", fontsize=9];\n";
        std::unordered_map<const Tensor<A>*, std::string> producer;
        for (auto n : g_->nodes()) producer[g_->op_of[n]->output().get()] = g_->name_of[n];
        for (auto& [name, t] : g_->tensors) {
            if (t->kind == TensorKind::Intermediate) continue;
            const bool in = t->kind == TensorKind::Input;
            os << "  " << q(name) << " [shape=box, style=\"" << (in ? "filled" : "filled,rounded") << "\", fillcolor="
               << (in ? "lightblue" : (t->requires_grad ? "khaki1" : "gray90")) << ", label=\"" << name << "\\n"
               << (in ? "input" : (t->requires_grad ? "parameter" : "constant")) << " " << bracket(t->shape_prototype) << "\"];\n";
        }
        for (auto n : g_->nodes()) {
            auto& op = g_->op_of[n];
            std::string extra;
            for (auto& [k, v] : op->effective_params().items()) extra += std::format("\\n{}={}", k, dot_escape(v.to_string()));
            { std::vector<std::pair<std::string, std::string>> notes; op->decision_notes(notes); for (auto& [k, v] : notes) extra += std::format("\\n{}={}", k, dot_escape(v)); }
            os << "  " << q(g_->name_of[n]) << " [shape=ellipse, style=filled, fillcolor=palegreen, label=\"" << g_->name_of[n] << "\\n"
               << op->type_name() << extra << "\\n-> " << bracket(op->output_shape()) << "\"];\n";
        }
        for (auto n : g_->nodes()) {
            auto& op = g_->op_of[n];
            const auto& ins = op->inputs();
            for (std::size_t i = 0; i < ins.size(); ++i) {
                auto prod = producer.find(ins[i].get());
                if (prod == producer.end()) {  // input / parameter tensor
                    os << "  " << q(ins[i]->name) << " -> " << q(g_->name_of[n]) << " [style=dashed, label=\"in" << i << "\"];\n";
                } else {
                    auto pn = g_->node_by_name.at(prod->second);
                    const bool has_arc = lemon::findArc(g_->graph, pn, n) != lemon::INVALID;
                    os << "  " << q(prod->second) << " -> " << q(g_->name_of[n]) << " [" << (has_arc ? "" : "style=dotted, ") << "label=\"in" << i << "\"];\n";
                }
            }
        }
        os << "}\n";
        return os.str();
    }

private:
    // JIT: a node absorbed into a fused kernel has no gradient entry point any more; say which node replaced it.
    void require_live_node(const std::string& name) const {
        if (auto it = g_->absorbed.find(name); it != g_->absorbed.end())
            throw std::invalid_argument(std::format("Il nodo '{}' e' stato assorbito dal kernel fuso '{}' dal JIT: usare il nodo fuso oppure build(optimize=false).", name, it->second));
    }
    static std::string dot_escape(std::string s) {
        std::string r;
        for (char c : s) {
            if (c == '"' || c == '\\') r += '\\';
            r += c;
        }
        return r;
    }

    template <class F>
    static void run_layer(const std::vector<Digraph::Node>& layer, F&& f) {
#if defined(_OPENMP) && LOGDS_CONCURRENCY
        const int n = static_cast<int>(layer.size());
        if (n > 1 && omp_get_max_threads() > 1 && !omp_in_parallel()) {
            kernels::BlasSerialGuard serial_blas;
            std::exception_ptr err;
#pragma omp parallel for schedule(dynamic, 1) num_threads(std::min(n, omp_get_max_threads()))
            for (int i = 0; i < n; ++i) {
                try { f(layer[static_cast<std::size_t>(i)]); }
                catch (...) {
#pragma omp critical(logds_layer_err)
                    if (!err) err = std::current_exception();
                }
            }
            if (err) std::rethrow_exception(err);
            return;
        }
#endif
        for (auto v : layer) f(v);
    }

    void run_backward(const std::map<std::string, A>* external) {
        auto& b = *b_;
        if (g_->has_feedback()) {   // the condensation of the graph is a DAG: acyclic regions (layers / in-place as usual) and cyclic components (iterate, plain value semantics), in reverse order
            const auto& S = g_->stages();
            const auto& Sg = g_->segments();
            for (auto& [nm, q] : g_->sequences) if (q.requires_grad) q.grad.assign(static_cast<std::size_t>(q.length * q.per_step), 0.f);
            for (std::size_t i = Sg.size(); i-- > 0;) {
                const auto& seg = Sg[i];
                if (!seg.cyclic) {
                    if (layer_parallel_ && b.inplace()) {
                        for (std::size_t l = seg.layers.nodes.size(); l-- > 0;) {
                            if (seg.layers.conflict_free[l] && seg.layers.nodes[l].size() > 1) run_layer(seg.layers.nodes[l], [&](Digraph::Node n) { backward_node(n, external); });
                            else for (auto n : seg.layers.nodes[l]) backward_node(n, external);
                        }
                    } else for (auto it = seg.nodes.rbegin(); it != seg.nodes.rend(); ++it) backward_node(*it, external);
                    continue;
                }
                std::optional<InplaceOff> plain; if (!loop_inplace_) plain.emplace(b);   // loop_inplace_ off: value semantics inside the component (the reference path)
                if (g_->mode_of(S[seg.stage]) == GraphState<A>::LoopMode::Recurrence) backward_recurrence(S[seg.stage], external);
                else backward_fixed_point(S[seg.stage], external);
            }
            if (!external) registered_losses_.clear();
            materialize_grads();
            return;
        }
        const auto& topo = g_->topological_order();
        if (layer_parallel_ && b.inplace()) {
            const auto& L = g_->layers();
            for (std::size_t l = L.nodes.size(); l-- > 0;) {
                if (L.conflict_free[l] && L.nodes[l].size() > 1) { run_layer(L.nodes[l], [&](Digraph::Node n) { backward_node(n, external); }); }
                else for (auto n : L.nodes[l]) backward_node(n, external);
            }
            if (!external) registered_losses_.clear();
            materialize_grads();
            return;
        }
        for (auto it = topo.rbegin(); it != topo.rend(); ++it) {
            if (!profile_) { backward_node(*it, external); continue; }
            const auto t0 = std::chrono::steady_clock::now();
            backward_node(*it, external);
            prof_[std::string(g_->op_of[*it]->type_name())][1] += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        }
        if (!external) registered_losses_.clear();
        materialize_grads();  // tensors that received no contribution hold zeros (lazy reset), so optimisers and users read real values
    }

    // A loss with a Coo kernel on a sparse prediction: the gradient is computed on the union of the prediction's and the target's cells and joins the node's gradient as a Coo (or, when it
    // already has a dense one, is scattered into it): no dense prediction, no dense loss gradient. Returns true when the loss term is in the node's gradient (the dense loss then must not run).
    // The target is read as a Coo once per step (a dense target: one Highway compaction pass). Exact for any values (loss_coo.hpp). Not applicable (false): not a Coo-declared loss, an operand not in
    // the identity order, a target of another shape.
    bool coo_loss_gradient([[maybe_unused]] const std::string& name, [[maybe_unused]] Tensor<A>& O) {
        if constexpr (LayoutOps<A>::kSparse) {
            auto l = registered_losses_.find(name);
            if (l == registered_losses_.end() || !l->second.obj) return false;
            auto& R = l->second;
            const auto decl = loss_inputs_.find(name);
            if ((decl != loss_inputs_.end() ? decl->second : R.obj->input()) != loss_coo::LossInput::Coo) return false;
            if (R.obj->needs_target() && !R.has_target) return false;
            const coo::Coo* pred = O.layout == Layout::Coo ? LayoutOps<A>::facet(O) : LayoutOps<A>::as_coo(O);
            if (!pred) return false;
            if (R.has_target && R.target_coo && R.target_coo->dims != pred->dims) return false;
            if (R.has_target && !R.target_coo) {
                const auto sh = R.target.shape(); coo::Dims dims(sh.begin(), sh.end());
                if (dims != pred->dims) return false;
                R.target_coo = std::make_shared<coo::Coo>(coo::Coo::from_dense(R.target.values().data(), dims));
                layout_stats().converted.fetch_add(1, std::memory_order_relaxed);
            }
            auto g = R.obj->backward_coo(*pred, R.has_target ? R.target_coo.get() : nullptr);
            if (!g) return false;
            if (O.has_grad()) { O.ensure_zero_grad(*b_); sparse_ew::scatter_add(O.grad, *g); }
            else if (O.has_grad_coo()) {
                if (auto sum = sparse_ew::coo_add(*O.cache->gcoo, *g)) O.cache->gcoo = std::move(sum);
                else { sparse_ew::densify_grad(O); sparse_ew::scatter_add(O.grad, *g); }
            } else { O.cache->gcoo = std::move(g); O.grad_layout = Layout::Coo; }
            layout_stats().sparse_bwd.fetch_add(1, std::memory_order_relaxed);
            return true;
        }
        return false;
    }
    void backward_node(Digraph::Node node, const std::map<std::string, A>* external) {
        auto& b = *b_;
        {
            auto& op = g_->op_of[node];
            const std::string& name = g_->name_of[node];
            bool loss_in_grad = false;   // the registered loss's gradient was already folded into the output's gradient by the Coo loss kernel
            if constexpr (LayoutOps<A>::kSparse) {
                // the node's accumulated gradient is a Coo (delivered by confined backward kernels): an operator with a Coo kernel reads it as it is; otherwise it is densified (counted) and the usual path runs
                Tensor<A>& O = *op->output();
                if (!b.inplace() && O.is_sparse_layout() && !(external && external->count(name))) loss_in_grad = coo_loss_gradient(name, O);
                if (!b.inplace() && O.has_grad_coo()) {
                    const bool extra = (!loss_in_grad && registered_losses_.count(name)) || (external && external->count(name));
                    if (!extra && op->backward_accepts_coo()) {
                        auto g = std::make_shared<coo::Coo>(*O.cache->gcoo);
                        if (!std::isinf(g_->grad_clip.node)) sparse_ew::clip_values(*g, g_->grad_clip.node);
                        op->backward_coo(*g);
                        return;
                    }
                    sparse_ew::densify_grad(O);
                }
            }
            // The node's value is read only when something needs its numbers (a loss on a dense path, the in-place buffers). The dense path of a sparse node needs just its shape for the zero
            // gradient: reading value_of() would densify the whole activation (counted) for nothing.
            const bool loss_needs_out = registered_losses_.count(name) && !loss_in_grad;
            const A* out_ptr = nullptr;
            IntShape out_shape;
            if constexpr (LayoutOps<A>::kSparse) {
                if (!b.inplace() && !loss_needs_out && op->output()->is_sparse_layout()) out_shape = LayoutOps<A>::shape_of(*op->output());
                else out_ptr = &value_of(*op->output(), "output del nodo");
            } else out_ptr = &value_of(*op->output(), "output del nodo");
            if (b.inplace()) {
                // JIT / in-place mode: the accumulated output gradient is completed and clipped in its own buffer (no zeros_like, no copies)
                A loss_term;
                std::vector<const A*> terms;
                if (auto l = registered_losses_.find(name); l != registered_losses_.end()) {
                    loss_term = l->second.fn(*out_ptr, dense_target(l->second), b);
                    terms.push_back(&loss_term);
                }
                if (external) if (auto e = external->find(name); e != external->end()) terms.push_back(&e->second);
                bool fits = true;
                for (auto* t : terms) fits = fits && broadcasts_into(b.shape(*t), b.shape(*out_ptr));
                if (fits) {
                    A& g = op->output()->finish_grad(b, terms, g_->grad_clip.node);
                    op->backward(g);
                    return;
                }
            }
            A current = out_ptr ? b.zeros_like(*out_ptr) : b.zeros(out_shape);
            if (auto l = registered_losses_.find(name); l != registered_losses_.end() && !loss_in_grad)
                current = b.add(current, l->second.fn(*out_ptr, dense_target(l->second), b));
            if (external) if (auto e = external->find(name); e != external->end()) current = b.add(current, e->second);
            if (op->output()->has_grad()) current = b.add(current, op->output()->grad);  // total accumulated by the consumers (D23)
            if (!std::isinf(g_->grad_clip.node)) current = b.clip(current, -g_->grad_clip.node, g_->grad_clip.node);
            op->output()->set_grad(current);
            op->backward(current);
        }
    }

    // ---- cycles: forward and backward of the components that iterate (graph_state.hpp: LoopMode) ---------------------------------------------------------------------------------------
    // The cyclic components run on the plain value-semantic path: the sweeps below reuse backward_node as it is, so losses, external gradients and the operators' own formulas are untouched.
    static double max_abs_of(const Backend<A>& b, const A& x) { double m = 0; for (float v : b.to_vector(x)) m = std::max(m, static_cast<double>(std::abs(v))); return m; }
    static double max_abs_diff(const Backend<A>& b, const A& x, const A& y) { return max_abs_of(b, b.sub(x, y)); }
    // Sparse gradients inside a loop: a Coo gradient delivered by a confined backward kernel is made dense before a sweep reads or overwrites it, and a rollback restores the Coo too.
    static void dense_grad_of([[maybe_unused]] Tensor<A>& t) { if constexpr (LayoutOps<A>::kSparse) if (t.has_grad_coo()) sparse_ew::densify_grad(t); }
    static void put_dense_grad(Tensor<A>& t, A g) { t.drop_grad_coo(); t.set_grad(std::move(g)); t.grad_stale = false; }
    // In-place mode only: a value that must outlive the next in-place overwrite of the buffer it came from is copied (a fresh allocation). Used where a copy is strictly required: the stored states of a
    // recurrence, the previous iterate of a fixed point, and the gradient snapshots of the rollback. Nothing else is copied.
    A own(const A& x) const { return b_->add(x, b_->zeros_like(x)); }
    // the accumulated gradient of a node output as the loops read it: a stale buffer (in-place mode, nobody contributed) is logically zero
    A accumulated_grad(Tensor<A>& o) const {
        dense_grad_of(o);
        if (o.has_grad() && !o.grad_stale) return o.grad;
        return b_->zeros_like(value_of(o, "output del nodo"));
    }
    struct GradSnap { std::optional<A> dense; std::shared_ptr<coo::Coo> coo; typename Tensor<A>::CompactGrad compact{}; };
    GradSnap snap_grad(Tensor<A>& t) const {
        GradSnap s;
        if (t.has_grad() && !t.grad_stale) s.dense = own(t.grad);   // an independent copy: scatter_add and the in-place accumulation mutate the buffer
        if (t.has_grad_coo()) s.coo = std::make_shared<coo::Coo>(*t.cache->gcoo);
        s.compact = t.cg;
        return s;
    }
    void restore_grad(Tensor<A>& t, const GradSnap& s) const {
        t.drop_grad_coo();
        if (s.dense) { t.set_grad(own(*s.dense)); t.grad_stale = false; } else t.zero_grad(*b_);
        if (s.coo) { t.cache->gcoo = std::make_shared<coo::Coo>(*s.coo); t.grad_layout = Layout::Coo; }
        t.cg = s.compact;
    }
    // In-place inside the iterating components: on by default when the backend is in in-place mode (JIT); false = the value-semantic reference path (same results, tested).
    bool loop_inplace_ = true, loop_used_inplace_ = false;
public:
    bool loop_used_inplace() const { return loop_used_inplace_; }   // did the last forward run its iterating component with in-place buffers
    void set_loop_inplace(bool on) { loop_inplace_ = on; }
private:
    // In-place buffer reuse is a property of the backend: it is switched off while a cyclic component runs and restored after (the acyclic regions around it keep it).
    struct InplaceOff { const Backend<A>& be; bool prev; explicit InplaceOff(const Backend<A>& b) : be(b), prev(b.inplace()) { be.set_inplace(false); } ~InplaceOff() { be.set_inplace(prev); } };
    void set_initial(const typename GraphState<A>::Feedback& f) const {
        if constexpr (LayoutOps<A>::kSparse) if (f.initial_coo) { LayoutOps<A>::set_coo(*f.state, f.initial_coo); return; }
        f.state->set_data(f.initial);
    }
    // the dense numbers of a state for a comparison or a stored copy; the tensor itself stays in its layout
    A dense_copy(const Tensor<A>& t) const {
        if constexpr (LayoutOps<A>::kSparse) if (t.is_sparse_layout()) { std::vector<float> d(t.cache->pinned->numel()); t.cache->pinned->to_dense(d.data()); return b_->from_vector(d, LayoutOps<A>::shape_of(t)); }
        return t.data;
    }
    const A& state_value_checked(const typename GraphState<A>::Feedback& f) const {
        const A& out = value_of(*g_->op_of[f.producer]->output(), "output del produttore del feedback");
        if (b_->shape(out) != b_->shape(f.initial)) throw ShapeValidationError(std::format("Feedback '{}': l'output di '{}' ha forma {} ma lo stato iniziale {}", f.state->name, g_->name_of[f.producer], repr(b_->shape(out)), repr(b_->shape(f.initial))));
        return out;
    }
    // ---- sequences: step t of a recurrence reads slice t of every sequence input ------------------------------------------------------------------------------------------------------
    void bind_sequence(const std::string& name, const A& full) {
        auto& q = g_->sequences.at(name);
        const IntShape sh = b_->shape(full);
        if (sh.empty()) throw ShapeValidationError(std::format("La sequenza '{}' deve avere un asse temporale in testa.", name));
        q.length = sh[0]; q.slice.assign(sh.begin() + 1, sh.end()); q.per_step = 1;
        for (auto d : q.slice) q.per_step *= d;
        q.data = b_->to_vector(full); q.sparse_steps.clear();
        set_slice(q, 0);
    }
    void bind_sparse_sequence(const std::string& name, const coo::Coo& full) {
        auto& q = g_->sequences.at(name);
        if (full.dims.size() < 1) throw ShapeValidationError(std::format("La sequenza '{}' deve avere un asse temporale in testa.", name));
        q.length = full.dims[0]; q.slice.assign(full.dims.begin() + 1, full.dims.end()); q.per_step = 1;
        for (auto d : q.slice) q.per_step *= d;
        const coo::Dims dims(full.dims.begin() + 1, full.dims.end());
        std::vector<std::vector<std::uint64_t>> keys(static_cast<std::size_t>(q.length)); std::vector<std::vector<float>> vals(keys.size());
        for (std::size_t j = 0; j < full.nnz(); ++j) {
            const std::uint64_t k = full.original_key(j), t = k / static_cast<std::uint64_t>(q.per_step);
            keys[t].push_back(k % static_cast<std::uint64_t>(q.per_step)); vals[t].push_back(full.val[j]);
        }
        q.data.clear(); q.sparse_steps.clear();
        for (std::size_t t = 0; t < keys.size(); ++t) q.sparse_steps.push_back(std::make_shared<coo::Coo>(coo::Coo::from_keys(dims, keys[t], vals[t])));
        set_slice(q, 0);
    }
    void set_slice(typename GraphState<A>::Sequence& q, std::int64_t t) const {
        if (t >= q.length) throw std::out_of_range("Passo oltre la lunghezza della sequenza in ingresso.");
        if constexpr (LayoutOps<A>::kSparse) if (!q.sparse_steps.empty()) { LayoutOps<A>::set_coo(*q.slot, q.sparse_steps[static_cast<std::size_t>(t)]); return; }
        const auto first = q.data.begin() + t * q.per_step;
        q.slot->set_data(b_->from_vector(std::vector<float>(first, first + q.per_step), q.slice));
    }
    void set_slices(std::int64_t t) { for (auto& [n, q] : g_->sequences) set_slice(q, t); }
    // One iteration of a component, forward / backward: sequential in the order of the group, or by levels with the independent nodes of a level concurrent (set_layer_parallel; the backward
    // only for levels whose nodes share no input tensor and only in in-place mode, like the acyclic regions).
    void forward_stage(const typename GraphState<A>::Stage& st) {
        if (layer_parallel_) { for (const auto& layer : st.layers.nodes) run_layer(layer, [&](Digraph::Node n) { g_->op_of[n]->forward(); }); }
        else for (auto n : st.nodes) g_->op_of[n]->forward();
    }
    void backward_stage(const typename GraphState<A>::Stage& st, const std::map<std::string, A>* ext) {
        if (layer_parallel_ && b_->inplace()) {
            for (std::size_t l = st.layers.nodes.size(); l-- > 0;) {
                if (st.layers.conflict_free[l] && st.layers.nodes[l].size() > 1) run_layer(st.layers.nodes[l], [&](Digraph::Node n) { backward_node(n, ext); });
                else for (auto n : st.layers.nodes[l]) backward_node(n, ext);
            }
        } else for (auto it = st.nodes.rbegin(); it != st.nodes.rend(); ++it) backward_node(*it, ext);
    }
    // sequence outputs (record_sequence) of the last forward; per-step gradients for them (backward_with_sequence_grads)
    std::map<std::string, std::vector<float>> recordings_;
    std::map<std::string, IntShape> recorded_shape_;
    std::map<std::string, A> seq_grads_;
public:
    // The output of a recorded node at every step: [steps, ...shape of one step].
    A sequence(const std::string& node) const {
        const auto it = recordings_.find(node);
        if (it == recordings_.end()) throw std::invalid_argument(std::format("Il nodo '{}' non e' registrato (record_sequence) o il forward non e' stato eseguito.", node));
        IntShape sh = recorded_shape_.at(node); sh.insert(sh.begin(), static_cast<std::int64_t>(it->second.size()) / std::max<std::int64_t>(1, [&] { std::int64_t n = 1; for (auto d : recorded_shape_.at(node)) n *= d; return n; }()));
        return b_->from_vector(it->second, sh);
    }
    // The gradient w.r.t. a sequence input declared with requires_grad: [steps, ...slice].
    A sequence_grad(const std::string& name) const {
        const auto it = g_->sequences.find(name);
        if (it == g_->sequences.end() || !it->second.requires_grad) throw std::invalid_argument(std::format("'{}' non e' una sequenza con requires_grad.", name));
        IntShape sh = it->second.slice; sh.insert(sh.begin(), it->second.length);
        return b_->from_vector(it->second.grad, sh);
    }
    // Backward with an external gradient for every step of recorded nodes ([steps, ...] each) and, optionally, the usual external gradients (they apply to the last step).
    void backward_with_sequence_grads(const std::map<std::string, A>& seq, const std::map<std::string, A>& external = {}) {
        for (const auto& [n, g] : seq) if (!g_->recorded.contains(n)) throw std::invalid_argument(std::format("'{}' non e' un nodo registrato (record_sequence).", n));
        seq_grads_ = seq;
        try { run_backward(external.empty() ? nullptr : &external); } catch (...) { seq_grads_.clear(); throw; }
        seq_grads_.clear();
    }
    // What the last forward / backward of every iterating component did: iterations, last change and the estimated contraction rate (ratio of the last two changes: a fixed point converges
    // geometrically at the spectral radius of the Jacobian, so rate >= 1 means the iteration does not contract). The adjoint iteration has its own figures (same radius for the transposed map).
    struct LoopInfo {
        std::size_t group = 0; LoopMode mode = LoopMode::FixedPoint;
        int iterations = 0; double delta = 0, rate = 0; bool converged = true; bool warm_started = false;
        int backward_iterations = 0; double backward_delta = 0, backward_rate = 0; bool backward_converged = true;
    };
    std::vector<LoopInfo> loop_report() const { std::vector<LoopInfo> v; for (const auto& [k, i] : info_) v.push_back(i); return v; }
    // The gradient w.r.t. the initial value of a state declared with requires_grad: a recurrence sums the gradients of the steps that read it (the first `delay` steps); a fixed point does not depend on it (zero).
    A state_grad(const std::string& name) const {
        const auto it = state_grads_.find(name);
        if (it == state_grads_.end()) throw std::invalid_argument(std::format("'{}' non e' uno stato con requires_grad (o il backward non e' stato eseguito).", name));
        return it->second;
    }
    // forget the stored solutions of the fixed points (warm start)
    void reset_warm_start() { warm_states_.clear(); warm_adj_.clear(); }
private:
    std::map<std::size_t, LoopInfo> info_;
    std::map<std::string, A> state_grads_;
    std::map<std::size_t, std::vector<A>> warm_states_, warm_adj_;   // per component: the last converged states / adjoint
    bool same_shapes(const std::vector<A>& v, const std::vector<std::size_t>& fb) const {
        if (v.size() != fb.size()) return false;
        for (std::size_t j = 0; j < v.size(); ++j) if (b_->shape(v[j]) != b_->shape(g_->feedbacks[fb[j]].initial)) return false;
        return true;
    }
    void forward_cyclic() {
        const auto& b = *b_;
        history_.clear(); recordings_.clear(); recorded_shape_.clear(); info_.clear(); state_grads_.clear();
        const auto& S = g_->stages();
        for (const auto& seg : g_->segments()) {
            if (!seg.cyclic) {
                if (layer_parallel_) { for (const auto& layer : seg.layers.nodes) run_layer(layer, [&](Digraph::Node n) { g_->op_of[n]->forward(); }); }
                else for (auto n : seg.nodes) g_->op_of[n]->forward();
                continue;
            }
            const auto& st = S[seg.stage];
            const auto L = g_->spec_of(st);   // the settings of THIS component
            std::optional<InplaceOff> plain; if (!loop_inplace_) plain.emplace(b);
            const bool ip = b.inplace(); loop_used_inplace_ = ip;   // in-place buffers inside the component (when the backend is in that mode and loop_inplace_ is on)
            const bool rec = g_->mode_of(st) == GraphState<A>::LoopMode::Recurrence;
            auto& hist = history_[&st - g_->stages().data()];   // recurrence: the states of every step (backward recomputes the activations from them)
            const std::size_t gi = static_cast<std::size_t>(&st - g_->stages().data());
            LoopInfo& info = info_[gi]; info.group = gi; info.mode = rec ? LoopMode::Recurrence : LoopMode::FixedPoint;
            const auto ws = warm_states_.find(gi);
            if (!rec && L.warm_start && ws != warm_states_.end() && same_shapes(ws->second, st.fb)) { for (std::size_t j = 0; j < st.fb.size(); ++j) g_->feedbacks[st.fb[j]].state->set_data(ws->second[j]); info.warm_started = true; }
            else for (auto i : st.fb) set_initial(g_->feedbacks[i]);
            const int cap = rec ? g_->steps(L) : L.max_iter;
            std::vector<std::vector<A>> outs(st.fb.size());   // delay > 1: the producer's outputs of the steps so far
            bool converged = false; int it = 0; double delta = 0, prev_delta = 0;
            for (; it < cap; ++it) {
                if (rec) {   // the stored state of a step; a sparse initial value is not copied (restore_step binds its Coo again)
                    std::vector<A> s0; for (auto i : st.fb) { auto& s = *g_->feedbacks[i].state; s0.push_back(s.is_sparse_layout() ? A{} : ip ? own(s.data) : s.data); } hist.push_back(std::move(s0)); set_slices(it); }
                std::vector<A> prev; if (!rec && ip) for (auto i : st.fb) { auto& s = *g_->feedbacks[i].state; prev.push_back(s.is_sparse_layout() ? dense_copy(s) : own(s.data)); }   // the state may share the producer's buffer, which the forward below rewrites
                forward_stage(st);
                if (rec) {
                    for (auto n : st.nodes) if (g_->recorded.contains(g_->name_of[n])) {
                        const A& o = value_of(*g_->op_of[n]->output(), "output registrato");
                        auto& rv = recordings_[g_->name_of[n]]; const auto v = b.to_vector(o); rv.insert(rv.end(), v.begin(), v.end()); recorded_shape_[g_->name_of[n]] = b.shape(o);
                    }
                    for (std::size_t j = 0; j < st.fb.size(); ++j) {
                        auto& f = g_->feedbacks[st.fb[j]]; const int d = std::max(1, f.delay);
                        if (d == 1) { if (it + 1 < cap) f.state->set_data(state_value_checked(f)); continue; }
                        outs[j].push_back(own(state_value_checked(f)));
                        if (it + 1 < cap) { if (it + 1 < d) set_initial(f); else f.state->set_data(outs[j][static_cast<std::size_t>(it + 1 - d)]); }
                    }
                    continue;
                }
                prev_delta = delta; delta = 0; double scale = 0;
                for (std::size_t j = 0; j < st.fb.size(); ++j) { const auto i = st.fb[j]; const A& nv = state_value_checked(g_->feedbacks[i]); delta = std::max(delta, max_abs_diff(b, nv, ip ? prev[j] : dense_copy(*g_->feedbacks[i].state))); scale = std::max(scale, max_abs_of(b, nv)); g_->feedbacks[i].state->set_data(nv); }
                if (delta <= L.tol * (1.0 + scale)) { converged = true; ++it; break; }
            }
            info.iterations = it; info.delta = rec ? 0 : delta; info.rate = (!rec && prev_delta > 0) ? delta / prev_delta : 0; info.converged = rec || converged;
            if (!rec && L.warm_start && converged) { std::vector<A> keep; for (auto i : st.fb) keep.push_back(own(g_->feedbacks[i].state->data)); warm_states_[gi] = std::move(keep); }
            if (!rec && !converged && L.throw_if_not_converged)
                throw std::runtime_error(std::format("Punto fisso non convergente dopo {} iterazioni (tol {}, ultima variazione {}, tasso stimato {}{}): il ciclo non e' una contrazione?", cap, L.tol, delta, info.rate, info.rate >= 1 ? ", >= 1: diverge" : ""));
            last_iterations_ = it;
        }
    }
    // Adjoint of a fixed point z = f(z, x): lambda = g + J^T lambda, one reverse sweep of the component per iteration (each sweep applies J^T through the operators' own backward); the gradients of
    // everything outside the component (parameters, inputs, earlier nodes) are rolled back after every sweep but the last, so they receive exactly one contribution at the converged lambda.
    // The clip policy is applied only to that last sweep (iterations run unclipped).
    void backward_fixed_point(const typename GraphState<A>::Stage& st, const std::map<std::string, A>* external) {
        const auto& b = *b_; const auto L = g_->spec_of(st);
        std::unordered_set<Tensor<A>*> inside, states;
        for (auto n : st.nodes) inside.insert(g_->op_of[n]->output().get());
        for (auto i : st.fb) states.insert(g_->feedbacks[i].state.get());
        std::vector<Tensor<A>*> outside; { std::unordered_set<Tensor<A>*> seen;
            for (auto n : st.nodes) for (auto& inp : g_->op_of[n]->inputs()) if (!inside.contains(inp.get()) && !states.contains(inp.get()) && seen.insert(inp.get()).second) outside.push_back(inp.get()); }
        std::vector<A> base;   // what the consumers outside the component accumulated on each output (zeros if none)
        for (auto n : st.nodes) base.push_back(accumulated_grad(*g_->op_of[n]->output()));
        const std::size_t gi = static_cast<std::size_t>(&st - g_->stages().data());
        std::vector<A> fb; for (auto i : st.fb) fb.push_back(b.zeros_like(g_->feedbacks[i].initial));
        if (L.warm_start) if (const auto w = warm_adj_.find(gi); w != warm_adj_.end() && same_shapes(w->second, st.fb)) fb = w->second;
        for (auto i : st.fb) if (g_->feedbacks[i].trainable) state_grads_[g_->feedbacks[i].state->name] = b.zeros_like(g_->feedbacks[i].initial);   // a fixed point does not depend on its start
        const GradClip saved_clip = g_->grad_clip;
        auto set_clip = [&](const GradClip& c) { g_->grad_clip = c; for (auto n : st.nodes) g_->op_of[n]->set_grad_clip(c); };
        auto sweep = [&](bool last) {
            std::vector<std::pair<Tensor<A>*, GradSnap>> snap;
            if (!last) for (auto* t : outside) snap.emplace_back(t, snap_grad(*t));
            for (std::size_t k = 0; k < st.nodes.size(); ++k) {
                A g = base[k];
                for (std::size_t j = 0; j < st.fb.size(); ++j) if (g_->feedbacks[st.fb[j]].producer == st.nodes[k]) g = b.add(g, fb[j]);
                put_dense_grad(*g_->op_of[st.nodes[k]]->output(), std::move(g));
            }
            for (auto i : st.fb) put_dense_grad(*g_->feedbacks[i].state, b.zeros_like(g_->feedbacks[i].initial));
            backward_stage(st, external);
            for (auto i : st.fb) dense_grad_of(*g_->feedbacks[i].state);
            std::vector<A> out; for (auto i : st.fb) out.push_back(g_->feedbacks[i].state->has_grad() ? g_->feedbacks[i].state->grad : b.zeros_like(g_->feedbacks[i].initial));
            for (auto& [t, sn] : snap) restore_grad(*t, sn);
            return out;
        };
        set_clip(GradClip::off());
        bool converged = false; int k = 0; double delta = 0, prev_delta = 0;
        for (; k < L.max_iter && !converged; ++k) {
            auto nf = sweep(false);
            prev_delta = delta; delta = 0; double scale = 0;
            for (std::size_t j = 0; j < nf.size(); ++j) { delta = std::max(delta, max_abs_diff(b, nf[j], fb[j])); scale = std::max(scale, max_abs_of(b, nf[j])); }
            fb = std::move(nf);
            converged = delta <= L.tol * (1.0 + scale);
        }
        auto& info = info_[gi]; info.group = gi; info.backward_iterations = k; info.backward_delta = delta; info.backward_rate = prev_delta > 0 ? delta / prev_delta : 0; info.backward_converged = converged;
        if (!converged && L.throw_if_not_converged) { set_clip(saved_clip); throw std::runtime_error(std::format("Sistema aggiunto non convergente dopo {} iterazioni (tol {}, ultima variazione {}, tasso stimato {}): raggio spettrale di J >= 1?", L.max_iter, L.tol, delta, info.backward_rate)); }
        if (L.warm_start && converged) warm_adj_[gi] = fb;
        set_clip(saved_clip);
        sweep(true);
    }
    // BPTT over the stored states: step t is recomputed from state_t (the activations are not kept), then one reverse sweep; the state's gradient is the cotangent of step t-1's producer. The losses and the
    // external gradients belong to the LAST step's outputs only.
    void backward_recurrence(const typename GraphState<A>::Stage& st, const std::map<std::string, A>* external) {
        const auto& b = *b_;
        const auto& hist = history_.at(static_cast<std::size_t>(&st - g_->stages().data()));
        const int T = static_cast<int>(hist.size());
        std::vector<A> base;
        for (auto n : st.nodes) base.push_back(accumulated_grad(*g_->op_of[n]->output()));
        std::vector<std::optional<A>> init_grad(st.fb.size());   // the gradient w.r.t. the initial value: the steps t < delay read it
        std::vector<std::map<int, A>> sg(st.fb.size());   // sg[j][t]: the gradient of state j at step t, a cotangent of the producer at step t - delay
        auto delay_of = [&](std::size_t j) { return std::max(1, g_->feedbacks[st.fb[j]].delay); };
        auto restore_step = [&](int t) { set_slices(t); for (std::size_t j = 0; j < st.fb.size(); ++j) { auto& f = g_->feedbacks[st.fb[j]]; if (f.initial_coo && t < std::max(1, f.delay)) set_initial(f); else f.state->set_data(hist[static_cast<std::size_t>(t)][j]); } forward_stage(st); };
        for (int t = T - 1; t >= 0; --t) {
            restore_step(t);
            for (std::size_t k = 0; k < st.nodes.size(); ++k) {
                A g = t == T - 1 ? base[k] : b.zeros_like(base[k]);
                for (std::size_t j = 0; j < st.fb.size(); ++j) if (g_->feedbacks[st.fb[j]].producer == st.nodes[k]) if (auto e = sg[j].find(t + delay_of(j)); e != sg[j].end()) g = b.add(g, e->second);
                put_dense_grad(*g_->op_of[st.nodes[k]]->output(), std::move(g));
            }
            for (auto i : st.fb) put_dense_grad(*g_->feedbacks[i].state, b.zeros_like(g_->feedbacks[i].initial));
            for (auto& [nm, q] : g_->sequences) if (q.requires_grad) put_dense_grad(*q.slot, b.zeros(q.slot->value_shape(b)));   // the gradient of this step's slice
            auto losses = std::move(registered_losses_);   // a loss belongs to the last step only
            if (t != T - 1) registered_losses_.clear(); else registered_losses_ = losses;
            // external gradients: those of the call apply to the last step; a per-step gradient of a recorded node (backward_with_sequence_grads) applies to its own step
            std::map<std::string, A> step_ext;
            if (t == T - 1 && external) step_ext = *external;
            for (const auto& [name, full] : seq_grads_) {
                const auto nit = g_->node_by_name.find(name);
                if (nit == g_->node_by_name.end() || std::find(st.nodes.begin(), st.nodes.end(), nit->second) == st.nodes.end()) continue;
                const IntShape& sh = recorded_shape_.at(name);
                std::int64_t per = 1; for (auto d : sh) per *= d;
                const auto all = b.to_vector(full);
                if (static_cast<std::int64_t>(all.size()) != per * T) throw ShapeValidationError(std::format("Il gradiente per passo di '{}' ha {} elementi, attesi {} ({} passi)", name, all.size(), per * T, T));
                A gt = b.from_vector(std::vector<float>(all.begin() + t * per, all.begin() + (t + 1) * per), sh);
                if (auto e = step_ext.find(name); e != step_ext.end()) e->second = b.add(e->second, gt); else step_ext.emplace(name, std::move(gt));
            }
            const std::map<std::string, A>* ext = step_ext.empty() ? nullptr : &step_ext;
            backward_stage(st, ext);
            registered_losses_ = std::move(losses);
            for (auto i : st.fb) dense_grad_of(*g_->feedbacks[i].state);
            for (std::size_t j = 0; j < st.fb.size(); ++j) {
                sg[j].erase(t + delay_of(j));   // used by this step
                if (t < delay_of(j) && g_->feedbacks[st.fb[j]].trainable && g_->feedbacks[st.fb[j]].state->has_grad()) init_grad[j] = init_grad[j] ? b.add(*init_grad[j], g_->feedbacks[st.fb[j]].state->grad) : own(g_->feedbacks[st.fb[j]].state->grad);
                if (t >= delay_of(j)) sg[j][t] = g_->feedbacks[st.fb[j]].state->has_grad() ? g_->feedbacks[st.fb[j]].state->grad : b.zeros_like(g_->feedbacks[st.fb[j]].initial);
            }
            for (auto& [nm, q] : g_->sequences) if (q.requires_grad) {
                dense_grad_of(*q.slot);
                if (q.slot->has_grad() && !q.slot->grad_stale) { const auto v = b.to_vector(q.slot->grad); std::transform(v.begin(), v.end(), q.grad.begin() + t * q.per_step, q.grad.begin() + t * q.per_step, std::plus<float>()); }
            }
        }
        for (std::size_t j = 0; j < st.fb.size(); ++j) if (g_->feedbacks[st.fb[j]].trainable) state_grads_[g_->feedbacks[st.fb[j]].state->name] = init_grad[j] ? *init_grad[j] : b.zeros_like(g_->feedbacks[st.fb[j]].initial);
        restore_step(T - 1);   // leave the values of the last step in the nodes, as after forward()
    }
    std::map<std::size_t, std::vector<std::vector<A>>> history_;   // per component: the states of every step (recurrence)
    int last_iterations_ = 0;
public:
    int last_iterations() const { return last_iterations_; }   // iterations (fixed point) / steps (recurrence) of the last forward
private:

    // Every tensor of the graph exactly once (parameters, node outputs, inputs of nodes, tensors owned by fused kernels). The old reset visited a tensor
    // once per consumer, i.e. it cleared the same 1 MB activation gradient two or three times per step.
    template <class F>
    void for_each_graph_tensor(F&& f) {
        std::unordered_set<Tensor<A>*> seen;
        auto visit = [&](const std::shared_ptr<Tensor<A>>& t) {
            if (seen.insert(t.get()).second) f(*t);
        };
        for (auto& [_, p] : g_->tracked) visit(p);
        for (auto n : g_->topological_order()) {  // cached; same node set as nodes()
            auto& op = g_->op_of[n];
            visit(op->output());
            for (auto& inp : op->inputs()) visit(inp);
            for (auto& inner : op->internal_tensors()) visit(inner);  // JIT-fused kernels own intermediates
        }
    }
    // In in-place mode a reset only marks the buffers stale (Tensor::zero_grad); first contributions overwrite them.
    void reset_graph_grads() {
        for_each_graph_tensor([&](Tensor<A>& t) { t.zero_grad(*b_); });
    }

    std::shared_ptr<GraphState<A>> g_;
    BackendPtr b_;
    std::shared_ptr<const OptimizerRegistry<A>> opt_registry_;
    struct RegisteredLoss { LossFn<A> fn; A target{}; bool has_target = false; std::shared_ptr<const LossFunction<A>> obj; std::shared_ptr<coo::Coo> target_coo; bool dense_ready = true; };
    std::map<std::string, loss_coo::LossInput> loss_inputs_;   // the target is owned here (a copy of the tensor passed to add_loss)
    std::map<std::string, RegisteredLoss> registered_losses_;
    mutable std::map<std::shared_ptr<coo::Coo>, A> target_cache_;   // the dense copies of sparse targets that a dense loss asked for
    const A* dense_target(RegisteredLoss& r) const {
        if (!r.has_target) return nullptr;
        if constexpr (LayoutOps<A>::kSparse) if (!r.dense_ready) {
            std::vector<float> d(r.target_coo->numel()); r.target_coo->to_dense(d.data());
            r.target = b_->from_vector(d, IntShape(r.target_coo->dims.begin(), r.target_coo->dims.end())); r.dense_ready = true;
            target_cache_.insert_or_assign(r.target_coo, r.target);
            layout_stats().densified.fetch_add(1, std::memory_order_relaxed); layout_stats().densified_elems.fetch_add(r.target_coo->numel(), std::memory_order_relaxed);
        }
        return &r.target;
    }
    void add_sparse_loss(const std::string& node_name, LossFn<A> fn, std::shared_ptr<coo::Coo> target, std::shared_ptr<const LossFunction<A>> obj) {
        if constexpr (!LayoutOps<A>::kSparse) throw std::invalid_argument("Questo backend non ha tensori sparsi.");
        else {
            RegisteredLoss r{std::move(fn), A{}, true, std::move(obj), target, false};
            if (const auto kept = target_cache_.find(target); kept != target_cache_.end()) { r.target = kept->second; r.dense_ready = true; }   // losses are registered anew at every step
            require_live_node(node_name);
            if (!g_->node_by_name.contains(node_name)) throw std::invalid_argument(std::format("Il nodo '{}' non esiste.", node_name));
            registered_losses_.insert_or_assign(node_name, std::move(r));
        }
    }
    static LossFn<A> loss_fn(std::shared_ptr<const LossFunction<A>> loss) {
        return [loss](const A& p, const A* t, const Backend<A>& be) { return loss->backward(p, t, be); };
    }
    void add_loss_impl(const std::string& node_name, LossFn<A> fn, const A* target, std::shared_ptr<const LossFunction<A>> obj = nullptr) {
        require_live_node(node_name);
        if (!g_->node_by_name.contains(node_name)) throw std::invalid_argument(std::format("Il nodo '{}' non esiste.", node_name));
        RegisteredLoss r{std::move(fn), target ? *target : A{}, target != nullptr, std::move(obj), nullptr};
        registered_losses_.insert_or_assign(node_name, std::move(r));
    }
    bool verbose_ = true;
    bool keep_compact_ = false;
    bool keep_sparse_grads_ = false;
    bool stream_delivery_ = false;
    std::map<std::string, std::uint32_t> sink_layouts_;
    struct DeferredSink { TensorPtr t; std::uint32_t mask; bool accept_only; };
    std::vector<DeferredSink> deferred_sinks_;
    std::map<std::string, std::uint32_t> loss_accepts_;   // sinks whose loss declares a Coo input (declare_loss_input)
    std::uint32_t sink_mask_of(const std::string& node) const {
        const auto f = sink_layouts_.find(node); std::uint32_t m = f != sink_layouts_.end() ? f->second : default_sink_layouts_;
        if (const auto a = loss_accepts_.find(node); a != loss_accepts_.end()) m |= a->second;
        return m;
    }
    std::uint32_t default_sink_layouts_ = kDenseOnly;
    bool layouts_negotiated_ = false;
    bool layer_parallel_ = false;
    bool profile_ = false;
    std::map<std::string, std::array<double, 3>> prof_;
};

}  // namespace logds::AGREE
