// checks.hpp - what every front end of a model needs before and during a run, once: the editor's service (src/language/service.cpp) and the Python module (src/python/bindings.cpp) use it.
//   sort_operations   producers first, whatever order a graph editor gave
//   check             the engine's own checks (operator exists, inputs exist, shapes agree), operation by operation, as diagnostics
//   StepClock         the time of the training steps alone: what the caller does in its step callback is not in it
//   LossCurves        the values worth a curve: every declared loss, and every node an optimizer minimises directly
#pragma once
#include <algorithm>
#include <chrono>
#include <map>
#include <memory>
#include <set>
#include <string>
#include <utility>
#include <vector>
#include "logds/AGREE/computation_graph/components/losses/loss_value.hpp"
#include "logds/AGREE/grad_engine/config.hpp"
#include "logds/AGREE/language/program.hpp"

namespace logds::AGREE::lang {

// Returns the operations left in a cycle (a cycle is only closed by a state).
inline std::vector<std::string> sort_operations(ModelConfig& c) {
    std::set<std::string> pending; for (auto& o : c.operations) pending.insert(o.name);
    std::vector<OpSpec> done, todo = std::move(c.operations); bool moved = true;
    while (!todo.empty() && moved) {
        moved = false; std::vector<OpSpec> rest;
        for (auto& o : todo) {
            if (std::none_of(o.inputs.begin(), o.inputs.end(), [&](const std::string& i) { return pending.count(i) > 0; })) { pending.erase(o.name); done.push_back(std::move(o)); moved = true; }
            else rest.push_back(std::move(o));
        }
        todo = std::move(rest);
    }
    std::vector<std::string> cyc; for (auto& o : todo) { cyc.push_back(o.name); done.push_back(std::move(o)); }
    c.operations = std::move(done); return cyc;
}

// builds the graph operation by operation: the first error of every operation, attributed to it
template <class A>
std::vector<Diagnostic> check_graph(const ModelConfig& c, const std::shared_ptr<Backend<A>>& b, const std::map<std::string, int>& lines) {
    std::vector<Diagnostic> out; std::set<std::string> bad;
    auto at = [&](const std::string& n) { auto l = lines.find(n); return l == lines.end() ? 0 : l->second; };
    auto attempt = [&](const std::string& node, auto&& f) { try { f(); return true; } catch (const std::exception& e) { out.push_back({at(node), 0, e.what(), node}); bad.insert(node); return false; } };
    for (auto& p : c.parameters) if (std::find(p.shape.begin(), p.shape.end(), 0) != p.shape.end()) return out;      // a named size still open: shapes are checked once the tensors are loaded
    for (auto& s : c.states) if (std::find(s.shape.begin(), s.shape.end(), 0) != s.shape.end()) return out;
    TapeBuilder<A> t(b);
    for (auto& i : c.inputs) attempt(i.name, [&] { if (i.kind == InputKind::Sequence) t.declare_sequence(i.name, i.shape, i.requires_grad); else t.register_input(i.name, i.shape); });
    for (auto& s : c.states) attempt(s.name, [&] { t.declare_state(s.name, b->zeros(s.shape), s.requires_grad); });
    for (auto& p : c.parameters) attempt(p.name, [&] { t.register_parameter(p.name, b->zeros(p.shape), {.requires_grad = p.requires_grad}); });
    for (auto& o : c.operations) {
        if (std::any_of(o.inputs.begin(), o.inputs.end(), [&](const std::string& i) { return bad.count(i) > 0; })) { bad.insert(o.name); continue; }      // reported once, where it starts
        attempt(o.name, [&] { t.add_operation(o.type, o.name, o.inputs, {.params = o.params}); });
    }
    if (!bad.empty()) return out;
    for (auto& f : c.feedbacks) attempt(f.producer, [&] { t.feedback(f.state, f.producer, typename TapeBuilder<A>::FeedbackOptions{f.delay, f.steps, f.tol, f.max_iter}); });
    const std::string first = c.feedbacks.empty() ? "" : c.feedbacks[0].producer;
    if (out.empty()) attempt(first, [&] {
        if (c.loop) t.set_loop({.mode = c.loop->mode, .steps = c.loop->steps, .tol = c.loop->tol, .max_iter = c.loop->max_iter, .throw_if_not_converged = c.loop->throw_if_not_converged, .warm_start = c.loop->warm_start});
        t.build();
    });
    for (auto& l : c.losses) if (!t.graph().node_by_name.contains(l.node)) out.push_back({at(l.node), 0, "the loss " + l.type + " needs a computed tensor: '" + l.node + "' is not one", l.node});
    for (auto& o : c.optimizers) for (auto& n : o.minimize) if (!t.graph().node_by_name.contains(n)) out.push_back({at(n), 0, o.id() + " minimises '" + n + "', which the graph does not compute", n});
    return out;
}
inline std::vector<Diagnostic> check(const ModelConfig& c, const std::map<std::string, int>& lines = {}) {
    std::vector<Diagnostic> out;
    if (!dispatch_backend(c.backend, [&]<class B>() { using A = typename B::tensor_type; out = check_graph<A>(c, std::make_shared<B>(), lines); }))
        out.push_back({0, 0, "backend '" + c.backend + "' is not compiled in (" + available_backends() + ")", ""});
    return out;
}

class StepClock {
    using clock = std::chrono::steady_clock; clock::time_point from_ = clock::now(); std::vector<double> ms_;

public:
    void step_done() { ms_.push_back(std::chrono::duration<double, std::milli>(clock::now() - from_).count()); }      // first thing in the callback
    void resume() { from_ = clock::now(); }                                                                           // last thing in it
    std::size_t steps() const { return ms_.size(); }
    double first_ms() const { return ms_.empty() ? 0 : ms_.front(); }              // the graph is loaded and compiled, routes are decided and buffers allocated in it
    double median_ms() const {                                                    // of the others
        if (ms_.size() < 2) return first_ms();
        std::vector<double> v(ms_.begin() + 1, ms_.end()); std::nth_element(v.begin(), v.begin() + static_cast<std::ptrdiff_t>(v.size() / 2), v.end()); return v[v.size() / 2];
    }
};

template <class B>
class LossCurves {
    using A = typename B::tensor_type;
    struct Curve { std::string label; const LossSpec* spec; std::shared_ptr<const LossFunction<A>> fn; TensorValue target; };   // kept in the form it came in
    std::set<std::string> direct_; std::vector<Curve> curves_; std::shared_ptr<ModelConfig> c_;

public:
    explicit LossCurves(std::shared_ptr<ModelConfig> c) : c_(std::move(c)) {
        for (auto& o : c_->optimizers) direct_.insert(o.minimize.begin(), o.minimize.end());
        for (auto& l : c_->losses) direct_.erase(l.node);              // a prediction: its loss is reported, not the sum of its cells
        for (auto& l : c_->losses) {
            Curve k{l.type + "(" + l.node + (l.target ? ", " + *l.target : "") + ")", &l, LossRegistry<A>::instance().create(l.type, l.params), {}};
            if (l.target) {                                           // where a target comes from: the order of GraphLoader
                if (auto t = c_->tensors.find(*l.target); t != c_->tensors.end()) k.target = t->second;
                else if (auto f = c_->files.find(*l.target); f != c_->files.end()) k.target = load_tensor_file(f->second, GraphLoader<A>(c_, std::make_shared<B>(), nullptr).declared_shape(*l.target));
                else if (auto d = c_->data.find(*l.target); d != c_->data.end()) { for (auto& row : d->second) for (double v : row) k.target.dense.push_back(static_cast<float>(v)); }
                else continue;                                         // testing without the target: no loss value
            }
            if (k.fn) curves_.push_back(std::move(k));
        }
    }
    // a value that is not finite is passed on as it is: a diverging run has to show
    std::vector<std::pair<std::string, double>> operator()(GradientTape<A>& tape) const {
        std::vector<std::pair<std::string, double>> out; const auto& b = *tape.backend();
        for (auto& n : direct_) out.emplace_back(n, b.sum_all(value_of(tape.tensor(n))));
        for (auto& k : curves_) {
            const auto& v = value_of(tape.tensor(k.spec->node)); const auto sh = b.shape(v);
            if (const auto x = loss_value(k.spec->type, k.fn->effective_params(), b.to_vector(v), k.target.sparse ? k.target.values() : k.target.dense, sh.empty() ? 1 : static_cast<std::size_t>(sh.back()))) out.emplace_back(k.label, *x);
        }
        return out;
    }
};

}  // namespace logds::AGREE::lang
