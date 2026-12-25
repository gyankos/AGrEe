// trainer.hpp - runs a YAML-described experiment (graph + optimiser + losses) with an indicators progress bar.
#pragma once
#include <algorithm>
#include <filesystem>
#include <fstream>
#include <functional>
#include <set>
#include <iostream>

#include "logds/AGREE/grad_engine/checkpoint.hpp"
#include "logds/AGREE/computation_graph/graph/graph_loader.hpp"
#include "logds/AGREE/utilities/progress.hpp"

namespace logds::AGREE {

template <class A>
class Trainer {
public:
    using Dependencies = ioc::Deps<ModelConfig, Backend<A>, GraphLoader<A>, TapeBuilder<A>, LossRegistry<A>>;
    Trainer(std::shared_ptr<ModelConfig> cfg, std::shared_ptr<Backend<A>> backend, std::shared_ptr<GraphLoader<A>> loader,
            std::shared_ptr<TapeBuilder<A>> builder, std::shared_ptr<LossRegistry<A>> losses)
        : cfg_(std::move(cfg)), b_(std::move(backend)), loader_(std::move(loader)), builder_(std::move(builder)), losses_(std::move(losses)) {}

    // called after every step (the values of the forward pass are still in the tape); norms: the raw gradient norm of each optimizer
    using StepHook = std::function<void(std::size_t step, GradientTape<A>& tape, const std::vector<double>& norms)>;
    void set_on_step(StepHook h) { on_step_ = std::move(h); }
    void set_should_stop(std::function<bool()> f) { should_stop_ = std::move(f); }   // asked before every step: the run then ends in order (model saved, outputs returned)

    // Returns the tensors named in `outputs` (any tensor of the graph), computed with the final parameters; also written to `outputs_dir` when it is set.
    std::map<std::string, A> run(std::ostream& os = std::cout) {
        std::unique_ptr<GradientTape<A>> tape;
        std::vector<std::unique_ptr<Optimizer<A>>> opts;
        std::size_t start = 0;
        const auto stop = [&] { return should_stop_ && should_stop_(); };
        std::vector<OptimizerSpec> specs = cfg_->optimizers;
        if (specs.empty() && !cfg_->losses.empty()) specs.emplace_back();   // losses without an optimizer: the default one
        if (!cfg_->training.train) specs.clear();
        tape = loader_->load(cfg_->training.jit);
        std::map<std::string, A> feed;
        typename GradientTape<A>::SparseInputMap sparse;   // inputs that came as sparse tensors are bound as they are
        std::set<std::string> read; for (auto& o : cfg_->operations) read.insert(o.inputs.begin(), o.inputs.end());
        for (auto& in : cfg_->inputs) {
            if (!cfg_->training.train && !read.count(in.name) && !loader_->has_value(in.name)) continue;      // testing needs no loss target
            if (auto c = loader_->sparse(in.name)) sparse.emplace(in.name, c); else feed.emplace(in.name, loader_->matrix(in.name));
        }
        auto forward = [&] { if (sparse.empty()) tape->forward(feed); else tape->forward(feed, sparse); };
        auto returned = [&] {
            std::map<std::string, A> r;
            for (auto& n : cfg_->outputs) {
                const A& v = tape->tensor(n).value_of_data(); r.emplace(n, b_->muls(v, 1.0));
                if (!cfg_->outputs_dir.empty()) save_tensor_file((std::filesystem::path(cfg_->outputs_dir) / (n + ".npy")).string(), b_->shape(v), b_->to_vector(v));
            }
            return r;
        };

        struct Bound {
            std::shared_ptr<const LossFunction<A>> fn;
            std::string node;
            A target{};
            bool has_target = false;
        };
        std::vector<Bound> losses;
        if (cfg_->training.train) for (auto& l : cfg_->losses) {
            std::shared_ptr<const LossFunction<A>> fn = losses_->create(l.type, l.params);
            if (!fn) throw std::invalid_argument(std::format("Loss '{}' non riconosciuta", l.type));
            if (fn->needs_target() && !l.target) throw std::invalid_argument(std::format("La loss '{}' sul nodo '{}' richiede 'target'", l.type, l.node));
            tape->declare_loss_input(l.node, l.input.value_or(fn->input()));   // before the first forward: a Coo-reading loss lets its sink deliver a Coo
            if (l.target) losses.push_back({fn, l.node, loader_->matrix(*l.target), true});
            else losses.push_back({fn, l.node, A{}, false});
        }
        // What each optimizer minimises: the declared losses on its nodes, and the nodes without one directly. One optimizer also takes every declared loss it does not name.
        struct Group { std::vector<std::size_t> losses; std::vector<std::string> direct, nodes; };
        std::vector<Group> groups(specs.size());
        for (std::size_t k = 0; k < specs.size(); ++k) {
            auto& g = groups[k];
            for (std::size_t i = 0; i < losses.size(); ++i) {
                const auto& ns = specs[k].minimize;
                if (specs.size() == 1 || std::find(ns.begin(), ns.end(), losses[i].node) != ns.end()) { g.losses.push_back(i); g.nodes.push_back(losses[i].node); }
            }
            for (auto& n : specs[k].minimize) if (std::none_of(losses.begin(), losses.end(), [&](const Bound& l) { return l.node == n; })) { g.direct.push_back(n); g.nodes.push_back(n); }
            if (g.nodes.empty() && specs.size() > 1) throw std::invalid_argument(std::format("L'ottimizzatore '{}' non ha nulla da minimizzare ('minimize')", specs[k].id()));
        }
        if (specs.size() > 1)
            for (std::size_t i = 0; i < losses.size(); ++i)
                if (std::none_of(groups.begin(), groups.end(), [&](const Group& g) { return std::find(g.losses.begin(), g.losses.end(), i) != g.losses.end(); }))
                    throw std::invalid_argument(std::format("La loss sul nodo '{}' non e' minimizzata da alcun ottimizzatore", losses[i].node));
        for (std::size_t k = 0; k < specs.size(); ++k)
            opts.push_back(specs.size() == 1 ? tape->create_optimizer(specs[k].type, specs[k].params) : tape->create_optimizer(specs[k].type, specs[k].params, tape->parameters_of(groups[k].nodes)));

        if (!cfg_->resume.empty()) {   // the saved parameters (and optimizer states) go into this configuration's graph: cycles, sequences and the JIT work as in a fresh run
            const YAML::Node saved = YAML::LoadFile(cfg_->resume); std::set<std::string> have;
            for (auto&& t : saved["tensors"]) have.insert(t["name"].as<std::string>());
            for (auto& p : cfg_->parameters) if (!have.count(p.name)) throw std::invalid_argument(std::format("Il modello salvato '{}' non contiene il parametro '{}'", cfg_->resume, p.name));
            std::vector<std::pair<std::string, Optimizer<A>*>> os_; for (std::size_t k = 0; k < opts.size(); ++k) os_.emplace_back(specs[k].id(), opts[k].get());
            start = restore_checkpoint<A>(cfg_->resume, *tape, os_, os);
            os << std::format("Ripresa da '{}' al passo {}\n", cfg_->resume, start);
        }
        auto save = [&](std::size_t step) {   // written next to the target, then renamed: a reader never sees half a model
            std::vector<std::pair<std::string, const Optimizer<A>*>> raw; for (std::size_t k = 0; k < opts.size(); ++k) raw.emplace_back(specs[k].id(), opts[k].get());
            const std::string part = cfg_->save + ".part"; save_checkpoint<A>(part, *tape, raw, step); std::filesystem::rename(part, cfg_->save);
        };
        tape->set_keep_sparse_grads(true);
        tape->set_verbose(false);
        tape->check_compliance_before_forward(feed, sparse);
        if (!cfg_->dot.empty()) {
            std::ofstream(cfg_->dot) << tape->to_dot();
            os << "Architettura scritta in " << cfg_->dot << "\n";
        }
        if (opts.empty()) {   // a forward-only model
            forward();
            if (on_step_) on_step_(0, *tape, {});
            return returned();
        }
        auto backward = [&](const Group& g) {
            for (auto i : g.losses) { auto& l = losses[i]; if (l.has_target) tape->add_loss(l.node, l.fn, l.target); else tape->add_loss(l.node, l.fn); }
            for (const auto& node : g.direct) tape->add_loss(node, LossFn<A>([](const A& pred, const A*, const Backend<A>& b) { return b.ones_like(pred); }));   // dL/dnode = 1
            tape->backward();
        };
        const auto& T = cfg_->training;
        Progress::set_enabled(T.progress && Progress::bar_visible());
        Progress bar("training", T.steps > start ? T.steps - start : 0);
        std::size_t done = start;
        for (std::size_t step = start; step < T.steps && !stop(); ++step) {
            forward();
            std::vector<double> norms;
            if (opts.size() == 1) { backward(groups[0]); norms.push_back(opts[0]->clip_grad_and_step(T.max_norm)); }
            else {   // one backward pass per optimizer from the same forward pass; the gradients are kept until all passes are done, then every optimizer steps
                std::vector<std::vector<A>> kept(opts.size());
                for (std::size_t k = 0; k < opts.size(); ++k) {
                    if (k) tape->zero_graph_grads();
                    backward(groups[k]);
                    opts[k]->dense_grads();
                    for (auto& p : opts[k]->parameters()) kept[k].push_back(p->has_grad() ? b_->muls(p->grad, 1.0) : b_->zeros_like(p->data));
                }
                for (std::size_t k = 0; k < opts.size(); ++k) {
                    for (std::size_t i = 0; i < kept[k].size(); ++i) opts[k]->parameters()[i]->set_grad(std::move(kept[k][i]));
                    norms.push_back(opts[k]->clip_grad_and_step(T.max_norm));
                }
            }
            if (on_step_) on_step_(step, *tape, norms);
            if (T.log_every && (step % T.log_every == 0 || step + 1 == T.steps)) {
                std::string extra, ns;
                for (double n : norms) ns += std::format("{}{:6.4f}", ns.empty() ? "" : " / ", n);
                if (!T.watch.empty()) extra = std::format(" | {} Total Sum: {:.6f}", T.watch, b_->sum_all(value_of(tape->tensor(T.watch))));
                bar.status(std::format("Step {:5d} | Norma L2: {}{}", step, ns, extra));
            }
            bar.tick();
            done = step + 1;
            if (T.save_every && !cfg_->save.empty() && done % T.save_every == 0) save(done);
        }
        bar.finish();
        if (!cfg_->save.empty()) {
            save(done);
            os << "Checkpoint salvato in " << cfg_->save << "\n";
        }
        if (!cfg_->outputs.empty()) forward();   // the last step updated the parameters after its forward pass
        return returned();
    }

private:
    std::shared_ptr<ModelConfig> cfg_;
    std::shared_ptr<Backend<A>> b_;
    std::shared_ptr<GraphLoader<A>> loader_;
    std::shared_ptr<TapeBuilder<A>> builder_;
    std::shared_ptr<LossRegistry<A>> losses_;
    StepHook on_step_;
    std::function<bool()> should_stop_;
};

}  // namespace logds::AGREE
