// trainer.hpp - runs a YAML-described experiment (graph + optimiser + losses) with an indicators progress bar.
#pragma once
#include <algorithm>
#include <fstream>
#include <functional>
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

    void run(std::ostream& os = std::cout) {
        std::unique_ptr<GradientTape<A>> tape;
        std::vector<std::unique_ptr<Optimizer<A>>> opts;
        std::size_t start = 0;
        std::vector<OptimizerSpec> specs = cfg_->optimizers;
        if (specs.empty() && !cfg_->losses.empty()) specs.emplace_back();   // losses without an optimizer: the default one
        if (!cfg_->resume.empty()) {
            auto m = load_checkpoint<A>(cfg_->resume, *builder_, *b_);
            tape = std::move(m.tape);
            if (m.optimizer) opts.push_back(std::move(m.optimizer));
            if (!m.optimizers.empty()) for (auto& s : specs) {   // by name: the order in the file does not matter
                auto o = m.optimizers.find(s.id());
                if (o == m.optimizers.end()) throw std::invalid_argument(std::format("Il checkpoint non contiene l'ottimizzatore '{}'", s.id()));
                opts.push_back(std::move(o->second));
            }
            if (!opts.empty() && opts.size() != specs.size()) throw std::invalid_argument(std::format("Il checkpoint contiene {} ottimizzatori, la configurazione {}", opts.size(), specs.size()));
            start = m.step;
            os << std::format("Ripresa da '{}' al passo {}\n", cfg_->resume, start);
        } else tape = loader_->load();
        std::map<std::string, A> feed;
        for (auto& in : cfg_->inputs) feed.emplace(in.name, loader_->matrix(in.name));

        struct Bound {
            std::shared_ptr<const LossFunction<A>> fn;
            std::string node;
            A target{};
            bool has_target = false;
        };
        std::vector<Bound> losses;
        for (auto& l : cfg_->losses) {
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
        if (opts.empty())
            for (std::size_t k = 0; k < specs.size(); ++k)
                opts.push_back(specs.size() == 1 ? tape->create_optimizer(specs[k].type, specs[k].params) : tape->create_optimizer(specs[k].type, specs[k].params, tape->parameters_of(groups[k].nodes)));

        tape->set_keep_sparse_grads(true);
        tape->check_compliance_before_forward(feed);
        tape->set_verbose(false);
        if (!cfg_->dot.empty()) {
            std::ofstream(cfg_->dot) << tape->to_dot();
            os << "Architettura scritta in " << cfg_->dot << "\n";
        }
        if (opts.empty()) {   // a forward-only model
            tape->forward(feed);
            if (on_step_) on_step_(0, *tape, {});
            return;
        }
        auto backward = [&](const Group& g) {
            for (auto i : g.losses) { auto& l = losses[i]; if (l.has_target) tape->add_loss(l.node, l.fn, l.target); else tape->add_loss(l.node, l.fn); }
            for (const auto& node : g.direct) tape->add_loss(node, LossFn<A>([](const A& pred, const A*, const Backend<A>& b) { return b.ones_like(pred); }));   // dL/dnode = 1
            tape->backward();
        };
        const auto& T = cfg_->training;
        Progress::set_enabled(T.progress && Progress::bar_visible());
        Progress bar("training", T.steps > start ? T.steps - start : 0);
        for (std::size_t step = start; step < T.steps; ++step) {
            tape->forward(feed);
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
        }
        bar.finish();
        if (!cfg_->save.empty()) {
            std::vector<std::pair<std::string, const Optimizer<A>*>> raw; for (std::size_t k = 0; k < opts.size(); ++k) raw.emplace_back(specs[k].id(), opts[k].get());
            save_checkpoint<A>(cfg_->save, *tape, raw, T.steps);
            os << "Checkpoint salvato in " << cfg_->save << "\n";
        }
    }

private:
    std::shared_ptr<ModelConfig> cfg_;
    std::shared_ptr<Backend<A>> b_;
    std::shared_ptr<GraphLoader<A>> loader_;
    std::shared_ptr<TapeBuilder<A>> builder_;
    std::shared_ptr<LossRegistry<A>> losses_;
    StepHook on_step_;
};

}  // namespace logds::AGREE
