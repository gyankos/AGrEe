// trainer.hpp - runs a YAML-described experiment (graph + optimiser + losses) with an indicators progress bar.
#pragma once
#include <fstream>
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

    void run(std::ostream& os = std::cout) {
        std::unique_ptr<GradientTape<A>> tape;
        std::unique_ptr<Optimizer<A>> opt;
        std::size_t start = 0;
        if (!cfg_->resume.empty()) {
            auto m = load_checkpoint<A>(cfg_->resume, *builder_, *b_);
            tape = std::move(m.tape);
            opt = m.optimizer ? std::move(m.optimizer) : tape->create_optimizer(cfg_->optimizer.name, cfg_->optimizer.params);
            start = m.step;
            os << std::format("Ripresa da '{}' al passo {}\n", cfg_->resume, start);
        } else {
            tape = loader_->load();
            opt = tape->create_optimizer(cfg_->optimizer.name, cfg_->optimizer.params);
        }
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
        tape->set_keep_sparse_grads(true);
        tape->check_compliance_before_forward(feed);
        tape->set_verbose(false);
        if (!cfg_->dot.empty()) {
            std::ofstream(cfg_->dot) << tape->to_dot();
            os << "Architettura scritta in " << cfg_->dot << "\n";
        }
        const auto& T = cfg_->training;
        Progress::set_enabled(T.progress && Progress::bar_visible());
        Progress bar("training", T.steps > start ? T.steps - start : 0);
        for (std::size_t step = start; step < T.steps; ++step) {
            tape->forward(feed);
            for (auto& l : losses) { if (l.has_target) tape->add_loss(l.node, l.fn, l.target); else tape->add_loss(l.node, l.fn); }
            for (const auto& node : cfg_->minimize)   // a node to minimise: dL/dnode = 1 at every cell
                tape->add_loss(node, LossFn<A>([](const A& pred, const A*, const Backend<A>& b) { return b.ones_like(pred); }));
            tape->backward();
            const double raw_norm = opt->clip_grad_and_step(T.max_norm);
            if (T.log_every && (step % T.log_every == 0 || step + 1 == T.steps)) {
                std::string extra;
                if (!T.watch.empty()) extra = std::format(" | {} Total Sum: {:.6f}", T.watch, b_->sum_all(value_of(tape->tensor(T.watch))));
                bar.status(std::format("Step {:5d} | Norma L2: {:6.4f}{}", step, raw_norm, extra));
            }
            bar.tick();
        }
        bar.finish();
        if (!cfg_->save.empty()) {
            save_checkpoint<A>(cfg_->save, *tape, opt.get(), T.steps);
            os << "Checkpoint salvato in " << cfg_->save << "\n";
        }
    }

private:
    std::shared_ptr<ModelConfig> cfg_;
    std::shared_ptr<Backend<A>> b_;
    std::shared_ptr<GraphLoader<A>> loader_;
    std::shared_ptr<TapeBuilder<A>> builder_;
    std::shared_ptr<LossRegistry<A>> losses_;
};

}  // namespace logds::AGREE
