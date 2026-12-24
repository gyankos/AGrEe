// graph_loader.hpp - populates a TapeBuilder from a ModelConfig by calling the very same methods a hand-written main uses.
#pragma once
#include "logds/AGREE/design_patterns/ioc.hpp"
#include "logds/AGREE/data/model_config.hpp"
#include "logds/AGREE/grad_engine/grad_engine.hpp"

namespace logds::AGREE {

template <class A>
class GraphLoader {
public:
    using Builder = TapeBuilder<A>;
    using Dependencies = ioc::Deps<ModelConfig, Backend<A>, TapeBuilder<A>>;
    GraphLoader(std::shared_ptr<ModelConfig> cfg, std::shared_ptr<Backend<A>> backend, std::shared_ptr<TapeBuilder<A>> builder)
        : cfg_(std::move(cfg)), b_(std::move(backend)), builder_(std::move(builder)) {}

    std::unique_ptr<GradientTape<A>> load() {
        if (cfg_->grad_clip) builder_->set_grad_clip(*cfg_->grad_clip);   // before the operators: each one captures the policy when it is added
        for (auto& in : cfg_->inputs) {
            switch (in.kind) {
                case InputKind::Static: builder_->register_input(in.name, in.shape); break;
                case InputKind::Sequence: builder_->declare_sequence(in.name, in.shape, in.requires_grad); break;
            }
        }
        auto init_of = [&](const InitSpec& i, const IntShape& shape, const std::string& name) {
            if (i.type != "randn" && i.type != "zeros") throw std::invalid_argument(std::format("Inizializzazione '{}' sconosciuta per '{}'", i.type, name));
            return i.type == "randn" ? b_->muls(b_->randn(shape, i.seed), i.scale) : b_->zeros(shape);
        };
        for (auto& st : cfg_->states) builder_->declare_state(st.name, init_of(st.init, st.shape, st.name), st.requires_grad);
        for (auto& p : cfg_->parameters) {
            A data = init_of(p.init, p.shape, p.name);
            builder_->register_parameter(p.name, std::move(data), {.requires_grad = p.requires_grad});
        }
        for (auto& o : cfg_->operations) builder_->add_operation(o.type, o.name, o.inputs, {.parents = o.parents, .params = o.params});
        for (auto& f : cfg_->feedbacks) builder_->feedback(f.state, f.producer, typename Builder::FeedbackOptions{f.delay, f.steps, f.tol, f.max_iter});
        if (cfg_->loop) builder_->set_loop({.mode = cfg_->loop->mode, .steps = cfg_->loop->steps, .tol = cfg_->loop->tol, .max_iter = cfg_->loop->max_iter, .throw_if_not_converged = cfg_->loop->throw_if_not_converged, .warm_start = cfg_->loop->warm_start});
        for (auto& r : cfg_->record) builder_->record_sequence(r);
        return builder_->build();
    }
    A matrix(const std::string& name) const {
        auto it = cfg_->data.find(name);
        if (it == cfg_->data.end()) throw std::invalid_argument(std::format("Dato '{}' non presente nella sezione data del YAML", name));
        std::vector<float> flat;
        for (auto& row : it->second)
            for (double v : row) flat.push_back(static_cast<float>(v));
        return b_->from_vector(flat, {static_cast<std::int64_t>(it->second.size()), static_cast<std::int64_t>(it->second.empty() ? 0 : it->second[0].size())});
    }

private:
    std::shared_ptr<ModelConfig> cfg_;
    std::shared_ptr<Backend<A>> b_;
    std::shared_ptr<TapeBuilder<A>> builder_;
};

}  // namespace logds::AGREE
