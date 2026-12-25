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
        auto first_value = [&](const InitSpec& i, const IntShape& shape, const std::string& name) {      // the values of the data section, else the initialisation
            const auto d = cfg_->data.find(name); if (d == cfg_->data.end()) return init_of(i, shape, name);
            std::vector<float> flat; for (auto& row : d->second) for (double v : row) flat.push_back(static_cast<float>(v));
            std::int64_t n = 1; for (auto k : shape) n *= k;
            if (static_cast<std::int64_t>(flat.size()) != n) throw std::invalid_argument(std::format("Dato '{}': {} valori per {} celle", name, flat.size(), n));
            return b_->from_vector(flat, shape);
        };
        for (auto& st : cfg_->states) builder_->declare_state(st.name, first_value(st.init, st.shape, st.name), st.requires_grad);
        for (auto& p : cfg_->parameters) {
            A data = first_value(p.init, p.shape, p.name);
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
        const auto n = static_cast<std::int64_t>(flat.size());
        IntShape shape{static_cast<std::int64_t>(it->second.size()), static_cast<std::int64_t>(it->second.empty() ? 0 : it->second[0].size())};
        for (auto& in : cfg_->inputs) if (in.name == name) {   // the data section holds matrices: an input declared with another rank reads the same values in its own shape
            const std::size_t rank = in.shape.size() + (in.kind == InputKind::Sequence ? 1 : 0);
            if (rank == 0 && n == 1) shape = {};
            else if (rank == 1) shape = {n};
            else if (rank > 2) {
                std::int64_t per = 1; IntShape tail;
                for (std::size_t k = in.kind == InputKind::Sequence ? 0 : 1; k < in.shape.size(); ++k) {
                    auto* d = std::get_if<std::int64_t>(&in.shape[k]);
                    if (!d) throw std::invalid_argument(std::format("Dato '{}': con {} assi solo il primo puo' essere simbolico", name, rank));
                    tail.push_back(*d); per *= *d;
                }
                if (per == 0 || n % per) throw std::invalid_argument(std::format("Dato '{}': {} valori non riempiono la forma dichiarata", name, n));
                shape = {n / per}; shape.insert(shape.end(), tail.begin(), tail.end());
            }
        }
        return b_->from_vector(flat, shape);
    }

private:
    std::shared_ptr<ModelConfig> cfg_;
    std::shared_ptr<Backend<A>> b_;
    std::shared_ptr<TapeBuilder<A>> builder_;
};

}  // namespace logds::AGREE
