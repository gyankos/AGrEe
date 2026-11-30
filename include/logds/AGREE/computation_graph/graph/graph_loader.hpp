// graph_loader.hpp - populates a TapeBuilder from a ModelConfig by calling the very same methods a hand-written main uses.
#pragma once
#include "logds/AGREE/design_patterns/ioc.hpp"
#include "logds/AGREE/data/model_config.hpp"
#include "logds/AGREE/grad_engine/grad_engine.hpp"

namespace logds::AGREE {

template <class A>
class GraphLoader {
public:
    using Dependencies = ioc::Deps<ModelConfig, Backend<A>, TapeBuilder<A>>;
    GraphLoader(std::shared_ptr<ModelConfig> cfg, std::shared_ptr<Backend<A>> backend, std::shared_ptr<TapeBuilder<A>> builder)
        : cfg_(std::move(cfg)), b_(std::move(backend)), builder_(std::move(builder)) {}

    std::unique_ptr<GradientTape<A>> load() {
        if (cfg_->grad_clip) builder_->set_grad_clip(*cfg_->grad_clip);   // before the operators: each one captures the policy when it is added
        for (auto& in : cfg_->inputs) builder_->register_input(in.name, in.shape);
        for (auto& p : cfg_->parameters) {
            if (p.init.type != "randn" && p.init.type != "zeros")
                throw std::invalid_argument(std::format("Inizializzazione '{}' sconosciuta per '{}'", p.init.type, p.name));
            A data = p.init.type == "randn" ? b_->muls(b_->randn(p.shape, p.init.seed), p.init.scale) : b_->zeros(p.shape);
            builder_->register_parameter(p.name, std::move(data), {.requires_grad = p.requires_grad});
        }
        for (auto& o : cfg_->operations) builder_->add_operation(o.type, o.name, o.inputs, {.parents = o.parents, .params = o.params});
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
