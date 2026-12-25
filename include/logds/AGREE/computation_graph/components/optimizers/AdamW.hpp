// AdamW.hpp - optimiser "AdamW".
#pragma once
#include "logds/AGREE/computation_graph/components/optimizers/optimizer.hpp"

namespace logds::AGREE {

/**
 * Adam with decoupled weight decay. State (m, v) is allocated lazily from the shape of the first gradient seen.
 */
template <class A>
class AdamW final : public OptimizerCRTP<AdamW<A>, A> {
public:
    static constexpr std::string_view kName = "AdamW";
    static inline const OptimizerParams kDefaults{.lr = 0.001, .weight_decay = 0.01, .beta1 = 0.9, .beta2 = 0.999, .eps = 1e-8};
    using Base = OptimizerCRTP<AdamW<A>, A>;
    using Base::Base;

    void update() override {
        this->dense_grads();
        auto& b = *this->b_;
        [[maybe_unused]] const double lr = this->lr(), wd = this->weight_decay();
        const double beta1 = *this->hp_.beta1, beta2 = *this->hp_.beta2, eps = *this->hp_.eps;
        ++t_;
        for (auto& p : this->params_) {
            if (!p->has_grad()) continue;
            const A& g = p->grad;
            const auto& key = p->name;
            if (!m_.contains(key)) { m_.emplace(key, b.zeros_like(g)); v_.emplace(key, b.zeros_like(g)); }
            if (b.inplace()) {  // JIT in-place mode: moments and weights updated in their own buffers, same arithmetic order
                A& m = m_.at(key);
                A& v = v_.at(key);
                b.muls_(m, beta1);
                b.add_(m, b.muls(g, 1.0 - beta1));
                b.muls_(v, beta2);
                b.add_(v, b.muls(b.square(g), 1.0 - beta2));
                A upd = b.mul(b.rdivs(lr, b.adds(b.sqrt(b.divs(v, 1.0 - std::pow(beta2, static_cast<double>(t_)))), eps)),
                              b.divs(m, 1.0 - std::pow(beta1, static_cast<double>(t_))));
                A& w = p->data;
                b.sub_(w, b.muls(w, lr * wd));
                b.sub_(w, upd);
                continue;
            }
            m_.at(key) = b.add(b.muls(m_.at(key), beta1), b.muls(g, 1.0 - beta1));
            v_.at(key) = b.add(b.muls(v_.at(key), beta2), b.muls(b.square(g), 1.0 - beta2));
            A m_hat = b.divs(m_.at(key), 1.0 - std::pow(beta1, static_cast<double>(t_)));
            A v_hat = b.divs(v_.at(key), 1.0 - std::pow(beta2, static_cast<double>(t_)));
            A& w = p->data;
            w = b.sub(w, b.muls(w, lr * wd));                                        // decoupled weight decay
            w = b.sub(w, b.mul(b.rdivs(lr, b.adds(b.sqrt(v_hat), eps)), m_hat));
        }
    }
    std::vector<std::pair<std::string, A>> state_tensors() const override {
        std::vector<std::pair<std::string, A>> out;
        Optimizer<A>::dump(out, "m/", m_);
        Optimizer<A>::dump(out, "v/", v_);
        return out;
    }
    std::map<std::string, double> state_scalars() const override { return {{"t", static_cast<double>(t_)}}; }
    void load_state(const std::map<std::string, A>& tensors, const std::map<std::string, double>& scalars) override {
        Optimizer<A>::restore(m_, "m/", tensors);
        Optimizer<A>::restore(v_, "v/", tensors);
        if (auto it = scalars.find("t"); it != scalars.end()) t_ = static_cast<std::int64_t>(it->second);
    }
private:
    std::int64_t t_ = 0;
    std::map<std::string, A> m_, v_;
};

inline const AutoRegisterOptimizer<AdamW> auto_register_optimizer_adamw{};

}  // namespace logds::AGREE
