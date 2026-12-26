// SGDMomentum.hpp - optimiser "SGDMomentum".
#pragma once
#include "logds/AGREE/computation_graph/components/optimizers/optimizer.hpp"

namespace logds::AGREE {

/**
 * SGD with momentum: v = momentum*v + lr*g; w -= lr*wd*w; w -= v (decoupled decay, as in Python).
 */
template <class A>
class SGDMomentum final : public OptimizerCRTP<SGDMomentum<A>, A> {
public:
    static constexpr std::string_view kName = "SGDMomentum";
    static inline const OptimizerParams kDefaults{.lr = 0.001, .weight_decay = 0.01, .momentum = 0.9};
    using Base = OptimizerCRTP<SGDMomentum<A>, A>;
    using Base::Base;

    void update() override {
        this->dense_grads();
        auto& b = *this->b_;
        [[maybe_unused]] const double lr = this->lr(), wd = this->weight_decay();
        const double momentum = *this->hp_.momentum;
        for (auto& p : this->params_) {
            if (!p->has_grad()) continue;
            const A& g = p->grad;
            const auto& key = p->name;
            if (!v_.contains(key)) v_.emplace(key, b.zeros_like(g));
            A& w = p->data;
            if (b.inplace()) {  // JIT in-place mode: same arithmetic in the same order, on the persistent state / parameter buffers
                A& v = v_.at(key);
                b.muls_(v, momentum);
                b.add_(v, b.muls(g, lr));
                b.sub_(w, b.muls(w, lr * wd));
                b.sub_(w, v);
                continue;
            }
            v_.at(key) = b.add(b.muls(v_.at(key), momentum), b.muls(g, lr));
            w = b.sub(w, b.muls(w, lr * wd));
            w = b.sub(w, v_.at(key));
        }
    }
    std::vector<std::pair<std::string, A>> state_tensors() const override {
        std::vector<std::pair<std::string, A>> out;
        Optimizer<A>::dump(out, "v/", v_);
        return out;
    }
    void load_state(const std::map<std::string, A>& tensors, const std::map<std::string, double>&) override { Optimizer<A>::restore(v_, "v/", tensors); }
private:
    std::map<std::string, A> v_;
};

inline const AutoRegisterOptimizer<SGDMomentum> auto_register_optimizer_sgdmomentum{};

}  // namespace logds::AGREE
