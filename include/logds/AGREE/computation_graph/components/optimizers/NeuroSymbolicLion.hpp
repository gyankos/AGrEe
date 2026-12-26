// NeuroSymbolicLion.hpp - optimiser "NSLion".
#pragma once
#include "logds/AGREE/computation_graph/components/optimizers/optimizer.hpp"

namespace logds::AGREE {

/**
 * Lion adapted to topologies with hard and relaxed logic constraints: same sign-based update with a stricter default
 * gradient-norm clip (0.25) so the fuzzy boundaries are preserved.
 */
template <class A>
class NeuroSymbolicLion final : public OptimizerCRTP<NeuroSymbolicLion<A>, A> {
public:
    static constexpr std::string_view kName = "NSLion";
    static inline const OptimizerParams kDefaults{.lr = 0.00005, .weight_decay = 0.005, .beta1 = 0.95, .beta2 = 0.98};
    static constexpr double kDefaultMaxNorm = 0.25;
    using Base = OptimizerCRTP<NeuroSymbolicLion<A>, A>;
    using Base::Base;

    void update() override {
        this->dense_grads();
        auto& b = *this->b_;
        [[maybe_unused]] const double lr = this->lr(), wd = this->weight_decay();
        const double beta1 = *this->hp_.beta1, beta2 = *this->hp_.beta2;
        for (auto& p : this->params_) {
            if (!p->has_grad()) continue;
            const auto& key = p->name;
            const A& grad = p->grad;                       // already rescaled by clip_grad_and_step
            if (!m_.contains(key)) m_.emplace(key, b.zeros_like(grad));
            if (b.inplace()) {  // JIT in-place mode: weights and momentum updated in their own buffers, same arithmetic order
                A& m = m_.at(key);
                A c = b.muls(m, beta1);
                b.add_(c, b.muls(grad, 1.0 - beta1));
                A dir = b.sign_pm(c);
                A& wi = p->data;
                if (wd != 0.0) b.sub_(wi, b.muls(wi, lr * wd));
                b.sub_(wi, b.muls(dir, lr));
                b.muls_(m, beta2);
                b.add_(m, b.muls(grad, 1.0 - beta2));
                continue;
            }
            A c_update = b.add(b.muls(m_.at(key), beta1), b.muls(grad, 1.0 - beta1));   // interpolation with beta1
            A step_direction = b.sign_pm(c_update);                                     // pure sign: same magnitude everywhere
            A& w = p->data;
            if (wd != 0.0) w = b.sub(w, b.muls(w, lr * wd));                            // decoupled decay before the step
            w = b.sub(w, b.muls(step_direction, lr));
            m_.at(key) = b.add(b.muls(m_.at(key), beta2), b.muls(grad, 1.0 - beta2));   // momentum tracked with beta2
        }
    }
    std::vector<std::pair<std::string, A>> state_tensors() const override {
        std::vector<std::pair<std::string, A>> out;
        Optimizer<A>::dump(out, "m/", m_);
        return out;
    }
    void load_state(const std::map<std::string, A>& tensors, const std::map<std::string, double>&) override { Optimizer<A>::restore(m_, "m/", tensors); }
private:
    std::map<std::string, A> m_;
};

inline const AutoRegisterOptimizer<NeuroSymbolicLion> auto_register_optimizer_nslion{};

}  // namespace logds::AGREE
