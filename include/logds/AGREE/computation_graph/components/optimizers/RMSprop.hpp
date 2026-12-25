// RMSprop.hpp - optimiser "RMSprop".
#pragma once
#include "logds/AGREE/computation_graph/components/optimizers/optimizer.hpp"

namespace logds::AGREE {

/**
 * RMSprop with momentum: v = alpha*v + (1-alpha)*g^2; m = momentum*m + g/(sqrt(v)+eps); w -= lr*m.
 * Weight decay is coupled here (added to the gradient, as in Python), unlike AdamW/SGD/AdaGrad/Lion.
 */
template <class A>
class RMSprop final : public OptimizerCRTP<RMSprop<A>, A> {
public:
    static constexpr std::string_view kName = "RMSprop";
    static inline const OptimizerParams kDefaults{.lr = 0.001, .weight_decay = 0.0, .momentum = 0.9, .alpha = 0.99, .eps = 1e-8};
    using Base = OptimizerCRTP<RMSprop<A>, A>;
    using Base::Base;

    void update() override {
        this->dense_grads();
        auto& b = *this->b_;
        [[maybe_unused]] const double lr = this->lr(), wd = this->weight_decay();
        const double alpha = *this->hp_.alpha, momentum = *this->hp_.momentum, eps = *this->hp_.eps;
        for (auto& p : this->params_) {
            if (!p->has_grad()) continue;
            const auto& key = p->name;
            A grad = p->grad;                              // already rescaled by clip_grad_and_step
            if (wd != 0.0) grad = b.add(grad, b.muls(p->data, wd));
            if (!v_.contains(key)) { v_.emplace(key, b.zeros_like(grad)); m_.emplace(key, b.zeros_like(grad)); }
            if (b.inplace()) {  // JIT in-place mode: moments and weights updated in their own buffers, same arithmetic order
                A& v = v_.at(key);
                A& m = m_.at(key);
                b.muls_(v, alpha);
                b.add_(v, b.muls(b.square(grad), 1.0 - alpha));
                A step_direction = b.div(grad, b.adds(b.sqrt(v), eps));
                b.muls_(m, momentum);
                b.add_(m, step_direction);
                b.sub_(p->data, b.muls(m, lr));
                continue;
            }
            v_.at(key) = b.add(b.muls(v_.at(key), alpha), b.muls(b.square(grad), 1.0 - alpha));
            A step_direction = b.div(grad, b.adds(b.sqrt(v_.at(key)), eps));
            m_.at(key) = b.add(b.muls(m_.at(key), momentum), step_direction);
            A& w = p->data;
            w = b.sub(w, b.muls(m_.at(key), lr));
        }
    }
    std::vector<std::pair<std::string, A>> state_tensors() const override {
        std::vector<std::pair<std::string, A>> out;
        Optimizer<A>::dump(out, "v/", v_);
        Optimizer<A>::dump(out, "m/", m_);
        return out;
    }
    void load_state(const std::map<std::string, A>& tensors, const std::map<std::string, double>&) override {
        Optimizer<A>::restore(v_, "v/", tensors);
        Optimizer<A>::restore(m_, "m/", tensors);
    }
private:
    std::map<std::string, A> v_, m_;
};

inline const AutoRegisterOptimizer<RMSprop> auto_register_optimizer_rmsprop{};

}  // namespace logds::AGREE
