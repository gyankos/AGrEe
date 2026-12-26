// GradMax.hpp - optimiser "GradMax".
#pragma once
#include "logds/AGREE/computation_graph/components/optimizers/optimizer.hpp"

namespace logds::AGREE {

/**
 * GradMax (gradient-maximising growth): weights whose magnitude is below `threshold` ("dormant") receive an extra push of
 * size growth_rate along sign(g), on top of a standard SGD step.
 * DISCREPANCY[P7] (applied, switchable): Python ADDED the push along +sign(g), i.e. up the loss gradient while the
 * standard step subtracts lr*g. The push is now SUBTRACTED (descent-consistent): w -= growth_rate * sign(g) on dormant
 * components. Caveat: a dormant ReLU unit has g == 0 exactly and the sign convention maps 0 to -1, so the push direction
 * for a dead unit is now +growth_rate instead of -growth_rate; whether that revives the unit depends on the sign of the
 * inputs (the dormant-ReLU experiment, with negative inputs, is revived only by the old direction).
 * The parameter `push_sign` selects the direction: +1 = Python behaviour (default: it is the one that revives dormant units), -1 = descent-consistent (P7).
 */
template <class A>
class GradMax final : public OptimizerCRTP<GradMax<A>, A> {
public:
    static constexpr std::string_view kName = "GradMax";
    static inline const OptimizerParams kDefaults{.lr = 0.01, .weight_decay = 0.01, .growth_rate = 0.05, .threshold = 1e-3, .push_sign = 1.0};
    using Base = OptimizerCRTP<GradMax<A>, A>;
    using Base::Base;

    void update() override {
        this->dense_grads();
        auto& b = *this->b_;
        [[maybe_unused]] const double lr = this->lr(), wd = this->weight_decay();
        const double growth_rate = *this->hp_.growth_rate, threshold = *this->hp_.threshold;
        for (auto& p : this->params_) {
            if (!p->has_grad()) continue;
            const A& g = p->grad;
            A& w = p->data;
            if (b.inplace()) b.sub_(w, b.muls(w, lr * wd));                              // 1. decoupled weight decay (in place in JIT mode)
            else w = b.sub(w, b.muls(w, lr * wd));
            A is_dormant = b.where(b.eq(b.clip(w, -threshold, threshold), w), 1.0, 0.0);  // 2. |w| <= threshold
            A growth_direction = b.where(b.gts(g, 0.0), 1.0, -1.0);                      // 3. sign(g) breaks the symmetry
            A growth_update = b.mul(b.muls(growth_direction, growth_rate), is_dormant);  // 4. only on dormant components
            if (b.inplace()) {                                                           // 5. standard step ... plus the push (in place)
                b.sub_(w, b.muls(g, lr));
                b.add_(w, b.muls(growth_update, *this->hp_.push_sign));
                continue;
            }
            w = b.sub(w, b.muls(g, lr));
            w = b.add(w, b.muls(growth_update, *this->hp_.push_sign));                    //    ... plus the GradMax push (P7: push_sign, default +1 = Python)
        }
    }

private:

};

inline const AutoRegisterOptimizer<GradMax> auto_register_optimizer_gradmax{};

}  // namespace logds::AGREE
