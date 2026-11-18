// DiceF1Loss.hpp - loss "dice_f1" (dice_f1_loss_backward).
#pragma once
#include "logds/AGREE/computation_graph/components/losses/loss_function.hpp"

namespace logds::AGREE {

/**
 * Differentiable Dice / F1 loss for mini-batches. With I = sum(p t), S = sum(p) + sum(t) and the stabiliser eps in BOTH
 * numerator and denominator:  L = 1 - (2I + eps)/(S + eps).
 * Quotient rule (f/g)' = (f'g - fg')/g^2 with f = 2I + eps (df/dp_i = 2 t_i) and g = S + eps (dg/dp_i = 1):
 *   dL/dp_i = -(2 t_i (S + eps) - (2I + eps)) / (S + eps)^2.
 * DISCREPANCY[P6] (applied): Python's backward (a) ignored eps in the numerator f, (b) used S instead of (S + eps) in
 * the product f'g and (c) divided the whole gradient by N (total element count) although Dice is already a scalar loss
 * over the whole batch. The gradient is now the exact derivative of the loss above (checked by finite differences);
 * it is N times larger than the Python one and differs by O(eps) terms that matter when the probabilities are near 0.
 */
template <class A>
class DiceF1Loss final : public LossCRTP<DiceF1Loss<A>, A> {
public:
    static constexpr std::string_view kName = "dice_f1";
    static constexpr bool kNeedsTarget = true;
    static inline const LossParams kDefaults{
        {"eps", 1e-6},
    };
    using LossCRTP<DiceF1Loss<A>, A>::LossCRTP;

    static A apply([[maybe_unused]] const A& pred, [[maybe_unused]] const A* target, [[maybe_unused]] const LossParams& P, const Backend<A>& b) {
        const double eps = P.get_double("eps", 1e-6);
        const double intersection = b.sum_all(b.mul(pred, *target));
        const double total_space = b.sum_all(pred) + b.sum_all(*target);
        A numerator = b.adds(b.muls(*target, 2.0 * (total_space + eps)), -(2.0 * intersection + eps));
        const double denominator = (total_space + eps) * (total_space + eps);
        return b.divs(b.neg(numerator), denominator);
    }
};

inline const AutoRegisterLoss<DiceF1Loss> auto_register_loss_dice_f1{};

}  // namespace logds::AGREE
