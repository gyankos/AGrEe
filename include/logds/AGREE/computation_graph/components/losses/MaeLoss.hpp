// MaeLoss.hpp - loss "mae" (generic_mae_loss_backward).
#pragma once
#include "logds/AGREE/computation_graph/components/losses/loss_function.hpp"

namespace logds::AGREE {

/**
 * Mean-absolute-error gradient: sign(pred - target) / N, with N = total number of elements.
 * DISCREPANCY[P3] (applied): Python's `where(pred > target, 1, -1)` returned -1/N at pred == target (the "else"
 * branch) although the sub-gradient of |x| at 0 is 0; a perfectly fitted element kept being pushed. The sign is now
 * sign(pred - target) with sign(0) = 0.
 */
template <class A>
class MaeLoss final : public LossCRTP<MaeLoss<A>, A> {
public:
    static constexpr std::string_view kName = "mae";
    static constexpr bool kNeedsTarget = true;
    static inline const LossParams kDefaults{};
    using LossCRTP<MaeLoss<A>, A>::LossCRTP;

    static constexpr loss_coo::LossInput kInput = loss_coo::LossInput::Coo;   // g(0, 0) = 0: the gradient lives on the union of the prediction's and the target's cells
    static std::shared_ptr<coo::Coo> apply_coo(const coo::Coo& pred, const coo::Coo* target, const LossParams&) {
        const float n = static_cast<float>(pred.numel());
        return loss_coo::union_map(pred, *target, [n](float p, float t) { return (static_cast<float>(p > t) - static_cast<float>(t > p)) / n; });
    }
    static A apply([[maybe_unused]] const A& pred, [[maybe_unused]] const A* target, [[maybe_unused]] const LossParams& P, const Backend<A>& b) {
        return b.divs(b.sub(b.gt(pred, *target), b.gt(*target, pred)), static_cast<double>(b.size(pred)));  // sign, 0 at equality
    }
};

inline const AutoRegisterLoss<MaeLoss> auto_register_loss_mae{};

}  // namespace logds::AGREE
