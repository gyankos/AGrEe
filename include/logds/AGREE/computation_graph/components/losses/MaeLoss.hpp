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

    static A apply([[maybe_unused]] const A& pred, [[maybe_unused]] const A* target, [[maybe_unused]] const LossParams& P, const Backend<A>& b) {
        return b.divs(b.sub(b.gt(pred, *target), b.gt(*target, pred)), static_cast<double>(b.size(pred)));  // sign, 0 at equality
    }
};

inline const AutoRegisterLoss<MaeLoss> auto_register_loss_mae{};

}  // namespace logds::AGREE
