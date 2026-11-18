// FuzzyHingeLoss.hpp - loss "fuzzy_hinge" (fuzzy_hinge_loss_backward).
#pragma once
#include "logds/AGREE/computation_graph/components/losses/loss_function.hpp"

namespace logds::AGREE {

/**
 * Logic hinge loss on the margin of violation: constant gradient -1/N on every cell below `margin_threshold`
 * (0 elsewhere). NO target needed.
 */
template <class A>
class FuzzyHingeLoss final : public LossCRTP<FuzzyHingeLoss<A>, A> {
public:
    static constexpr std::string_view kName = "fuzzy_hinge";
    static constexpr bool kNeedsTarget = false;
    static inline const LossParams kDefaults{
        {"margin_threshold", 0.90},
    };
    using LossCRTP<FuzzyHingeLoss<A>, A>::LossCRTP;

    static A apply([[maybe_unused]] const A& pred, [[maybe_unused]] const A* target, [[maybe_unused]] const LossParams& P, const Backend<A>& b) {
        const double thr = P.get_double("margin_threshold", 0.90);
        A violation = b.where(b.lts(pred, thr), 1.0, 0.0);
        return b.divs(b.neg(violation), static_cast<double>(b.size(pred)));
    }
};

inline const AutoRegisterLoss<FuzzyHingeLoss> auto_register_loss_fuzzy_hinge{};

}  // namespace logds::AGREE
