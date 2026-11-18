// KlDivergenceLogitsLoss.hpp - loss "kl_divergence_logits" (generic_kl_divergence_logits_backward).
#pragma once
#include "logds/AGREE/computation_graph/components/losses/loss_function.hpp"

namespace logds::AGREE {

/**
 * Gradient of KL(softmax(target) || softmax(pred)) w.r.t. the predicted logits: softmax(pred) - softmax(target).
 * DISCREPANCY[P5] (applied): unlike the other losses Python did not divide by the batch size, so it was the *sum* over
 * rows rather than the mean (and its scale grew with the batch). It is now divided by the number of rows
 * (size / classes), consistent with cross_entropy. For a batch of B rows the gradient is B times smaller than before.
 */
template <class A>
class KlDivergenceLogitsLoss final : public LossCRTP<KlDivergenceLogitsLoss<A>, A> {
public:
    static constexpr std::string_view kName = "kl_divergence_logits";
    static constexpr bool kNeedsTarget = true;
    static inline const LossParams kDefaults{};
    using LossCRTP<KlDivergenceLogitsLoss<A>, A>::LossCRTP;

    static A apply([[maybe_unused]] const A& pred, [[maybe_unused]] const A* target, [[maybe_unused]] const LossParams& P, const Backend<A>& b) {
        auto safe_softmax = [&](const A& logits) {
            A e_x = b.exp(b.sub(logits, b.max(logits, -1, true)));
            return b.div(e_x, b.sum(e_x, -1, true));
        };
        return b.divs(b.sub(safe_softmax(pred), safe_softmax(*target)), static_cast<double>(b.size(pred) / static_cast<std::size_t>(b.shape(pred).back())));
    }
};

inline const AutoRegisterLoss<KlDivergenceLogitsLoss> auto_register_loss_kl_divergence_logits{};

}  // namespace logds::AGREE
