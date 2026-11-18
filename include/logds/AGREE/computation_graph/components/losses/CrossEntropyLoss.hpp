// CrossEntropyLoss.hpp - loss "cross_entropy" (stable_cross_entropy_loss_backward).
#pragma once
#include "logds/AGREE/computation_graph/components/losses/loss_function.hpp"

namespace logds::AGREE {

/**
 * Stable softmax cross-entropy gradient from logits and a one-hot target: (softmax(pred) - target) / N.
 * KEPT: the max-shift and the 1e-12 in the denominator (anti-overflow / anti-NaN).
 * DISCREPANCY[P4] (applied): Python divided by `pred.size` (batch * classes), scaling the gradient down by the number of
 * classes compared with the usual batch mean. It is now divided by the batch size (number of rows = size / classes).
 * Every gradient is `num_classes` times larger than before, so the clipping thresholds act sooner.
 */
template <class A>
class CrossEntropyLoss final : public LossCRTP<CrossEntropyLoss<A>, A> {
public:
    static constexpr std::string_view kName = "cross_entropy";
    static constexpr bool kNeedsTarget = true;
    static inline const LossParams kDefaults{};
    using LossCRTP<CrossEntropyLoss<A>, A>::LossCRTP;

    static A apply([[maybe_unused]] const A& pred, [[maybe_unused]] const A* target, [[maybe_unused]] const LossParams& P, const Backend<A>& b) {
        A max_logits = b.max(pred, -1, true);
        A exp_logits = b.exp(b.sub(pred, max_logits));
        A softmax = b.div(exp_logits, b.adds(b.sum(exp_logits, -1, true), 1e-12));
        return b.divs(b.sub(softmax, *target), static_cast<double>(b.size(pred) / static_cast<std::size_t>(b.shape(pred).back())));
    }
};

inline const AutoRegisterLoss<CrossEntropyLoss> auto_register_loss_cross_entropy{};

}  // namespace logds::AGREE
