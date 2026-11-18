// SemanticConsistencyLoss.hpp - loss "semantic_consistency" (semantic_consistency_loss_backward).
#pragma once
#include "logds/AGREE/computation_graph/components/losses/loss_function.hpp"

namespace logds::AGREE {

/**
 * Semantic loss -log(clause) for the formal consistency of logic formulas; NO target needed (it only measures how far
 * the clause output is from being satisfied). Gradient -1 / clip(clause, eps, 1) / N.
 * KEPT: the clip at eps bounds the gradient by 1/eps (anti-explosion).
 */
template <class A>
class SemanticConsistencyLoss final : public LossCRTP<SemanticConsistencyLoss<A>, A> {
public:
    static constexpr std::string_view kName = "semantic_consistency";
    static constexpr bool kNeedsTarget = false;
    static inline const LossParams kDefaults{
        {"eps", 1e-5},
    };
    using LossCRTP<SemanticConsistencyLoss<A>, A>::LossCRTP;

    static A apply([[maybe_unused]] const A& pred, [[maybe_unused]] const A* target, [[maybe_unused]] const LossParams& P, const Backend<A>& b) {
        const double eps = P.get_double("eps", 1e-5);
        A safe = b.clip(pred, eps, 1.0);
        return b.divs(b.rdivs(-1.0, safe), static_cast<double>(b.size(pred)));
    }
};

inline const AutoRegisterLoss<SemanticConsistencyLoss> auto_register_loss_semantic_consistency{};

}  // namespace logds::AGREE
