// FocalLoss.hpp - loss "focal" (focal_loss_backward).
#pragma once
#include "logds/AGREE/computation_graph/components/losses/loss_function.hpp"

namespace logds::AGREE {

/**
 * Focal loss gradient for imbalanced data; `target` is a 0/1 label tensor and `pred` are probabilities.
 *   FL = -alpha (1-p)^gamma log p   (label 1)        FL = -(1-alpha) p^gamma log(1-p)   (label 0)
 * KEPT: p is clipped to [1e-6, 1-1e-6] (anti-NaN / anti-infinity).
 * DISCREPANCY[D-L1]: the Python derivative is not the derivative of that loss. It writes
 *     label 1: -alpha (1-p)^gamma (1/p - gamma log p)
 *     label 0:  (1-alpha) p^gamma (1/(1-p) + gamma log(1-p))
 * while differentiating FL gives
 *     label 1: -alpha (1-p)^gamma (1/p - gamma log p / (1-p))
 *     label 0:  (1-alpha) p^gamma (1/(1-p) - gamma log(1-p) / p)
 * i.e. the gamma*log term is missing a 1/(1-p) (resp. 1/p) factor and, for label 0, has the wrong sign. The corrected
 * form is implemented. With gamma = 0 both versions coincide (plain weighted BCE); the difference grows with gamma.
 */
template <class A>
class FocalLoss final : public LossCRTP<FocalLoss<A>, A> {
public:
    static constexpr std::string_view kName = "focal";
    static constexpr bool kNeedsTarget = true;
    static inline const LossParams kDefaults{
        {"gamma", 2.0},
        {"alpha", 0.25},
    };
    using LossCRTP<FocalLoss<A>, A>::LossCRTP;

    static A apply([[maybe_unused]] const A& pred, [[maybe_unused]] const A* target, [[maybe_unused]] const LossParams& P, const Backend<A>& b) {
        const double gamma = P.get_double("gamma", 2.0), alpha = P.get_double("alpha", 0.25);
        A p = b.clip(pred, 1e-6, 1.0 - 1e-6);
        A mask_true = *target;
        A mask_false = b.rsubs(1.0, *target);
        auto pow_g = [&](const A& v) {  // v^gamma for v > 0
            return b.exp(b.muls(b.log(v), gamma));
        };
        A one_m_p = b.rsubs(1.0, p);
        A log_p = b.log(p), log_1mp = b.log(one_m_p);
        A bracket_true = b.sub(b.rdivs(1.0, p), b.muls(b.div(log_p, one_m_p), gamma));            // 1/p - gamma log p / (1-p)
        A bracket_false = b.sub(b.rdivs(1.0, one_m_p), b.muls(b.div(log_1mp, p), gamma));         // 1/(1-p) - gamma log(1-p) / p
        A grad_true = b.mul(b.muls(b.mul(pow_g(one_m_p), bracket_true), -alpha), mask_true);
        A grad_false = b.mul(b.muls(b.mul(pow_g(p), bracket_false), 1.0 - alpha), mask_false);
        return b.divs(b.add(grad_true, grad_false), static_cast<double>(b.size(pred)));
    }
};

inline const AutoRegisterLoss<FocalLoss> auto_register_loss_focal{};

}  // namespace logds::AGREE
