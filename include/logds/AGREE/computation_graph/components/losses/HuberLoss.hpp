// HuberLoss.hpp - loss "huber" (huber_loss_backward).
#pragma once
#include "logds/AGREE/computation_graph/components/losses/loss_function.hpp"

namespace logds::AGREE {

/**
 * Smooth-L1 / Huber gradient: error where |error| <= delta, otherwise delta * sign(error); divided by N.
 */
template <class A>
class HuberLoss final : public LossCRTP<HuberLoss<A>, A> {
public:
    static constexpr std::string_view kName = "huber";
    static constexpr bool kNeedsTarget = true;
    static inline const LossParams kDefaults{
        {"delta", 1.0},
    };
    using LossCRTP<HuberLoss<A>, A>::LossCRTP;

    static constexpr loss_coo::LossInput kInput = loss_coo::LossInput::Coo;   // g(0, 0) = 0
    static std::shared_ptr<coo::Coo> apply_coo(const coo::Coo& pred, const coo::Coo* target, const LossParams& P) {
        const float delta = static_cast<float>(P.get_double("delta", 1.0)), n = static_cast<float>(pred.numel());
        return loss_coo::union_map(pred, *target, [delta, n](float p, float t) {
            // exactly the dense expression, including NaN: the backend defines ges(x, s) = !(x < s) and les(x, s) = !(x > s), so a NaN error is "non-negative" and "within delta" (it propagates)
            const float e = p - t, ae = !(e < 0.f) ? e : -e;
            return (!(ae > delta) ? e : delta * (!(e < 0.f) ? 1.f : -1.f)) / n;
        });
    }
    static A apply([[maybe_unused]] const A& pred, [[maybe_unused]] const A* target, [[maybe_unused]] const LossParams& P, const Backend<A>& b) {
        const double delta = P.get_double("delta", 1.0);
        A error = b.sub(pred, *target);
        A abs_error = b.where(b.ges(error, 0.0), error, b.neg(error));
        A grad = b.where(b.les(abs_error, delta), error, b.muls(b.sign_pm(error), delta));
        return b.divs(grad, static_cast<double>(b.size(pred)));
    }
};

inline const AutoRegisterLoss<HuberLoss> auto_register_loss_huber{};

}  // namespace logds::AGREE
