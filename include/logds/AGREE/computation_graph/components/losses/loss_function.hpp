// loss_function.hpp - LossFunction<A> interface, the CRTP helper, the registry and the auto-registrar.
// Python's losses are free functions `loss_backward(pred, target, backend, **params)` returning dLoss/dpred.
// Here each one is a small class (one header each) built from a LossParams bag; losses that need no target
// (semantic_consistency, fuzzy_hinge) simply ignore it.
#pragma once
#include <array>
#include <format>

#include "logds/AGREE/computation_graph/operands/backends.hpp"
#include "logds/AGREE/utilities/params.hpp"
#include "logds/AGREE/utilities/catalog.hpp"
#include "logds/AGREE/computation_graph/components/losses/loss_coo.hpp"
#include "logds/AGREE/design_patterns/registry.hpp"

namespace logds::AGREE {

template <class A>
class LossFunction {
public:
    virtual ~LossFunction() = default;
    virtual std::string_view type_name() const = 0;
    virtual bool needs_target() const = 0;
    virtual const LossParams& effective_params() const = 0;
    virtual A backward(const A& pred, const A* target, const Backend<A>& b) const = 0;
    // The declared input format (parsed once, at the edge; Dense unless the loss has a Coo kernel) and that kernel: the gradient as a Coo from a Coo prediction and a Coo target (the target
    // may be empty for a target-free loss). nullptr = not applicable for these operands (the tape then runs backward()).
    virtual loss_coo::LossInput input() const { return loss_coo::LossInput::Dense; }
    virtual std::shared_ptr<coo::Coo> backward_coo(const coo::Coo&, const coo::Coo*) const { return nullptr; }
};

// CRTP: Derived supplies kName, kNeedsTarget, kDefaults and
//   static A apply(const A& pred, const A* target, const LossParams& resolved, const Backend<A>& b)
template <class Derived, class A>
class LossCRTP : public LossFunction<A> {
public:
    explicit LossCRTP(const LossParams& user = {}) : params_(resolve(user)) {}
    std::string_view type_name() const final { return Derived::kName; }
    bool needs_target() const final { return Derived::kNeedsTarget; }
    const LossParams& effective_params() const final { return params_; }
    loss_coo::LossInput input() const final { if constexpr (requires { Derived::kInput; }) return Derived::kInput; else return loss_coo::LossInput::Dense; }
    std::shared_ptr<coo::Coo> backward_coo(const coo::Coo& pred, const coo::Coo* target) const final {
        if constexpr (requires { Derived::apply_coo(pred, target, params_); }) {
            if (Derived::kNeedsTarget && !target) return nullptr;
            return Derived::apply_coo(pred, target, params_);
        } else return nullptr;
    }
    A backward(const A& pred, const A* target, const Backend<A>& b) const final {
        if (Derived::kNeedsTarget && !target)
            throw std::invalid_argument(std::format("La loss '{}' richiede un target", Derived::kName));
        return Derived::apply(pred, target, params_, b);
    }

private:
    static LossParams resolve(const LossParams& user) {
        std::vector<std::string_view> accepted;
        for (auto& [k, _] : Derived::kDefaults.items()) accepted.push_back(k);
        user.require_only(accepted, Derived::kName);
        LossParams merged = Derived::kDefaults;
        for (auto& [k, v] : user.items()) merged.set(k, v);
        return merged;
    }
    LossParams params_;
};

template <class A>
using LossRegistry = Factory<LossFunction<A>, std::string, const LossParams&>;

template <template <class> class L>
struct AutoRegisterLoss {
    AutoRegisterLoss() {
        for_each_tensor_type([]<class A>() { Catalog::instance().add_loss<L<A>>(); });
        for_each_tensor_type([]<class A>() {
            LossRegistry<A>::instance().add(std::string(L<A>::kName), [](const LossParams& p) -> std::unique_ptr<LossFunction<A>> {
                return std::make_unique<L<A>>(p);
            });
        });
    }
};

}  // namespace logds::AGREE
