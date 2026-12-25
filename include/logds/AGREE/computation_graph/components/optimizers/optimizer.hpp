// optimizer.hpp - Optimizer<A> base class, CRTP helper, registry and auto-registrar.
//
// DISCREPANCY[D-O1]: in Python only AdamW / SGDMomentum / AdaGrad / GradMax derive from `Optimizer`;
// RMSprop, Lion and NeuroSymbolicLion are stand-alone classes that duplicate the norm computation and
// the clipping, skip the `requires_grad` filter, and do not expose get_total_grad_norm / clip_grad_norm.
// All seven now share this base (the arithmetic of each update rule is unchanged). Two harmless
// differences: the three stand-alone classes accumulated the squared norm in a Python double whereas
// the base uses float32 (differences ~1e-7 relative), and clipping now rescales p.grad in place for all.
#pragma once
#include <array>
#include <format>

#include "logds/AGREE/computation_graph/operands/backends.hpp"
#include "logds/AGREE/utilities/params.hpp"
#include "logds/AGREE/utilities/catalog.hpp"
#include "logds/AGREE/design_patterns/registry.hpp"
#include "logds/AGREE/computation_graph/operands/tensor.hpp"

namespace logds::AGREE {

template <class A>
class Optimizer {
public:
    using TensorPtr = std::shared_ptr<Tensor<A>>;
    using BackendPtr = std::shared_ptr<const Backend<A>>;

    Optimizer(const std::vector<TensorPtr>& parameters, BackendPtr backend, OptimizerParams hp) : b_(std::move(backend)), hp_(std::move(hp)) {
        for (auto& p : parameters)
            if (p->requires_grad) params_.push_back(p);
    }
    virtual ~Optimizer() = default;

    virtual std::string_view type_name() const = 0;
    virtual double default_max_norm() const { return 0.5; }
    virtual void step() = 0;
    // checkpoint support: optimiser slots are keyed by tensor *name* (Python keyed them by id(), which is not persistable)
    virtual std::vector<std::pair<std::string, A>> state_tensors() const { return {}; }
    virtual std::map<std::string, double> state_scalars() const { return {}; }
    virtual void load_state(const std::map<std::string, A>&, const std::map<std::string, double>&) {}

    const std::vector<TensorPtr>& parameters() const { return params_; }   // the tensors this optimizer updates
    const OptimizerParams& effective_params() const { return hp_; }  // user values merged with defaults

    // a sparse parameter's gradient may still be compact (Tensor::cg, set_keep_compact_grads): build the dense one before anybody reads `grad`
    void dense_grads() const { for (auto& p : params_) p->materialize_compact(*b_); }
    double get_total_grad_norm() const {
        dense_grads();
        bool any = false;
        float total = 0.f;  // float accumulation, as in the float32 NumPy original
        for (auto& p : params_)
            if (p->has_grad()) {
                any = true;
                total += static_cast<float>(b_->sum_all(b_->square(p->grad)));
            }
        return any ? static_cast<double>(std::sqrt(total)) : 0.0;
    }
    // KEPT (stabiliser): global L2 clipping. Returns the norm *before* clipping.
    double clip_grad_norm(double max_norm = 1.0) {
        dense_grads();
        const double total_norm = get_total_grad_norm();
        if (total_norm > max_norm) {
            const double clip_coef = max_norm / (total_norm + 1e-6);
            for (auto& p : params_)
                if (p->has_grad()) p->set_grad(b_->muls(p->grad, clip_coef));
        }
        return total_norm;
    }
    // Python: clip_grad_and_step(max_norm=0.5)   (NeuroSymbolicLion: 0.25 - see default_max_norm())
    double clip_grad_and_step(std::optional<double> max_norm = std::nullopt) {
        const double raw_norm = get_total_grad_norm();
        clip_grad_norm(max_norm.value_or(default_max_norm()));
        step();
        return raw_norm;
    }

protected:
    double lr() const { return *hp_.lr; }
    double weight_decay() const { return hp_.weight_decay.value_or(0.0); }

    template <class Map>
    static void restore(Map& dst, std::string_view prefix, const std::map<std::string, A>& src) {
        for (auto& [k, v] : src)
            if (k.size() > prefix.size() && std::string_view(k).substr(0, prefix.size()) == prefix) dst.insert_or_assign(k.substr(prefix.size()), v);
    }
    template <class Map>
    static void dump(std::vector<std::pair<std::string, A>>& out, std::string_view prefix, const Map& m) {
        for (auto& [k, v] : m) out.emplace_back(std::string(prefix) + k, v);
    }

    std::vector<TensorPtr> params_;
    BackendPtr b_;
    OptimizerParams hp_;
};

// CRTP: Derived supplies kName, kDefaults (an OptimizerParams listing the accepted names with their
// defaults) and optionally kDefaultMaxNorm.
template <class Derived, class A>
class OptimizerCRTP : public Optimizer<A> {
public:
    OptimizerCRTP(const std::vector<typename Optimizer<A>::TensorPtr>& ps, typename Optimizer<A>::BackendPtr b, const OptimizerParams& user)
        : Optimizer<A>(ps, std::move(b), resolve(user)) {}
    std::string_view type_name() const final { return Derived::kName; }
    double default_max_norm() const final {
        if constexpr (requires { Derived::kDefaultMaxNorm; }) return Derived::kDefaultMaxNorm;
        else return 0.5;
    }

private:
    // Unknown names raise (Python TypeError); user values override the defaults.
    static OptimizerParams resolve(const OptimizerParams& user) {
        std::vector<std::string_view> accepted;
        for (auto& [n, slot] : Derived::kDefaults.named())
            if (*slot) accepted.push_back(n);
        require_only(user, accepted, Derived::kName);
        OptimizerParams merged = Derived::kDefaults;
        auto dst = merged.named();
        auto src = user.named();
        for (std::size_t i = 0; i < dst.size(); ++i)
            if (*src[i].second) *dst[i].second = **src[i].second;
        return merged;
    }
};

template <class A>
using OptimizerRegistry = Factory<Optimizer<A>, std::string, std::vector<std::shared_ptr<Tensor<A>>>, std::shared_ptr<const Backend<A>>, const OptimizerParams&>;

template <template <class> class Opt>
struct AutoRegisterOptimizer {
    AutoRegisterOptimizer() {
        for_each_tensor_type([]<class A>() { Catalog::instance().add_optimizer<Opt<A>>(); });
        for_each_tensor_type([]<class A>() {
            OptimizerRegistry<A>::instance().add(
                std::string(Opt<A>::kName),
                [](std::vector<std::shared_ptr<Tensor<A>>> ps, std::shared_ptr<const Backend<A>> b, const OptimizerParams& p) -> std::unique_ptr<Optimizer<A>> {
                    return std::make_unique<Opt<A>>(ps, std::move(b), p);
                });
        });
    }
};

}  // namespace logds::AGREE
