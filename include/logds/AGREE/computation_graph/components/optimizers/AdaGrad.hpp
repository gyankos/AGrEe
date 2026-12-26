// AdaGrad.hpp - optimiser "AdaGrad".
#pragma once
#include "logds/AGREE/computation_graph/components/optimizers/optimizer.hpp"

namespace logds::AGREE {

/**
 * AdaGrad: per-parameter learning rate lr / (sqrt(sum of squared gradients) + eps), with decoupled weight decay.
 */
template <class A>
class AdaGrad final : public OptimizerCRTP<AdaGrad<A>, A> {
public:
    static constexpr std::string_view kName = "AdaGrad";
    static inline const OptimizerParams kDefaults{.lr = 0.01, .weight_decay = 0.01, .eps = 1e-8};
    using Base = OptimizerCRTP<AdaGrad<A>, A>;
    using Base::Base;

    void update() override {
        this->dense_grads();
        auto& b = *this->b_;
        [[maybe_unused]] const double lr = this->lr(), wd = this->weight_decay();
        const double eps = *this->hp_.eps;
        for (auto& p : this->params_) {
            if (!p->has_grad()) continue;
            const A& g = p->grad;
            const auto& key = p->name;
            if (!sum_squares_.contains(key)) sum_squares_.emplace(key, b.zeros_like(g));
            A& w = p->data;
            if (b.inplace()) {  // JIT in-place mode: accumulator and weights updated in their own buffers, same arithmetic order
                b.add_(sum_squares_.at(key), b.square(g));
                A adaptive_lr = b.rdivs(lr, b.adds(b.sqrt(sum_squares_.at(key)), eps));
                b.sub_(w, b.muls(w, lr * wd));
                b.sub_(w, b.mul(std::move(adaptive_lr), g));
                continue;
            }
            sum_squares_.at(key) = b.add(sum_squares_.at(key), b.square(g));
            A adaptive_lr = b.rdivs(lr, b.adds(b.sqrt(sum_squares_.at(key)), eps));
            w = b.sub(w, b.muls(w, lr * wd));
            w = b.sub(w, b.mul(adaptive_lr, g));
        }
    }
    std::vector<std::pair<std::string, A>> state_tensors() const override {
        std::vector<std::pair<std::string, A>> out;
        Optimizer<A>::dump(out, "sum_squares/", sum_squares_);
        return out;
    }
    void load_state(const std::map<std::string, A>& tensors, const std::map<std::string, double>&) override {
        Optimizer<A>::restore(sum_squares_, "sum_squares/", tensors);
    }
private:
    std::map<std::string, A> sum_squares_;
};

inline const AutoRegisterOptimizer<AdaGrad> auto_register_optimizer_adagrad{};

}  // namespace logds::AGREE
