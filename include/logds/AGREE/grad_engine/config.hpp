// config.hpp - umbrella for the YAML layer + run_from_config<B>, wired with the IoC container.
#pragma once
#include "logds/AGREE/grad_engine/trainer.hpp"

namespace logds::AGREE {

template <class B>
std::map<std::string, typename B::tensor_type> run_from_config(std::shared_ptr<ModelConfig> cfg, std::ostream& os = std::cout, typename Trainer<typename B::tensor_type>::StepHook on_step = nullptr, std::function<bool()> should_stop = nullptr, typename Trainer<typename B::tensor_type>::SparseOutputs* sparse_outputs = nullptr) {
    using A = typename B::tensor_type;
    if (!cfg->training.train) { cfg = std::make_shared<ModelConfig>(*cfg); drop_unavailable(*cfg); }
    auto non_owning = []<class T>(T& ref) { return std::shared_ptr<T>(&ref, [](T*) {}); };
    ioc::Container c;
    c.instance<ModelConfig>(cfg);
    c.singleton<Backend<A>>(std::function<std::shared_ptr<Backend<A>>(ioc::Container&)>([](ioc::Container&) { return std::make_shared<B>(); }));
    c.instance<OpRegistry<A>>(non_owning(OpRegistry<A>::instance()));
    c.instance<OptimizerRegistry<A>>(non_owning(OptimizerRegistry<A>::instance()));
    c.instance<LossRegistry<A>>(non_owning(LossRegistry<A>::instance()));
    c.singleton<TapeBuilder<A>>();
    c.singleton<GraphLoader<A>>();
    c.singleton<Trainer<A>>();
    auto trainer = c.resolve<Trainer<A>>();
    if (on_step) trainer->set_on_step(std::move(on_step));
    if (should_stop) trainer->set_should_stop(std::move(should_stop));
    trainer->set_sparse_outputs(sparse_outputs);
    return trainer->run(os);
}

}  // namespace logds::AGREE
