// mock_learner.hpp - a MOCK LEARNER for the route registry: a configuration (the text format of save_models / load_models_text, "logds-models v1") that makes the routes a predicate selects the
// cheapest ones, in the forward pass, the backward pass or both, so a test can force WHICH route (and therefore which delivered layout) the auto einsum picks, deterministically, without
// depending on what the cost model or the feedback has learned so far. The real learners (route models, student, experts, gateway) all end up in the same ranking; the mock replaces the
// ranking's inputs, not the dispatcher, so everything downstream (delivery, resident operands, Coo gradients) runs exactly as in production.
//   * the config is plain text (config()), loaded with load_models_text at construction: the same path a configuration file takes;
//   * the engine's own gates that sit in front of the registry (the learned gate, the hand-set density / cost gate, the pre-decision memo, the per-node replay) are opened, exactly as the benchmarks'
//     "--open-gate" does, so the registry is consulted for every query and its ranking is what decides;
//   * the previous models, delivery models, ranges, eligibility flags, parameters, engine parameters and the cold flag are restored at destruction (RAII): tests do not leak into each other.
#pragma once
#include <functional>
#include <map>
#include <iomanip>
#include <sstream>
#include <string>
#include <vector>
#include "logds/AGREE/computation_graph/components/nodes/ForeSum/einsum_engine.hpp"
#include "logds/AGREE/computation_graph/components/nodes/ForeSum/routes/routes.hpp"

namespace logds::AGREE::testing {
namespace rt = logds::AGREE::coo::routes;

class MockLearner {
public:
    enum class Phase { Forward, Backward, Both };
    using Select = std::function<bool(const rt::Route&)>;

    MockLearner(Select prefer, Phase phase) { init(std::move(prefer), nullptr, phase, false); }
    // forward and backward forced independently (ONE configuration: two mocks would overwrite each other's models): every automatic route is priced
    // tiny where its predicate holds and huge elsewhere, separately for the forward pass and the backward pass
    MockLearner(Select fwd, Select bwd) { init(std::move(fwd), std::move(bwd), Phase::Both, true); }
    ~MockLearner() {
        for (auto& s : saved_) { s.r->model = s.model; s.r->into = s.into; s.r->range = s.range; s.r->automatic = s.automatic; }
        for (const auto& [k, v] : params_) rt::set_param(k, v);
        rt::set_cold(cold_); rt::clear_feedback();
        einsum_engine_params() = engine_; reset_einsum_engine_stats();
    }
    MockLearner(const MockLearner&) = delete; MockLearner& operator=(const MockLearner&) = delete;

    const std::string& config() const { return config_; }   // the configuration text that was loaded
    std::size_t selected() const { return selected_; }       // routes the predicate selected (0: nothing is forced)
    bool loaded() const { return loaded_; }

    // predicates
    static Select native(rt::Format f) { return [f](const rt::Route& r) { return r.native == f && !r.legacy; }; }
    static Select named(std::string name) { return [n = std::move(name)](const rt::Route& r) { return r.name == n; }; }

private:
    void init(Select prefer, Select bwd_prefer, Phase phase, bool split) {
        rt::ensure_builtin_routes();
        for (rt::Route* r : rt::route_order()) saved_.push_back({r, r->model, r->into, r->range, r->automatic});
        params_ = rt::all_params(); cold_ = rt::cold(); engine_ = einsum_engine_params();
        { auto& P = einsum_engine_params(); P.meta_gate = false; P.gate_ratio = -1; P.spmm_over_gemm = 0; P.min_dense_work_ns = 0; P.memo_revalidate = 0; P.node_memo = 0; }
        reset_einsum_engine_stats();   // forgets the pre-decision memo of earlier tests
        std::ostringstream o; o << std::setprecision(17);
        o << "logds-models v1\n";
        for (rt::Route* r : rt::route_order()) {
            if (!r->automatic) continue;
            if (split) {
                const double f = prefer(*r) ? 1e-9 : 1e9, b = bwd_prefer(*r) ? 1e-9 : 1e9;
                o << "route " << r->name << " cv -1 terms 2\n  term 1 " << f << "\n  term bwd " << (b - f) << "\n";
                if (prefer(*r) || bwd_prefer(*r)) ++selected_;
                continue;
            }
            if (!prefer(*r)) continue;
            // cost in ms: tiny where the route is wanted, huge where it is not (the registry's other routes keep their own models in the phase the mock does not cover)
            switch (phase) {
                case Phase::Forward:  o << "route " << r->name << " cv -1 terms 2\n  term 1 1e-9\n  term bwd 1e9\n"; break;
                case Phase::Backward: o << "route " << r->name << " cv -1 terms 2\n  term 1 1e9\n  term bwd -0.999999999e9\n"; break;
                case Phase::Both:     o << "route " << r->name << " cv -1 terms 1\n  term 1 1e-9\n"; break;
            }
            ++selected_;
        }
        o << "param routes.by_class 0\nparam routes.min_work 0\nparam routes.min_out_cells 0\nparam range.slack 1e9\n";   // no small-query cut-off, no route out of its training range
        config_ = o.str();
        loaded_ = rt::load_models_text(config_);
        rt::set_param("routes.min_dflops", 0);   // a machine constant: a configuration file never overrides it, so it is set here
        for (rt::Route* r : rt::route_order()) r->into.clear();    // delivery models of the pairs would replace the cheap model (delivery_ms)
        rt::set_cold(true); rt::clear_feedback();                  // no measured time overrides the mock
    }
    struct Saved { rt::Route* r; rt::Model model; std::map<rt::Format, rt::Model> into; std::vector<rt::Route::Range> range; bool automatic; };
    std::vector<Saved> saved_; std::map<std::string, double> params_; EinsumEngineParams engine_; bool cold_ = false, loaded_ = false; std::size_t selected_ = 0; std::string config_;
};
}  // namespace logds::AGREE::testing
