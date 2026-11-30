// plan_exits.hpp - P5: the special exits of the engine and the plan policy that stands for each. Nothing is registered and no exit is removed: the table is what the harness (tests/test_plan_phases.cpp) compares
// against. An exit is CLOSED (a set of alternatives): an enum, never a string; its text is made only by magic_enum when something is dumped.
#pragma once
#include <magic_enum/magic_enum.hpp>
#include "logds/AGREE/computation_graph/components/nodes/ForeSum/routes/plan_general.hpp"

namespace logds::AGREE::coo::routes::plan {

enum class Exit : std::uint8_t { LegacyEngine, DensifyThenNdVec, DenseFusedStar, DenseChain3, TapeFallback, PlannerDenseMp, PlannerChainRoute, NdVecEinsum };

struct ExitPlan {
    bool has_plan;        // false: the exit is a sparse-join / library route that is not a dense-program step (it stays a route)
    Policy policy;        // the policy of the generalised fallback that stands for it
    bool bit_identical;   // the plan runs the SAME kernels in the SAME order (equal bits); otherwise equal within 16 eps scaled by the magnitude
    bool default_on;      // the exit is enabled in the current engine (DenseChain3 is disabled by default)
};
constexpr ExitPlan exit_plan(Exit e) {
    switch (e) {
        case Exit::LegacyEngine:       return {false, Policy::TapeGreedy, false, true};
        case Exit::DensifyThenNdVec:   return {true, Policy::DenseSelinger, false, true};
        case Exit::DenseFusedStar:     return {true, Policy::FusedStar, true, true};
        case Exit::DenseChain3:        return {true, Policy::CostLeftFold, false, false};
        case Exit::TapeFallback:       return {true, Policy::TapeGreedy, true, true};
        case Exit::PlannerDenseMp:     return {true, Policy::CostSelinger, false, true};
        case Exit::PlannerChainRoute:  return {true, Policy::CostLeftFold, false, true};
        case Exit::NdVecEinsum:        return {true, Policy::DenseSelinger, false, true};
    }
    return {false, Policy::TapeGreedy, false, false};
}

// one cached algorithm per policy: the plan an exit would be replaced by
template <Policy P> struct OnePolicyDecompose {
    static bool decompose(const Ctx& c, Program& p) {
        const CostEnv& env = ProgramEnv::get(); p.clear();
        bool ok = false;
        if constexpr (P == Policy::TapeGreedy) ok = ProgramDecompose<GreedyOrder, TapeRule>::build(c, p, env);
        else if constexpr (P == Policy::DenseSelinger) ok = ProgramDecompose<SelingerOrder, GemmRule>::build(c, p, env);
        else if constexpr (P == Policy::CostSelinger) ok = ProgramDecompose<SelingerOrder, CostRule>::build(c, p, env);
        else if constexpr (P == Policy::CostGreedy) ok = ProgramDecompose<GreedyOrder, CostRule>::build(c, p, env);
        else if constexpr (P == Policy::CostLeftFold) ok = ProgramDecompose<LeftFoldOrder, CostRule>::build(c, p, env);
        else if constexpr (P == Policy::FusedStar) ok = StarDecompose::decompose(c, p);
        if (ok) p.pay.policy = static_cast<std::uint8_t>(P);
        return ok;
    }
};
template <Policy P> struct PolicyTraits : GeneralPlanTraits { static constexpr std::string_view name = "plan.policy"; };
template <Policy P> using PolicyPlan = PlannedCached<PolicyTraits<P>, OnePolicyDecompose<P>, FirstFitOrder, ProgKernels, DenseEmit, Program, 16 + static_cast<std::uint32_t>(P)>;

// run the plan that stands for `e`; false when the exit has no plan or the plan declines the query
inline bool run_exit_plan(Exit e, const Equation& E, const std::vector<Arg>& a, Output& o) {
    const ExitPlan x = exit_plan(e);
    if (!x.has_plan) return false;
    if (e == Exit::TapeFallback) return TapePlan::run(E, a, o);   // the tape translated step by step (P1): bit-identical to tape::run
    switch (x.policy) {
        case Policy::TapeGreedy: return PolicyPlan<Policy::TapeGreedy>::run(E, a, o);
        case Policy::DenseSelinger: return PolicyPlan<Policy::DenseSelinger>::run(E, a, o);
        case Policy::CostSelinger: return PolicyPlan<Policy::CostSelinger>::run(E, a, o);
        case Policy::CostGreedy: return PolicyPlan<Policy::CostGreedy>::run(E, a, o);
        case Policy::CostLeftFold: return PolicyPlan<Policy::CostLeftFold>::run(E, a, o);
        case Policy::FusedStar: return StarPlan::run(E, a, o);
        case Policy::kCount: break;
    }
    return false;
}

}  // namespace logds::AGREE::coo::routes::plan
