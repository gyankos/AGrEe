// plan_general.hpp - P3 / P4 and the GENERALISED FALLBACK. Nothing is registered; no route and no decision changes.
//
// P3: `DenseProgramPlan` = ProgramDecompose<SelingerOrder, GemmRule>: the dense program of NdVec::einsum (pairwise contractions through batched GEMM, the order of a DP over operand subsets, transposes only where the
//     label order differs), as plan steps. NdVec::einsum is not bit-comparable (its GEMM calls and its summation order differ in details), so the checks are against the reference with a tolerance.
// P4: the strategies of the planner are policies of the Decompose stage (plan_program.hpp): Order = Greedy | LeftFold | Selinger, Rule = Tape | Gemm | Cost. `GeneralDecompose` builds one program per policy
//     (plus the fused star when it applies), prices each with the generic cost (ProgramCost over HwFeatures + CostCoeffs) and keeps the cheapest. The result is cached per signature.
// Generalised fallback: ANY einsum (up to 8 operands, no repeated output label, dense or twinned operands) has a plan: a query outside the five experiment classes is not an exit of the engine, it is one more
//     signature of this cache.
#pragma once
#include "logds/AGREE/computation_graph/components/nodes/ForeSum/routes/plan_star.hpp"
#include "logds/AGREE/computation_graph/components/nodes/ForeSum/routes/plan_tape.hpp"

namespace logds::AGREE::coo::routes::plan {

enum class Policy : std::uint8_t { TapeGreedy, DenseSelinger, CostSelinger, CostGreedy, CostLeftFold, FusedStar, kCount };

using TapeGreedyDecompose = ProgramDecompose<GreedyOrder, TapeRule>;
using DenseSelingerDecompose = ProgramDecompose<SelingerOrder, GemmRule>;

struct GeneralDecompose {
    static bool decompose(const Ctx& c, Program& p) {
        const CostEnv& env = ProgramEnv::get();
        thread_local Program q; double best = std::numeric_limits<double>::infinity(); bool found = false;
        auto consider = [&](bool ok, Policy pol) {
            if (!ok) return;
            const double cost = ProgramCost::of(q, c, env);
            if (!found || cost < best) { best = cost; found = true; p = q; p.pay.policy = static_cast<std::uint8_t>(pol); }
        };
        q.clear(); consider(ProgramDecompose<GreedyOrder, TapeRule>::build(c, q, env), Policy::TapeGreedy);
        q.clear(); consider(ProgramDecompose<SelingerOrder, GemmRule>::build(c, q, env), Policy::DenseSelinger);
        q.clear(); consider(ProgramDecompose<SelingerOrder, CostRule>::build(c, q, env), Policy::CostSelinger);
        q.clear(); consider(ProgramDecompose<GreedyOrder, CostRule>::build(c, q, env), Policy::CostGreedy);
        q.clear(); consider(ProgramDecompose<LeftFoldOrder, CostRule>::build(c, q, env), Policy::CostLeftFold);
        q.clear(); consider(StarDecompose::decompose(c, q), Policy::FusedStar);
        return found;
    }
};
struct GeneralPlanTraits {
    static constexpr std::string_view name = "plan.general", family = "plan", backward_of = "", summary = "generalised fallback: every policy of the dense program (and the fused star) priced by the generic cost, the cheapest kept per signature", inputs = "any einsum without a repeated output label; dense operands (a sparse one through its twin); up to 8 operands";
    static constexpr Phase phase = Phase::Any;
    static constexpr Witness witness = Witness{"ij,jk->ik", "D:3x4 D:4x2", false};
    static constexpr Format native = Format::Dense;
    static constexpr bool automatic = false, parallel = false, exploits_pattern = false;
    static constexpr std::array library = {Term{"1"}, Term{"flops"}};
    static constexpr std::array cold = {Term{"1", 1e3}};
    static constexpr std::array sources = {Source{SourceKind::Own, "own: generalised fallback over the plan policies"}};
    static constexpr Complexity complexity = {"O(product of all label extents) per pairwise step", "O(largest intermediate)"};
};
using GeneralPlan = PlannedCached<GeneralPlanTraits, GeneralDecompose, FirstFitOrder, ProgKernels, DenseEmit, Program, 3>;
static_assert(Algorithm<GeneralPlan>);

// P3 and P4 instances as algorithms (one policy each, cached)
struct DenseProgramTraits : GeneralPlanTraits { static constexpr std::string_view name = "plan.dense_program", summary = "the dense program of NdVec::einsum as a plan: Selinger order, batched GEMM"; };
using DenseProgramPlan = PlannedCached<DenseProgramTraits, DenseSelingerDecompose, FirstFitOrder, ProgKernels, DenseEmit, Program, 4>;
struct TapeGreedyTraits : GeneralPlanTraits { static constexpr std::string_view name = "plan.tape_greedy", summary = "the tape's planner as policies: greedy pair order, the tape's tile rule"; };
using TapeGreedyPlan = PlannedCached<TapeGreedyTraits, TapeGreedyDecompose, FirstFitOrder, ProgKernels, DenseEmit, Program, 5>;
static_assert(Algorithm<DenseProgramPlan> && Algorithm<TapeGreedyPlan>);

}  // namespace logds::AGREE::coo::routes::plan
