# Plan phases P1-P5 (separate, not integrated)

Branch `feature/plan-phases`. New files only; nothing is registered, no decision path, flag, route or threshold changed.

| Phase | File | What |
|---|---|---|
| P0 | `routes/plan.hpp` | five stateless stages (Cost, Decompose, Order, Kernels, Emit), fixed-capacity `BasicPlan`, `PlannedAlgorithm` |
| P1 | `plan_tape.hpp` | the einsum tape as a plan (`tape::compile` translated into steps); bit-identical to `tape::run` |
| P2 | `plan_star.hpp` | the fused dense star (StarFused / StarPresum / StarBwd) as a one-step plan; bit-identical |
| P3 | `plan_program.hpp`, `plan_general.hpp` | dense program (Selinger order over operand subsets, TTGT batched GEMM) as plan steps |
| P4 | `plan_program.hpp` | planner strategies as policies: Order = Greedy / LeftFold / Selinger, Rule = Tape / Gemm / Cost |
| cache | `plan_cache.hpp` | 128-bit numeric signature (equation, extents, layouts, options, env version), per-thread direct-mapped cache, declines cached |
| fallback | `plan_general.hpp` | every policy built, priced by `ProgramCost`, cheapest kept per signature: any einsum outside the five classes has a plan |
| cost input | `plan_program.hpp` | `HwFeatures` + `CostCoeffs` (flat array, loadable from hw.py) + `PlanOptions`; the cost is a pure function of operands, einsum and these numbers |
| P5 | `plan_exits.hpp` | `enum class Exit` and the policy standing for each; harness in `tests/test_plan_phases.cpp` |

## Exit -> policy
LegacyEngine: no plan (sparse join / library routes stay routes). DensifyThenNdVec, NdVecEinsum: DenseSelinger. DenseFusedStar: FusedStar (bit-identical). DenseChain3 (disabled by default): CostLeftFold. TapeFallback: TapePlan (bit-identical). PlannerDenseMp: CostSelinger. PlannerChainRoute: CostLeftFold.

## Equality
P1 and P2 run the same Highway kernels in the same order: equal bits. P3/P4 GEMM programs sum in a different order: equal to `NdVec::einsum_reference` within 16 FLT_EPSILON scaled by max(1, max|ref|).

## What remains
Integration (replace exits by `GeneralPlan` behind a parameter, keep the old path as fallback and compare picks), fitting `CostCoeffs` with the pinned harness (two agreeing sessions), sparse-join steps inside programs, timing tests (`[timing][.]`, hidden) under `run_all.sh` pinning.
