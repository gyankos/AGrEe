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

## Mimicry of the four fallbacks (`tests/test_plan_mimic.cpp`)
Each fallback is run on the same operands and compared with the plan policy that stands for it. Verdicts: BIT (identical bits), EPS (within 16 eps scaled), n/a (the fallback does not take the query), DIFF (must never occur; the test fails).

| Fallback | Plan | Result |
|---|---|---|
| tape (`tape.compose`) | `TapePlan` | BIT on every query |
| fused star | `StarPlan` | BIT where the star kernel takes it (`sbx,sby->s`); n/a elsewhere. `GeneralPlan` EPS |
| `NdVec::einsum` | `DenseProgramPlan`, `GeneralPlan` | BIT or EPS (EPS when the order of a GEMM program differs: `bij,bjk->bik`, `sa,sb,sc->s`, `ij,jk,kl,lm->im`) |
| default planner (CmpFS) | forced strategies dense_full, dense_tiled, gemm, pairwise_chain, mkl_spmm, chain_fused | BIT/EPS on dense operands (they all degenerate to the dense path there); sparse_join n/a |

Similarities: same Highway kernels; tape and star are the same loops, so the bits are equal; the dense fallbacks agree within rounding because only the summation order differs.

Differences (open):
1. The sparse strategies (SparseJoin, MklSpmm, RowSparse and ChainFused on sparse operands) and the legacy engine are kernels for a case of einsum, so they belong in a plan as a `Kernel` step (two or more operands, one intermediate, priced by the route cost models). That step is NOT written yet; until it is, the mimicry test cannot cover them (on dense operands the forced strategies collapse into the dense path).
2. The fused library's chain3 kernels are now routes (`dfused.chain3.rowblock/assoc/tile`, non-automatic), and so are the forward star kernels (`dfused.star.fused/presum`); the gradient kernel stays behind `dfused.star.dense`. A compile-time assert (`all_kernels_routed`, algorithm.hpp) stops the build when a `dense_fused::Kernel` has no route. Still to do: the exit plan maps `DenseChain3` to a left fold of two GEMMs; the fused kernels are not plan steps yet.
3. GEMM programs sum in a different order than `NdVec::einsum` (EPS, not BIT).

## Cost coefficients: reproducible fit (no number is pasted into the code)
`CostCoeffs` (11 numbers, `kCoeffNames`) are the defaults of the struct. The cost is linear in them (`ProgramCost::features` . `values()`), so they are regressed on measured times:
`scripts/fit_plan_coeffs.sh [out] [build_dir] [workdir]` pins to the core of `timing_core.py`, refuses to run while a build / valgrind / fit job runs (`scripts/_busy.sh`), measures twice (`fit_plan_coeffs measure`, times in units of a clock reference taken next to each case), fits by non-negative least squares weighted by relative error (`python/.../cost_model/plan/fit_plan_coeffs.py`) and writes the file with the C++ writer, stamped with the machine fingerprint. A coefficient is written only if the two sessions agree (15 %); otherwise it keeps its default and is listed. `plan::install_coeffs(path)` loads the file once at initialisation (a file of another machine is refused, the environment version changes so no cached plan is reused). Test: `[plan][coeffs]`.
First run on this VM: adding per-step and per-run fixed costs (`step_ns`, `run_ns`) took the median relative error from 0.38 to 0.14 (the model had priced tiny non-GEMM queries at about 0); ten of eleven coefficients agreed between the sessions, `far_byte_ns` did not. p90 error is still 0.63: the model is not yet good, and no fitted file is committed.

## Kernel step (registered routes as plan steps)
`StepKind::Kernel` runs a pair that has a sparse ORIGINAL operand through a registered route (SparseJoin, MklSpmm, RowSparse, ChainFused, ...), merging the two operands into one dense intermediate slot.
The pair equation is derived from label ids, interned, and ranked by `routes::choose` (the equation index prefilters); `legacy.*` and `plan.*` routes are skipped to avoid recursion (`Route::planner`).
Gated by `PlanOptions::kernels` (default off, part of the plan-cache signature). The route's predicted time is priced into `ProgramCost::of` (route models are fitted by tune_routes, not by CostCoeffs).
Chain3: the last three operands of a dense `ab,bc,cd->ad` query become one three-operand Kernel step (a fused chain3 route chosen by the ranking; a sparse operand declines it).
Tests: `[plan_kernel]` asserts the step is present with the option on (pairs with a sparse twin, and chain3 as nin=3) and absent when off, results within 16 eps of the NdVec reference.
