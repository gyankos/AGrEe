# TASKS - memo of what is open, set aside, or important (updated 2026-12-01)

Standing rules of CLAUDE.md apply to everything below (numeric route identity, enums not strings, decision cost in microseconds, pinned timing, two agreeing sessions, <= 7 GB RAM, `/tmp/pt_env`, do not commit `third_party/`).

## 0. State at this point (branch `feature/sparse-layouts`, remote `github`)
- Kernels are autoregistered routes (legacy, plan, chains included), checked at configure/build time (`check_algorithm_registration.py`), indexed by canonical equation (`EqId`, `Equation::cid`).
- Plan framework: `StepKind::Kernel` (registered route as a step: sparse pairs, dense pairs when priced below the plan's own step, chain3 triple), `PlanOptions::kernels` (default off).
- `LOGDS_PLAN_FALLBACK` (CMake option, off by default): the dense fallbacks of `einsum_engine_run` (fused star, `NdVec::einsum` without mask) are replaced by `plan.general` with kernels on; old path stays behind it.
- Equivalence tests pass (`[plan_random]`: 2400 dense runs, `[plan_random_sparse]`: 600 runs, `[plan_kernel*]`), full suite green with the macro on and MKL.
- Probe tooling works: `tune_routes witnesses` (138 routes OK), `tune_routes cover`, `fit`, `estimate`.

## 1. SET ASIDE - timing / learning (blocked by the machine, not by the code)

> Next: this needs a quieter machine, or more repetitions and a larger case set, before the decision comparison means anything. Your own machine, which has the shield and governor, is the natural place. `scripts/timing_session.sh` and `tune_routes cover` run the same procedure there. Or I can raise `--reps` and add scales here, which will cost more time and may still not be enough.

Evidence (this 2-vCPU shared VM, cpu 1 chosen by bench_cores, no shield/governor): two `cover` sessions disagree row by row (rows > 0.02 ms: median 14 %, p90 61 %; rows > 1 ms: p90 16 %; no session-wide shift to normalise). A fit on session 1 predicts session 2 far better than the compiled-in models (median error 45 % vs 344 %) but picks routes no better (mean regret x1.38 vs x1.29, 32 cases). Not installed, not committed.

If the learning model is the problem, it can be changed afterwards (not a blocker for the rest).

To do, on a quiet machine:
1. `bench_cores` -> `LOGDS_TIMING_CPU`; shield / governor if allowed; `timing_busy` clean; one process per timed case.
2. `tune_routes cover <t.csv> --scales 1,2,4 --densities 0.5,1,2 --reps 5` twice (two sessions); compare per row; rows that move more than a few percent are reported as noisy, not fitted.
3. `scripts/fit_plan_coeffs.sh` (plan coefficients, `CostCoeffs`, still at defaults; the Kernel-vs-own-step choice depends on them) and `tune_routes fit` (route models) from agreeing sessions; install via the file loaders (never hardcode).
4. Decision comparison old ForeSum vs new (build with and without `-DLOGDS_PLAN_FALLBACK=ON`): same queries, `tune_routes autotime`, two agreeing sessions.
5. Only then decide whether the learning model (student / gate / thresholds) must change.

## 2. Plan / fallback integration (open)
- Chain3 Kernel step has no cost comparison against the plan's own steps (accepted whenever a route is ranked).
- `own_pair_ns` ignores permutation passes (favours the plan's own step); refine after the coefficient refit.
- Other fallback sites still on the old path: planner replay (einsum_engine.cpp ~line 176), operands > `csf::kMaxOps`, candidate-mask path (`lm != 0`), `NdVec::einsum` calls inside `sparse_dispatch.cpp` / `einsum_exec.cpp`.
- Equivalence not yet tested for: the legacy engine candidate-mask path.
- Declare exact `equations` for more algorithms (only dfused declares them; the rest are wildcards = safe); validate with `tests/test_route_index.cpp`; maybe a generator that derives declarations by probing.
- `PLAN_PHASES.md`: keep the Differences list and mimicry matrix in step with the above.

## 3. Ablation / experiments (last, regression check only)
- Items 8-11 ablation checks; item 4 threshold refit (`scripts/refit_thresholds.sh`, `scripts/timing_session.sh`) after agreeing sessions.
- `fit_class_thresholds.py` must be parameterised (hardcoded old layout).
- Re-run `test_machine` timing checks pinned (known unpinned failures: monotonicity checks).

## 4. Small items
- Gate training labels.
- Page-size / cache-line literals 4096 / 64 -> `sysconf` / fingerprint.
- `run_1bc.sh` PYTHONPATH.
- Stale "forward only" comment in `routes.cpp`.
- ForeSum-picks column; `diagnose_1c` reuse.
- #291: n > 8 / Legacy path test.
- Task-list cleanup.

## 5. Environment notes (this session)
- Container was replaced once: `third_party/` restored by `scripts/bootstrap_deps.sh --with-mkl`; build dir `/tmp/cfg_pf` (`-DLOGDS_PLAN_FALLBACK=ON`, examples on), needs `LD_LIBRARY_PATH=<repo>/third_party/mkl_env/lib` and `MKL_THREADING_LAYER=GNU`.
- Background jobs do not survive between replies: run long builds in foreground chunks (`timeout 590 ... cmake --build`).
- Python env `/tmp/pt_env` (torch, numpy, scipy, tree-sitter) was lost and is NOT recreated yet (needed for the Python side: fitting scripts, `reprofile`, `bench_cores` works with system python + numpy).
- Push goes to remote `github` (repo moved to `gyankos/AGrEe`); `master` checkout is stale, work is on `feature/sparse-layouts`.
