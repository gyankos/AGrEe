# TODO memo (what is still open, and what was set aside on purpose)

State at 2026-12-01, branch `feature/sparse-layouts` (last commit c457b7e). CLAUDE.md rules apply to everything below (numeric route identity, enums not strings, pinned timing, two agreeing sessions before a model change, discuss big changes first, do not commit `third_party/`).

## Done (for orientation)
* Reproducible `CostCoeffs` fit and load (`scripts/fit_plan_coeffs.sh`, `plan_coeffs_io.hpp`).
* All kernels are autoregistered routes (legacy, plan, chains included); build-time Python registration check; equation-keyed kernel index; canonical equation <-> `EqId` bijection; `QClass` derived from one rule.
* Plan `Kernel` step (`PlanOptions::kernels`, default off): sparse pairs, dense pairs priced below the plan's own step, chain3 triple. Tests `[plan_kernel]`, `[plan_random]` (2400 dense runs), `[plan_random_sparse]` (600 runs).
* `LOGDS_PLAN_FALLBACK` (CMake option, off by default): the dense fallbacks of `einsum_engine_run` (fused star, `NdVec::einsum` without mask) are replaced by `plan.general` with kernels on; old path behind it. Full suite passes with it on (MKL on).
* Probes run on this VM (138 routes, 2 sessions, `tune_routes cover`): see "Timing" below.

## Timing and model fit (set aside: needs a quieter machine)
* **Problem.** The two sessions on the 2-vCPU VM disagree row by row (median 14 %, p90 61 % for rows over 0.02 ms; p90 16 % even over 1 ms), so by protocol nothing was fitted or installed. A fit on session 1 predicts session 2 better than the compiled-in models (median error 45 % vs 344 %) but does not pick better routes (mean regret x1.38 vs x1.29, 32 cases): inside the noise.
* **Next.** Run the same procedure on a quiet machine (shield + governor), or raise `--reps` and add scales here:
  * `scripts/timing_session.sh` (pinned, busy check, core from `bench_cores`), `tune_routes cover <table> --scales ... --densities ... --reps N`, twice; compare sessions (rows moving more than a few percent are reported noisy, not fitted).
  * then `tune_routes fit`, `estimate --models`, `report` (regret vs the best measured route), `scripts/fit_plan_coeffs.sh` for the plan coefficients.
* If the decision quality is still poor after a clean fit, the **model** may have to change (features / terms / tree), not only the data. That is accepted; do it afterwards.
* Plan coefficients are still at their defaults on this machine: the "route cheaper than the plan's own step" test of the Kernel step uses them, so refit before judging which kernels get picked.

## Old vs new comparison of the ForeSum node (after a clean fit)
* Same queries, same pinned core, old fallbacks vs `LOGDS_PLAN_FALLBACK` build (plan fallbacks with all kernels); two agreeing sessions; report failures separately from picks that ran.

## Plan / fallback coverage
* Fallback sites still on the old path: planner replay (`einsum_engine.cpp` ~line 176), more operands than `csf::kMaxOps`, the candidate-mask path (`lm != 0`), `NdVec::einsum` calls inside `sparse_dispatch.cpp` and `einsum_exec.cpp`.
* Chain3 Kernel step is accepted whenever a route is ranked (no comparison with the plan's own price for the triple).
* Own-step price in `own_pair_ns` ignores permutation passes (favours the plan's own step).
* Equivalence tests missing: legacy engine candidate-mask path; random queries with CSF/RowSparse/other layouts as originals; queries above 4 operands.
* Further `equations` declarations for algorithms that are still wildcards (validated by `tests/test_route_index.cpp`); possibly a tool deriving them by probing.
* Integration of the plan fallback into the pipeline proper (P5: fused/coalesced exits through the same gate, parameter-gated, old path kept) only after the comparison above, and discussed first.

## Experiments / ablation (last, regression check only)
* Item 4: threshold refit (`scripts/refit_thresholds.sh`; `fit_class_thresholds.py` still hardcodes the old layout and needs parameterising); pinned sessions via `scripts/timing_session.sh`.
* Items 8-11 ablation checks.
* Re-run `test_machine` timing checks pinned (known unpinned failures).

## Small items
* Gate training labels; page-size / line-size literals `4096` / `64` -> machine values; `run_1bc.sh` PYTHONPATH; stale "forward only" comment in `routes.cpp`; ForeSum-picks column; `diagnose_1c` reuse; #291 n>8 / Legacy path test; task-list cleanup.

## Environment notes
* The container is replaced from time to time: `third_party/` (not committed) is restored with `scripts/bootstrap_deps.sh --with-mkl`; build with `-DCMAKE_PREFIX_PATH=third_party/mkl_env`, `LD_LIBRARY_PATH=third_party/mkl_env/lib`, `MKL_THREADING_LAYER=GNU`.
* Background processes do not survive between replies in this session: long builds run in foreground chunks (`timeout 590`).
* Timing core on this VM: cpu 1 (`bench_cores`), build on cpu 0. Nothing else running while timing.
* Python env `/tmp/pt_env` (torch, numpy, scipy, tree-sitter) is gone and not yet recreated; needed for the Python fits (`fit_plan_coeffs.py`, learning scripts).
* Remote: `github` = `https://github.com/gyankos/AGrEe.git` (the old URL redirects).
