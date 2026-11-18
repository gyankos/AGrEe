# Dual-head runtime expert (median + scale), speed-first

f(x, a) -> (m, b): log-median and Laplace scale of y = ln t. Any model with `fit(ds)` / `predict(X, a) -> (m, b)` fits (`TorchDualHead` MLP with action embedding and optional ranking loss,
`TwoStageModel` for any sklearn regressor, `FunctionModel` for an existing callable). Loss = Laplace NLL + beta * hinge on the medians over ground-truth winning pairs (verdict: effect size >= 2 and |dX| > AT + RT*min).
Adjustments to the written formulation: MAD of y = ln2 * b (not b); the margin is relative (log space) with absolute floor AT; policy 'speed' (default) = fastest median among candidates with sigma/X <= eta_max,
4-state verdict on (a1, a2) as diagnosis only; 'conservative' (rank by U = X + sqrt2*sigma) kept as an option for comparison.

    python -m pytest python/logds/AGREE/tests -q                                   # mock-data tests (known medians/scales)
    python -m logds.AGREE.train_models.expert_stack.teacher.train_eval mock --out /tmp/m                      # end-to-end smoke run
    python -m logds.AGREE.train_models.expert_stack.teacher.train_eval train --table T.csv [T2.csv] --out DIR --model torch|forest|gbdt
    python -m logds.AGREE.train_models.expert_stack.teacher.train_eval eval --table T.csv --model-dir DIR
Evaluation is of f itself (not distilled): regret, best-pick %, tie-aware pick quality, status distribution, clear-winner precision, calibration (coverage of the 50 %/90 % intervals), pair accuracy.
The C++ decision path reads only the CART forest format; deploying the dual head there needs an export (not built).

## Stage 1 of the multi-task teacher (`meta.py`, `meta_mock.py`, `tests/test_meta.py`)
Per action: validity logit, 3 component log-residuals (training-only), 3 non-crossing quantiles of ln(T/est_a(x)); M-member ensemble (`arch='shared'` trunk + M heads, or `'independent'`); clamped inputs; S_OOD from the unclamped features.
Loss: BCE(valid) + L1(components) + pinball (OK) + censored pinball tau*max(0, r_lim - q) (TIMEOUT) + bounded rank terms. Post-hoc: out-of-fold conformalised quantile shifts and hierarchical Platt scaling.
Policy `decide_meta`: validity gate -> aleatoric spike filter -> speed-first top two -> OOD flag -> 4-state matrix; 8 statuses (the 6 of `core.py` + `extrapolation_warning`, `high_failure_risk`).
Mined from data, not hardcoded: `mine_policy` (eta_max, p_min on out-of-fold predictions), `mine_ood_thresholds` / `audit_epistemic` / `audit_scores` / `choose_architecture` (Spearman + AUROC with bootstrap CIs on a regime hold-out),
`spread_reliability` (IQR vs MAD, split-half), `repeat_curve` / `suggest_repeats` (label-flip rate vs repeats). Evaluated on MOCK data only so far (known structure); nothing here has been run on the real table.
Not yet built: student distillation (stage 2), the C++ export of this model (stage 3), the repeated-row table (`run_experiment3.py table`: one row per repetition + session id; done: writer, runner, merge; to do: the loader that turns `table_reps` into `Obs` rows with sessions).

## Fitting the LightGBM verifier on a new table (`run_gbm.sh`)

Needs `pip install -r requirements.txt -r requirements-extra.txt` (lightgbm >= 4, optuna). Input: the `table_cells.csv.gz` of `scripts/exp3/run_table.sh` measured with the fixed build (MKL GEMM, `-fopenmp-simd`); it contains every column of the old `abl_train` plus the layout features (`q.*`, `pat_*`, `chain_*`), which the current feature list ignores until they are added.
```
TUNE_ROUTES=build_intel/tune_routes TRIALS=30 CORE=1 scripts/run_gbm.sh all table_cells.csv.gz ~/exp_new 9
# or stage by stage: data | prepare | tune | eval | final   (JOBS=4 runs 4 Optuna workers on one study)
```
`data` splits by base case and fits the cost models on the train cases only (as `train_splits.sh`); `tune` writes `best_9.json`; `final` runs `cascade_real.py` on the held-out split with those parameters. Checked on the exp2 table of the OSF release: data and prepare run (1106 base cases -> 249 test cases, 5 folds); tune/eval/final need lightgbm, which the sandbox cannot install.

## Student distilled from the boosted experts (`student_distill.py`)
Out-of-fold teacher (GBM per fold of `tune_gbm_cv.make_folds`, grouped by base case) -> targets (valid, q50, sigma = IQR/1.349, utility U = -(q50 + lam*sigma)) -> student with util / valid / surrogate heads;
focal weight + top-K hinge keep the teacher's winner inside the shortlist; margin escalation (`choose_margin`) decides K = 1 (student alone, surrogate gives T_est) vs K in {2, 3} (GBM verifier + Q25/Q75 veto).
Ablation arms A (ListNet on measured times = the existing student), B (on teacher utility), C (+ focal + top-K hinge), D (+ validity + surrogate heads): `evaluate_arms`. Tests: `tests/test_student_distill.py` (synthetic).
Not yet: C++ export/loader of the multi-head student, the router in `routes.cpp` (needs `gbm.hpp`, parity-tested), the protocol-ratio evaluation of the arms on the real table, the OOD score.
