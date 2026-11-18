# Handoff: replacing the CART experts in ForeSum (read this before training or tuning)

**Goal.** Replace the CART forest experts inside ForeSum with a model that uses the training noise better (repeats, spread, censoring), and so improve the experiment 3 (1d) end-to-end result of run **3n** (`data/results_exp3_foresum_v5/gate_refit_v10/`: 2.65x vs best Python, 70/72 wins, 6.42x vs fair Python; models = `gate_refit_v7/models_v8`, gate = `gate_refit_v10/gate_meta.txt`). (3.93x / 1.62x / 55 wins is the older v7 run; v12 retrained everything and scored 2.56x, worse than 3n.)
Nothing else changes: the size gateway still routes small queries, and the student MLP still shortlists the top-K routes. The new model only takes the forests' place as the verifier of that shortlist.
Read `CLAUDE.md` (repo root) first: numeric route ids, no strings or locks on the decision path, measured evidence over assumptions, time on core 0, build on core 1.

## Data (real, never mocks)
```
mkdir -p ~/exp && tar xzf data/route_tree/1c_config_A/splits_models_python.tar.gz -C ~/exp
gunzip -c data/route_tree/1c_config_A/abl_test_est_9.csv.gz > ~/exp/abl_test_est_9.csv   # sha256 4538364e195c1ea7bf2221fe205e2ae9eb80ca699a4d50760bc9fe58df33908b
```
- `abl_train_9.csv` / `abl_test_9.csv`: the held-out split 9, split by **base case** (`tune_routes split --by base --test-frac 0.25 --seed 9`). 1922 test samples.
- `abl_test_est_9.csv`: cost-model `est_ms` for the test rows, from models fitted on the TRAIN cases only. It is regenerable with `scripts/train_splits.sh`, which needs the built `tune_routes`.
- Load with `python/logds/AGREE/models/expert_stack/teacher/real_data.py: load_real([train, test], test, test_est)`. It runs the `ablation.py` prefix, so the samples, candidates and metric are identical. The table has no timeouts, so censoring never triggers on it.

## Protocol (do not change it, or the numbers stop being comparable)
- A sample is a case × delivered format, and a candidate is a route@threads.
- The ratio is `min(10, (ms+0.02)/(best+0.02))`. A failing pick costs 10× the slowest route that ran, plus 1 ms.
- Score with `RealSet.score(name, picks)`, which is `ablation.py`'s own `evaluate`. A name containing a capital `F` must also contain `(`, or `evaluate` crashes.
- **Splits.** Any CV or Optuna search runs inside `abl_train_9` only, grouped by base case. Use `GroupKFold` or `StratifiedGroupKFold` on the base case, never a row-level 20/80 split. Rows of one base case, which differ only in format or threads, would otherwise leak into both sides. `abl_test_9` is scored once, at the end.
- Unmeasured picks and queries with no OK run must not be dropped. Count them as the protocol does, and report failures separately from the picks that ran.

## Reference numbers on split 9 (mean ratio; best pick; within 5%)
| model | mean | best | w5 |
|---|---|---|---|
| L0 argmin cost model | x1.840 | 21.4% | 67.1% |
| L3 CART expert stack (abl_9.md) | x1.102 | 54.9% | 94.1% |
| L3b power-law baseline + forest residual | x1.084 | 53.4% | 94.4% |
| student alone, top-1 (ListNet on measured log-times) | x1.057 | 59.9% | 97.0% |
| student top-3, CART verifies | x1.079 | 54.3% | 94.7% |
| student top-5, CART verifies | x1.087 | 52.7% | 94.2% |
| NN meta teacher (N5n, 5 members), all candidates | x1.085 | 52.7% | 94.8% |
**The bar to beat:** student top-3/top-5 with the new model as verifier must beat x1.079/x1.087, and ideally the student alone (x1.057). `python/logds/AGREE/experiments/exp1bc/reports/cascade_real.py` produces exactly these rows: plug the new model in as another verifier there.

## What has already been learned (do not re-run these)
- **Baseline.** The cost-model `est_ms` as a baseline HURTS (NN: x1.295 with it vs x1.105 without). The power-law baseline (L3b) helps the forests. Trees are flat outside the training range, so if routes must scale to n > 4096 a power-law baseline has to carry that scaling; boosting on the raw target cannot.
- **Gates.** The cliff and tail gates (p_cliff ≤ 0.10, Q90/Q50 ≤ 1.8) made real results WORSE (N5n x1.085 → x1.096/x1.098). Thresholds mined on ~1.9k samples were unstable. Tune the model, not the gates, unless a gate wins on the held-out test.
- **Student.** The student is trained with ListNet on the MEASURED times. Distilling it from the NN teacher's in-sample predictions was worse (x1.093). If the student is to learn from a teacher, use out-of-fold teacher outputs.
- **Censoring.** Censoring matters only for exp3 timeouts or Python-times-as-timeouts (`meta.censor_at_reference`). `python/logds/AGREE/models/expert_stack/trees/gbm/gbm_censored.py` has the smooth right-censored pinball objective for LightGBM (constant hessian, censoring-aware init, non-crossing quantiles). Its gradients are tested; the LightGBM fit test runs only where lightgbm is installed.

## Pitfalls seen in a draft Optuna script
- `np.where(...)` returns a tuple. Use `np.flatnonzero`.
- A query's features are one row, not the row block.
- A LightGBM regressor has one output, so `raw[:, 1]` doesn't exist. The cliff model is a separate classifier.
- The route must be a `categorical_feature`, not a number.
- A flat failure cost of 20 breaks comparability with the protocol.
- Platt/ECE calibration must use out-of-fold predictions.
- `n_estimators·2^depth` is not a latency measurement. Time the exported trees in the existing C++ tree loader (`f thr left right value`, summed for boosting), which makes Treelite unnecessary.
- The composite score `p90 + .25·p99 − 2·w5 + 1.5·ece` mixes units. Pick one protocol metric to optimise, and report the rest.

## Afterwards
- Export to C++ as one more arm with a ForeSum-vs-new-model switch parameter and parity tests (Python picks == C++ picks).
- Evaluate end to end on the exp3 timings (`scripts/exp3/`, run by the owner on their machine).

## Feature findings (split 9, measured 2026-11-14)
- **Never use the `flops` column.** It is the measured time in other units (`flops / ms` is 3.5e6-4.0e6 on every row). Adding it gives x1.000 / 90% best pick, which is a leak, not a result.
- **88% of the student's remaining excess is in backward (gradient) samples** (bwd x1.073, fwd x1.022). `outer2` backward alone: 36 samples, x1.70, 23% of the excess.
- **Cause: the features cannot tell which operand is differentiated.** `:bwd0` and `:bwd1` of the same case have identical feature vectors (1434 of 4636 samples share their vector with another sample), but different best routes. Re-measured 3 times on core 0, `outer2_r2_n32_d0.2`: `legacy.ndvec.dense` 0.68-0.77 ms for bwd0 and 0.011-0.019 ms for bwd1 (0.22 ms in one of the three runs); `plan.ndvec.join.dense` 1.7-2.0 vs 0.10-0.16 ms.
- **Test of the fix.** Three 0/1 inputs for the differentiated operand's index (from the `:bwdK` suffix), same student otherwise: test x1.057/1.063/1.058 -> x1.047/1.042/1.042 (seeds 7/8/9); grouped 5-fold CV on the training split x1.084 -> x1.066 (per-fold deltas -0.001, -0.036, +0.007, -0.012, -0.051). The index is a stand-in: the real variables are the operand's layout (see below), which still have to be written by `tune_routes` and the C++ header.
- **Layout features still to add** (all known from the equation header, no data pass): per operand its role (sparse/dense), cells and stored entries (today only two operands, `nA nB cA cB`); for each operand whether its contracted labels are a prefix, a suffix or scattered in its label string; whether the output labels keep the order of the largest operand.
- **Not a feature problem.** The other unused table columns (N, nnzN, k, nsh, tcells, ws_cells, red, live, liveN, rowsNZ, rowsZ, P4, H2, work, touch, ndv_*) change the result by less than +-0.012 each. Below ~0.05 ms the same route differs 2-4x between runs of the same case, so more sessions help there, not more features. 90% of the test samples have at least two routes inside the protocol's 5% band (median 9), so 100% best pick is not reachable; within-5% (97.0%) is the meaningful ceiling metric.
