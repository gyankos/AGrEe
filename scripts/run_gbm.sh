#!/usr/bin/env bash
# run_gbm.sh - fit / tune / evaluate the LightGBM verifier (gbm_censored.py, gbm_verifier.py, tune_gbm_cv.py) on a measured table.
#   run_gbm.sh <stage> <table.csv|table_cells.csv.gz> <exp_dir> [suffix=9]
# stages:  data      table -> <exp_dir>/abl_{train,test,test_est}_<suffix>.csv  (tune_routes split by BASE case, cost models fitted on TRAIN only; the C++ path of scripts/train_splits.sh)
#          prepare   grouped 5-fold CV folds inside abl_train (the test split is never read)               [needs numpy/pandas/sklearn, not lightgbm]
#          tune      Optuna search of the GBM hyperparameters + veto (K, m) -> <exp_dir>/best_<suffix>.json  [needs lightgbm + optuna]
#          eval      CV table of student / CART / GBM rows with best_<suffix>.json                         [needs lightgbm]
#          final     cascade_real.py on the held-out test split, GBM params from best_<suffix>.json        [needs lightgbm]; prints the rows to compare with the CART stack
#          export    final boosted experts -> gbm_experts.json (+ parity rows), out-of-fold teacher, ablation arms A-D of the distilled student, student_v2.txt + router constants (export_stack.py) -> <exp_dir>/stack_<suffix>/
#          parity    C++ check: build/gbm_parity reproduces the Python predictions of gbm_experts.json and student_v2.txt (BUILD=<dir with gbm_parity>, default <repo>/build_intel)
#          all       data prepare tune eval final export parity
# env: TUNE_ROUTES (default <repo>/build_intel/tune_routes), PYTHON (default python3), TRIALS=30, SEED=0, JOBS=1 (parallel Optuna workers share the study file), CORE (taskset core for the stages; unset = no pinning)
# Table to use: the one measured with the fixed build (MKL GEMM + -fopenmp-simd), `table_cells.csv.gz` of scripts/exp3/run_table.sh (its median over the sessions x repetitions; the per-repetition rows are in table_reps).
set -euo pipefail
export PYTHONPATH="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/python${PYTHONPATH:+:$PYTHONPATH}"   # the logds package of this checkout (no install needed)
ST=${1:?stage}; T=${2:?table}; EXP=${3:?exp_dir}; S=${4:-9}
HERE=$(cd "$(dirname "$0")" && pwd); REPO=$(cd "$HERE/.." && pwd); PY=${PYTHON:-python3}; TR=${TUNE_ROUTES:-$REPO/build_intel/tune_routes}
TRIALS=${TRIALS:-30}; SEED=${SEED:-0}; JOBS=${JOBS:-1}; mkdir -p "$EXP"
pin() { if [ -n "${CORE:-}" ]; then taskset -c "$CORE" "$@"; else "$@"; fi; }
need_gbm() { "$PY" - <<'PYEOF' || { echo "lightgbm / optuna missing: pip install -r $REPO/requirements.txt -r $REPO/requirements-extra.txt" >&2; exit 2; }
import lightgbm, optuna; print('lightgbm', lightgbm.__version__, '| optuna', optuna.__version__)
PYEOF
}
stage_data() {
  [ -x "$TR" ] || { echo "tune_routes not found at $TR (set TUNE_ROUTES)" >&2; exit 2; }
  local csv="$T"; if [[ "$T" == *.gz ]]; then csv="$EXP/table_$S.csv"; [ -s "$csv" ] || gunzip -c "$T" > "$csv"; fi
  pin "$TR" split "$csv" "$EXP/abl_train_$S.csv" "$EXP/abl_test_$S.csv" --test-frac 0.25 --seed "$S" --by base | tee "$EXP/split_$S.log"
  pin "$TR" fit "$EXP/abl_train_$S.csv" "$EXP/abl_models_$S.txt" > "$EXP/fit_$S.log" 2>&1
  pin "$TR" estimate "$EXP/abl_test_$S.csv" --models "$EXP/abl_models_$S.txt" --write "$EXP/abl_test_est_$S.csv" > "$EXP/est_$S.log" 2>&1
  echo "data: $EXP/abl_{train,test,test_est}_$S.csv"
}
stage_prepare() { pin "$PY" -m logds.AGREE.train_models.expert_stack.trees.gbm.tune_gbm_cv prepare --exp "$EXP" --suffix "$S"; }
stage_tune() {
  need_gbm; local st="$EXP/optuna_$S.journal" pids=() j
  for ((j = 0; j < JOBS; j++)); do
    pin "$PY" -m logds.AGREE.train_models.expert_stack.trees.gbm.tune_gbm_cv tune --exp "$EXP" --suffix "$S" --trials "$TRIALS" --seed $((SEED + j)) --storage "$st" --out "$EXP/best_$S.json" > "$EXP/tune_${S}_$j.log" 2>&1 & pids+=($!)
  done
  for p in "${pids[@]}"; do wait "$p"; done; tail -n 3 "$EXP/tune_${S}_0.log"; echo "best: $EXP/best_$S.json"
}
stage_eval() { need_gbm; pin "$PY" -m logds.AGREE.train_models.expert_stack.trees.gbm.tune_gbm_cv eval --exp "$EXP" --suffix "$S" --params "$EXP/best_$S.json" --out "$EXP/cv_rows_$S.csv" | tee "$EXP/eval_$S.log"; }
stage_final() { need_gbm; pin "$PY" -m logds.AGREE.experiments.exp1bc.reports.cascade_real --exp "$EXP" --suffix "$S" --gbm-params "$EXP/best_$S.json" --out "$EXP/final_$S.csv" | tee "$EXP/final_$S.log"; }
stage_export() { need_gbm; pin "$PY" -m logds.AGREE.models.expert_stack.trees.gbm.export_stack --exp "$EXP" --suffix "$S" $([ -f "$EXP/best_$S.json" ] && echo --params "$EXP/best_$S.json") --out "$EXP/stack_$S" | tee "$EXP/export_$S.log"; }
stage_parity() {
  local gp="${BUILD:-$REPO/build_intel}/gbm_parity" d="$EXP/stack_$S"; [ -x "$gp" ] || { echo "gbm_parity not found at $gp (set BUILD)" >&2; exit 2; }
  "$gp" "$d/gbm_experts.json" "$d/gbm_experts_parity.csv" "${PARITY_TOL:-1e-9}"
}
case "$ST" in
  data) stage_data;; prepare) stage_prepare;; tune) stage_tune;; eval) stage_eval;; final) stage_final;; export) stage_export;; parity) stage_parity;;
  all) stage_data; stage_prepare; stage_tune; stage_eval; stage_final; stage_export; stage_parity;;
  *) echo "unknown stage $ST" >&2; exit 2;;
esac
