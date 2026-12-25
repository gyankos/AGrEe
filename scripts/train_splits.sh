#!/usr/bin/env bash
# train_splits.sh <table.csv> <out_dir> [splits="7 8 9"] [core=1]
# Held-out protocol of the ablation (verified to reproduce configuration A byte for byte: split sets, est_ms, experts, student):
#   split by BASE case (--by base, test-frac 0.25, seed S) -> cost models fitted on TRAIN only (tune_routes fit) -> est_ms of the TEST rows -> experts (forests) and student (MLP) trained on the train cases only.
# Output per split S: abl_train_S.csv abl_test_S.csv abl_models_S.txt abl_test_est_S.csv experts_S.txt student_S.txt   (the inputs of run_ablation_cpp.sh)
set -euo pipefail
export PYTHONPATH="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/python${PYTHONPATH:+:$PYTHONPATH}"   # the logds package of this checkout (no install needed)
T=$1; OUT=$2; SPLITS=${3:-"7 8 9"}; CORE=${4:-1}; TR=${TUNE_ROUTES:-/tmp/cfg_avx2/tune_routes}; PY=${PYTHON:-/tmp/pt_env/bin/python}; HERE=$(cd "$(dirname "$0")" && pwd)
export LD_LIBRARY_PATH="${MKL_LIB:-/tmp/pt_env/lib}:${LD_LIBRARY_PATH:-}"; mkdir -p "$OUT"
for S in $SPLITS; do
  taskset -c "$CORE" "$TR" split "$T" "$OUT/abl_train_$S.csv" "$OUT/abl_test_$S.csv" --test-frac 0.25 --seed "$S" --by base > "$OUT/split_$S.log" 2>&1
  taskset -c "$CORE" "$TR" fit "$OUT/abl_train_$S.csv" "$OUT/abl_models_$S.txt" > "$OUT/fit_$S.log" 2>&1
  taskset -c "$CORE" "$TR" prune "$OUT/abl_train_$S.csv" "$OUT/abl_models_$S.txt" > "$OUT/prune_$S.log" 2>&1   # `automatic` flags DERIVED from the train split (evidence >= 5 cases, slack by held-out regret); nothing is hardcoded
  taskset -c "$CORE" "$TR" estimate "$OUT/abl_test_$S.csv" --models "$OUT/abl_models_$S.txt" --write "$OUT/abl_test_est_$S.csv" > "$OUT/est_$S.log" 2>&1
  taskset -c "$CORE" "$PY" -m logds.AGREE.train_models.expert_stack.trees.cart.fit_expert_stack "$T" "$OUT/abl_test_$S.csv" "$OUT/abl_test_est_$S.csv" --seed "$S" --export "$OUT/experts_$S.txt" > "$OUT/experts_$S.log" 2>&1
  taskset -c "$CORE" "$PY" -m logds.AGREE.train_models.student.fit_student_stack "$T" "$OUT/abl_test_$S.csv" "$OUT/abl_test_est_$S.csv" --seed "$S" --export-student "$OUT/student_$S.txt" > "$OUT/student_$S.log" 2>&1
  taskset -c "$CORE" "$PY" -m logds.AGREE.train_models.gateway.fit_gateway "$T" "$OUT/gateway_$S" --train "$OUT/abl_train_$S.csv" --test "$OUT/abl_test_$S.csv" > "$OUT/gateway_$S.log" 2>&1   # the small-query gateway (header numbers only, tens of ns): gateway_$S.txt, trained on the TRAIN split only
  [ -s "$OUT/gateway_$S.txt" ] || { echo "split $S: gateway_$S.txt was not written (see gateway_$S.log)" >&2; exit 1; }
  echo "split $S done"
done
