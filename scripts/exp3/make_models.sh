#!/usr/bin/env bash
# make_models.sh <table.csv> <model_dir> <build_dir> - the FINAL model directory for `run_experiment3.py e2e --models` (experiment 3 / 1d), trained on the WHOLE thin table
# (the same steps as agree_pipeline.py stage d: cost models, estimates, CART experts, forward + backward students, forward + backward gateways).
#   env: PYTHON (analysis python: numpy pandas scikit-learn torch), TRAIN_CORE=1 (never the timing core)
# Writes: models.txt est.csv experts.txt student_fwd.txt student_bwd.txt gateway.txt gateway_bwd.txt  (+ logs). Resumable: finished files are kept.
set -euo pipefail
TAB=${1:?table.csv (work/table.csv of run_1bc.sh prep)}; OUT=${2:?model_dir}; BUILD=${3:?build_dir}
HERE=$(cd "$(dirname "$0")" && pwd); S=$(cd "$HERE/.." && pwd); PY=${PYTHON:-python3}; C=${TRAIN_CORE:-1}; TR="$BUILD/tune_routes"; mkdir -p "$OUT"
run() { local out=$1; shift; [ -s "$out" ] && { echo "have $(basename "$out")"; return; }; echo "make $(basename "$out")"; taskset -c "$C" "$@"; [ -s "$out" ] || { echo "FAILED: $out" >&2; exit 1; }; }
run "$OUT/models.txt"        "$TR" fit "$TAB" "$OUT/models.txt" > "$OUT/fit.log" 2>&1
run "$OUT/est.csv"           "$TR" estimate "$TAB" --models "$OUT/models.txt" --write "$OUT/est.csv" > "$OUT/est.log" 2>&1
run "$OUT/experts.txt"       "$PY" -m logds.AGREE.train_models.expert_stack.trees.cart.fit_expert_stack "$TAB" "$TAB" "$OUT/est.csv" --seed 7 --all --export "$OUT/experts.txt" > "$OUT/experts.log" 2>&1
for ph in fwd bwd; do
  run "$OUT/student_$ph.txt" "$PY" -m logds.AGREE.train_models.student.fit_student_stack "$TAB" "$TAB" "$OUT/est.csv" --seed 7 --all --phase $ph --export-student "$OUT/student_$ph.txt" > "$OUT/student_$ph.log" 2>&1
done
run "$OUT/gateway.txt"       "$PY" -m logds.AGREE.train_models.gateway.fit_gateway "$TAB" "$OUT/gateway" --phase fwd > "$OUT/gateway.log" 2>&1
run "$OUT/gateway_bwd.txt"   "$PY" -m logds.AGREE.train_models.gateway.fit_gateway "$TAB" "$OUT/gateway_bwd" --phase bwd > "$OUT/gateway_bwd.log" 2>&1
ls -la "$OUT"/*.txt
