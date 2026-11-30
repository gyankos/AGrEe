#!/usr/bin/env bash
# run_ablation_cpp.sh - the C++ side of experiment 1c (ablation of ForeSum): the SAME held-out cases timed through `einsum_auto_dense` (decision + kernel + delivery, cold, one process
# per variant, pinned to ONE core, nothing else running) under every variant:
#   baseline      no decision: the default (legacy) planner runs                              (routes.min_dflops=$NEVER)
#   cost          cost model fitted on the TRAIN split only (warm table), no experts/student/tree   (--models, routes.experts=0, routes.student=0)
#   L3            experts (forests) + student cascade, trained on the TRAIN split only         (LOGDS_EXPERTS, LOGDS_STUDENT)
#   student       the student alone: top-1, no ok verification                                  (experts.topk=1, experts.min_ok=0)
#   studentok     the student's top-1 verified by the ok forest, else the full forest search     (experts.topk=1)
# each also with the size tier switched off (suffix _notier: routes.min_dflops=0) = the quality of the decision alone.
#   gateway       studentok above the size tier; below it the piecewise-linear gateway (gateway_S.txt in split_dir, python/logds/AGREE/train_models/gateway/fit_gateway.py) instead of the default planner   (LOGDS_GATEWAY)
#   gwall         the gateway for EVERY case (routes.min_dflops=$NEVER AND routes.by_class=0: the per-class size thresholds otherwise override min_dflops): with studentok_notier (ForeSum everywhere) the per-class hand-over point between the two is fitted from it
#   run_ablation_cpp.sh <cases_dir> <split_dir> <out_dir> [core=0] [splits="7 8 9"]     ONLY="baseline studentok gateway" restricts the variants
# split_dir holds, per split S: abl_test_S.csv (held-out table), abl_models_S.txt, experts_S.txt, student_S.txt.   Output: out_dir/ab_<variant>_<S>.csv
set -euo pipefail
NEVER=1.7976931348623157e+308   # "never decide" = the largest double (no hand-picked bound that a larger query could exceed)
CASES=$1; SPL=$2; OUT=$3; CORE=${4:-0}; SPLITS=${5:-"7 8 9"}; TR=${TUNE_ROUTES:-/tmp/cfg_avx2/tune_routes}
export LD_LIBRARY_PATH="${MKL_LIB:-/tmp/pt_env/lib}:${LD_LIBRARY_PATH:-}"; mkdir -p "$OUT"
run() { # variant split env... -- args...
  local v=$1 s=$2; case "$v" in gateway*|gwall*) [ -s "$SPL/gateway_$s.txt" ] || { echo "[$v $s] SKIPPED: $SPL/gateway_$s.txt is missing (train_splits.sh writes it): without it the arm would silently be identical to L3" >&2; return; } ;; esac; if [ -n "${ONLY:-}" ] && [[ " $ONLY " != *" ${v%_notier} "* ]]; then return; fi; shift 2; local envs=(); while [ "$1" != "--" ]; do envs+=("$1"); shift; done; shift
  env "${envs[@]}" taskset -c "$CORE" "$TR" autotime "$CASES" "$SPL/abl_test_$s.csv" --no-tree 1 --reps 15 --out "$OUT/ab_${v}_$s.csv" "$@" 2>&1 | tail -1 | sed "s/^/[$v $s] /"
}
for s in $SPLITS; do
  for tier in "" _notier; do
    T=1e7; BC=""; [ -n "$tier" ] && { T=0; BC="--param routes.by_class=0"; }   # the _notier arms: the per-class size thresholds (routes.thr.*) override min_dflops for classified queries, so by_class=0 is what really switches the tier off
    run "baseline$tier" "$s" X=1 -- --param routes.min_dflops=$NEVER   # the baseline is the same with or without the tier
    run "cost$tier" "$s" X=1 -- --models "$SPL/abl_models_$s.txt" --param routes.experts=0 --param routes.student=0 --param routes.min_dflops=$T $BC
    run "L3$tier" "$s" LOGDS_EXPERTS="$SPL/experts_$s.txt" LOGDS_STUDENT="$SPL/student_$s.txt" -- --param routes.min_dflops=$T $BC
    run "student$tier" "$s" LOGDS_EXPERTS="$SPL/experts_$s.txt" LOGDS_STUDENT="$SPL/student_$s.txt" -- --param experts.topk=1 --param experts.min_ok=0 --param routes.min_dflops=$T $BC
    [ -z "$tier" ] && run "gateway" "$s" LOGDS_EXPERTS="$SPL/experts_$s.txt" LOGDS_STUDENT="$SPL/student_$s.txt" LOGDS_GATEWAY="$SPL/gateway_$s.txt" -- --param experts.topk=1 --param routes.min_dflops=$T $BC ${GATEWAY_PARAMS:-}
    [ -z "$tier" ] && run "gwall" "$s" LOGDS_EXPERTS="$SPL/experts_$s.txt" LOGDS_STUDENT="$SPL/student_$s.txt" LOGDS_GATEWAY="$SPL/gateway_$s.txt" -- --param experts.topk=1 --param routes.min_dflops=$NEVER --param routes.by_class=0
    run "studentok$tier" "$s" LOGDS_EXPERTS="$SPL/experts_$s.txt" LOGDS_STUDENT="$SPL/student_$s.txt" -- --param experts.topk=1 --param routes.min_dflops=$T $BC   # the student's top-1 verified by its ok forest; none passing -> the full forest search
  done
done
