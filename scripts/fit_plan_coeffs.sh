#!/usr/bin/env bash
# fit_plan_coeffs.sh - refit the plan's cost coefficients (CostCoeffs) reproducibly: measure twice on the pinned core (timing_core.py), accept only when the two sessions agree, write the file.
#   fit_plan_coeffs.sh [out=config/plan_coeffs.txt] [build_dir=/tmp/cfg_new] [workdir=/tmp/plan_fit]
# Nothing else may run (checked); build the binary BEFORE (cmake --build <build_dir> --target fit_plan_coeffs, on the other core). Load the result at start-up with plan::install_coeffs(path);
# a file stamped for another machine is refused, so a profile moved to a new VM is refitted, never reused.  Env: PY, TOL (agreement, default 0.15), REPS.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"; ROOT="$HERE/.."; PY="${PY:-/tmp/pt_env/bin/python}"
OUT=${1:-$ROOT/config/plan_coeffs.txt}; BUILD=${2:-/tmp/cfg_new}; WORK=${3:-/tmp/plan_fit}; BIN="$BUILD/fit_plan_coeffs"
FIT="$ROOT/python/logds/AGREE/train_models/cost_model/plan/fit_plan_coeffs.py"
[ -x "$BIN" ] || { echo "no $BIN: build it first (cmake --build $BUILD --target fit_plan_coeffs)" >&2; exit 1; }
source "$HERE/_busy.sh"; busy=$(timing_busy) || true
[ -z "$busy" ] || { echo "something else is running: no timing:"; echo "$busy"; exit 1; }
CORE=$("$PY" -I -c "import sys; sys.path.insert(0,'$ROOT/python'); from logds.AGREE.train_models.cost_model.kernel_descriptors import timing_core as t; print(t.cpu(None))")
export LOGDS_TIMING_CPU=$CORE; mkdir -p "$WORK"
for s in 1 2; do taskset -c "$CORE" "$BIN" measure "$WORK/session$s.csv" "${REPS:-7}" "$s"; done
read -r -a MASK <<< "$("$PY" -I "$FIT" agree "$WORK/session1.csv" "$WORK/session2.csv")" || { echo "no coefficient agrees between the two sessions: no file written (rerun when the machine is quiet)" >&2; exit 3; }
read -r -a K <<< "$("$PY" -I "$FIT" fit "$WORK/session1.csv" "$WORK/session2.csv")"
DEF=($("$BIN" defaults))   # the defaults of the C++ struct (one definition)
for i in "${!K[@]}"; do if [ "${K[$i]}" = nan ] || [ "${MASK[$i]}" != 1 ]; then K[$i]=${DEF[$i]}; fi; done   # not fitted / not agreeing: the default (listed above)
"$BIN" write "$OUT" "${K[@]}" && "$BIN" show "$OUT"
echo "core $CORE; sessions in $WORK; load with plan::install_coeffs($OUT)"
