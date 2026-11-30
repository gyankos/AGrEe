#!/usr/bin/env bash
# refit_thresholds.sh - item 4: the per-class size thresholds from a timing session. Scores the gateway (below the threshold) against ForeSum (studentok_notier) per class, leave-one-split-out,
# and prints the thr values and the totals; "never decide" is the largest double (not 1e30). Needs ab_gwall_S.csv and ab_studentok_notier_S.csv of the SAME session in <session_dir> (scripts/timing_session.sh).
#   refit_thresholds.sh <table.csv> <session_dir>
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"; PY="${PY:-/tmp/pt_env/bin/python}"
export PYTHONPATH="$HERE/../python:${PYTHONPATH:-}"
for s in 7 8 9; do for v in gwall studentok_notier; do [ -s "$2/ab_${v}_$s.csv" ] || { echo "missing $2/ab_${v}_$s.csv (run scripts/timing_session.sh with variants='studentok_notier gwall')" >&2; exit 1; }; done; done
"$PY" -I "$HERE/../python/logds/AGREE/train_models/gateway/fit_gateway_threshold.py" "$1" "$2" | tee "$2/thresholds.txt"
echo "-> $2/thresholds.txt. Put the fitted values in routes_defaults.inc (param routes.thr.<class>), a class that never wins as 1.7976931348623157e+308, then rebuild and rerun the unit tests."
