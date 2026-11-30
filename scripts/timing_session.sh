#!/usr/bin/env bash
# timing_session.sh - ONE pinned timing session of the ablation arms (experiment 1c) on this machine, the way run_all.sh / the experiments time: the core chosen ONCE by bench_cores (timing_core.py,
# exported in LOGDS_TIMING_CPU), nothing else running (checked), one process per timed case (run_ablation_cpp.sh). The machine_constants.json of machine_sim/portable belongs to the hw.py experiments, NOT to this.
#   timing_session.sh <cases_dir> <split_dir> <out_dir> [variants="baseline studentok_notier gwall"] [splits="7 8 9"]
# Typical uses:   item 4 (thresholds refit):  variants="studentok_notier gwall"      class change / any decision change: variants="baseline studentok gateway"      then  scripts/refit_thresholds.sh
# Env: TUNE_ROUTES (binary, default /tmp/cfg_new/tune_routes), PY (python, default /tmp/pt_env/bin/python), SHIELD=1 / GOVERNOR=1 as in run_exp3.sh.  Run it twice: two agreeing sessions before a change counts as an improvement.
set -euo pipefail
CASES=$1; SPL=$2; OUT=$3; VARIANTS=${4:-"baseline studentok_notier gwall"}; SPLITS=${5:-"7 8 9"}
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"; PY="${PY:-/tmp/pt_env/bin/python}"
export TUNE_ROUTES=${TUNE_ROUTES:-/tmp/cfg_new/tune_routes}
[ -x "$TUNE_ROUTES" ] || { echo "no tune_routes at $TUNE_ROUTES (build it first, on another core, BEFORE the session)" >&2; exit 1; }
busy=$(pgrep -a -f 'make |cc1plus|ld |valgrind|callgrind|cmake|pytest|python.*(fit_|train_|probegen|calibrate)' | grep -v "$$" | grep -v timing_session || true)
[ -z "$busy" ] || { echo "something else is running: no timing (the protocol discards such sessions):"; echo "$busy"; exit 1; }
export PYTHONPATH="$HERE/../python:${PYTHONPATH:-}"
CORE=$("$PY" -I -c "import sys; sys.path.insert(0,'$HERE/../python'); from logds.AGREE.train_models.cost_model.kernel_descriptors import timing_core as t; print(t.cpu(None))")
export LOGDS_TIMING_CPU=$CORE
echo "timing core $CORE; variants: $VARIANTS; splits: $SPLITS; out: $OUT"
mkdir -p "$OUT"; date -u +"session start %FT%TZ" > "$OUT/session.txt"; echo "core $CORE" >> "$OUT/session.txt"; "$TUNE_ROUTES" fingerprint >> "$OUT/session.txt" 2>&1 || true
ONLY="$VARIANTS" "$HERE/run_ablation_cpp.sh" "$CASES" "$SPL" "$OUT" "$CORE" "$SPLITS"
date -u +"session end %FT%TZ" >> "$OUT/session.txt"
