#!/usr/bin/env bash
# calibrate -> compose -> validate, in one go. Run from anywhere inside the repository on an otherwise idle machine, nothing building.
#   run_all.sh [--quick] [--core N|auto] [--shield] [--governor] [--build DIR]      (options are passed to calibrate_machine.py and validate_machine.py)
# Outputs (in the current directory): machine_constants.json  machine_composed.txt  validation_report.json  validation.log  machine_constants_dram_probe.txt (raw DRAM pairs, when root is available)
# The core is chosen ONCE (bench_cores) and reused by both steps; build = --build DIR or $LOGDS_BUILD (required, no default); compiler = the one the CMake build DIR was configured with (-DCMAKE_CXX_COMPILER=icpx ...): the probes are the target probe_machine of the main CMakeLists.txt.
set -euo pipefail
# SHIELD=1 / GOVERNOR=1 in the environment work as in scripts/exp3/run_table.sh (isolate the core + SMT siblings; performance governor on them, restored at the end)
# sudo once, up front, and keep the timestamp alive (no password prompt in the middle of a run)
if [ "${SHIELD:-0}" = 1 ] || [ "${GOVERNOR:-0}" = 1 ] || [[ " $* " == *" --shield "* ]] || [[ " $* " == *" --governor "* ]]; then
  if [ "$(id -u)" != 0 ]; then sudo -v && { P=$$; while kill -0 "$P" 2>/dev/null; do sudo -n true 2>/dev/null; sleep 45; done & }; fi
fi
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"; PY="${PY:-/tmp/pt_env/bin/python}"
quick=(); common=()
while [ $# -gt 0 ]; do case "$1" in --quick) quick=(--quick); shift;; --core|--build) common+=("$1" "$2"); shift 2;; --shield|--governor) common+=("$1"); shift;; *) echo "unknown option $1" >&2; exit 2;; esac; done
"$PY" -I "$HERE/calibrate_machine.py" --out machine_constants.json "${quick[@]}" ${common[@]+"${common[@]}"}
cpu=$(python3 -c "import json;print(json.load(open('machine_constants.json'))['meta']['core'])"); export LOGDS_TIMING_CPU="$cpu"      # same core for the validation
"$PY" -I "$HERE/build_machine.py" --constants machine_constants.json --code | tee machine_composed.txt >/dev/null
"$PY" -I "$HERE/validate_machine.py" --constants machine_constants.json --out validation_report.json "${quick[@]}" ${common[@]+"${common[@]}"} 2>&1 | tee validation.log | tail -14
echo "send back: machine_constants.json validation_report.json (validation.log optional)"
