#!/usr/bin/env bash
# run_table.sh <workload_dir> <build_dir> <out_dir> [cores=3] [sessions=3] [reps=5]
#
# Everything after "build and generate the workload", in one go, for the route table with ONE ROW PER REPETITION (README section 4):
#   1. picks the fastest PHYSICAL cores (bench_cores.py: measured speed, one logical cpu per core, cpu 0 avoided),
#   2. isolates them (sudo cset shield on the cores + their SMT siblings, which stay idle) when SHIELD=1, and pins every job to one of the cores,
#   3. checks cross-talk: the same three cases alone on one core vs on all chosen cores at the same time; above CROSSTALK_MAX (1.10) it falls back to ONE core,
#   4. measures the table, SESSIONS full passes (session s -> core s mod N, cases in a seeded random order), resumable,
#   5. merges the parts into table_reps.csv.gz / table_cells.csv.gz.
# The kernels are single-threaded: several cores mean several sessions at the same time, never a multithreaded run.
#
# Environment:  SHIELD=1 isolate with cset (needs sudo + cpuset)   GOVERNOR=1 set the `performance` governor on the chosen cores (needs root)   CROSSTALK_MAX=1.10
#               CASE_TIMEOUT=600 MEM_GB=6   COVER=0 skips the 96 `cover` cases   CPUS=3,5,7 forces the cores (skips the selection)
# Re-run the same command to resume. Send back: <out_dir>/run/table_reps.csv.gz, table_cells.csv.gz, meta.json, runlog.csv, check/*.log
set -euo pipefail
WL=${1:?workload_dir}; BUILD=${2:?build_dir}; OUT=${3:?out_dir}; CORES=${4:-3}; SESSIONS=${5:-3}; REPS=${6:-5}
HERE=$(cd "$(dirname "$0")" && pwd); PY=${PYTHON:-python3}; CROSSTALK_MAX=${CROSSTALK_MAX:-1.10}; mkdir -p "$OUT/check" "$OUT/run"
[ -x "$BUILD/tune_routes" ] || { echo "no $BUILD/tune_routes: build the repo first" >&2; exit 2; }
[ -f "$WL/manifest2.csv" ] || { echo "no $WL/manifest2.csv: generate the workload (scripts/gen_current_dataset.py $WL)" >&2; exit 2; }
SH=(); [ "${SHIELD:-0}" = 1 ] && SH=(--shield)
EXTRA=(--mem-gb "${MEM_GB:-6}" --case-timeout "${CASE_TIMEOUT:-600}"); [ "${COVER:-1}" = 0 ] && EXTRA+=(--cover-scales "")

select_cpus() {   # $1 = number of cores -> "primary_list siblings_list" on stdout, the ranking on stderr
  if [ -n "${CPUS:-}" ]; then echo "$CPUS $("$PY" "$HERE/bench_cores.py" siblings "$CPUS")"; else "$PY" "$HERE/bench_cores.py" select "$1"; fi
}
echo "== 1. cores"; read -r PRIMARY SIBLINGS < <(select_cpus "$CORES" 2> >(tee "$OUT/check/cores.log" >&2)); echo "primary: $PRIMARY   with SMT siblings: $SIBLINGS"
if [ "${GOVERNOR:-0}" = 1 ]; then IFS=, read -ra A <<< "$SIBLINGS"; for c in "${A[@]}"; do echo performance | sudo tee "/sys/devices/system/cpu/cpu$c/cpufreq/scaling_governor" >/dev/null || echo "cannot set the governor of cpu$c" >&2; done; fi
echo "== 2/3. cross-talk check on $CORES core(s)"
if [ "$CORES" -gt 1 ]; then
  "$PY" "$HERE/run_exp3.py" table-check --cases-dir "$WL" --build-dir "$BUILD" --out "$OUT/check" --cpus "$PRIMARY" --reps "$REPS" "${SH[@]}" 2>&1 | tee "$OUT/check/check.log" | tail -4
  GM=$(sed -n 's/.*geometric mean \([0-9.]*\).*/\1/p' "$OUT/check/check.log" | tail -1)
  if [ -n "$GM" ] && awk -v g="$GM" -v m="$CROSSTALK_MAX" 'BEGIN { exit !(g > m) }'; then
    echo "cross-talk $GM > $CROSSTALK_MAX: running on ONE core"; CORES=1; read -r PRIMARY SIBLINGS < <(select_cpus 1 2>/dev/null)
  fi
fi
echo "== 4. table: $SESSIONS sessions x $REPS repetitions on cores $PRIMARY"
"$PY" "$HERE/run_exp3.py" table --cases-dir "$WL" --build-dir "$BUILD" --out "$OUT/run" --cpus "$PRIMARY" --sessions "$SESSIONS" --reps "$REPS" "${SH[@]}" "${EXTRA[@]}"
echo "== 5. merge"
"$PY" "$HERE/merge_exp3.py" "$OUT/run"
echo "done. Send back: $OUT/run/table_reps.csv.gz $OUT/run/table_cells.csv.gz $OUT/run/meta.json $OUT/run/runlog.csv $OUT/check/*.log"
