#!/usr/bin/env bash
# [WORKLOAD=thin|all|exp3|dir] run_table.sh <workload_dir> <build_dir> <out_dir> [cores=3] [sessions=3] [reps=5]
#
# WHICH TENSORS (the workload is generated into <workload_dir> when it has no manifest2.csv yet; deterministic, so the same on every machine):
#   thin (default)  experiments 2 (1b / 1c): python/logds/AGREE/data_gen/gen_current_dataset.py = python/logds/AGREE/data_gen/gen_workloads.py --max-nnz 2600 --seed 20261103 --R 16, the 507 cases of data/workloads/current_cases.txt (the ORIGINAL
#                   configuration of the branch start, verified byte-identical: sha256 against data/route_tree/1c_config_A/wl_thin.sha256). Needs numpy.
#   all             the same generator without the thinning: the full 1385-case grid.
#   exp3            experiment 3 (1d): the exact tensors of the 36 experiment-3 cases (gen_experiments.py --suite einsum, then make_exp3_cases.py). Needs numpy, torch, pyyaml (as gen_experiments.py).
#   dir             use <workload_dir> as it is (any directory with a manifest2.csv + operand files).
#   EXP_DIR=experiments is where the exp3 generator writes / reads (WORKLOAD=exp3 only).
#
# Everything after "build and generate the workload", in one go, for the route table with ONE ROW PER REPETITION (README section 4):
#   1. picks the fastest PHYSICAL cores (bench_cores.py: measured speed, one logical cpu per core, cpu 0 avoided),
#   2. isolates them (the cores + their SMT siblings, which stay idle, are taken away from the rest of the system: systemd AllowedCPUs on cgroup v2, else cset; SHIELD_BACKEND=systemd|cset) when SHIELD=1, and pins every job to one of the cores,
#   3. checks cross-talk: the same three cases alone on one core vs on all chosen cores at the same time; above CROSSTALK_MAX (1.10) it falls back to ONE core,
#   4. measures the table, SESSIONS full passes (session s -> core s mod N, cases in a seeded random order), resumable,
#   5. merges the parts into table_reps.csv.gz / table_cells.csv.gz.
# The kernels are single-threaded: several cores mean several sessions at the same time, never a multithreaded run.
#
# Environment:  SHIELD=1 isolate with cset (needs sudo + cpuset)   GOVERNOR=1 set the `performance` governor on the chosen cores (needs root)   CROSSTALK_MAX=1.10
#               CASE_TIMEOUT=600 MEM_GB=6   COVER=0 skips the 96 `cover` cases   CPUS=3,5,7 forces the cores (skips the selection)
# Re-run the same command to resume. Send back: <out_dir>/run/table_reps.csv.gz, table_cells.csv.gz, meta.json, runlog.csv, check/*.log
set -euo pipefail
export PYTHONPATH="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)/python${PYTHONPATH:+:$PYTHONPATH}"   # the logds package of this checkout (no install needed)
WL=${1:?workload_dir}; BUILD=${2:?build_dir}; OUT=${3:?out_dir}; CORES=${4:-3}; SESSIONS=${5:-3}; REPS=${6:-5}
HERE=$(cd "$(dirname "$0")" && pwd); PY=${PYTHON:-python3}; CROSSTALK_MAX=${CROSSTALK_MAX:-1.10}; mkdir -p "$OUT/check" "$OUT/run"
# the timed kernels are single-threaded: MKL / OpenMP must not start their own thread pools (spinning threads pinned to one core slow every MKL call down)
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-1} MKL_NUM_THREADS=${MKL_NUM_THREADS:-1} MKL_DYNAMIC=${MKL_DYNAMIC:-FALSE} MKL_THREADING_LAYER=${MKL_THREADING_LAYER:-SEQUENTIAL}
# preflight: every Python module the whole run needs, checked BEFORE hours of measuring (merge_exp3.py needs pandas at the very end)
NEED="numpy pandas"; case "${WORKLOAD:-thin}" in thin|all) NEED="$NEED scipy tqdm" ;; exp3) NEED="$NEED yaml torch" ;; esac
"$PY" - $NEED <<'PYEOF' || { echo "install the missing modules (PYTHON=$PY):  $PY -m pip install -r $(cd "$HERE/../.." && pwd)/requirements.txt" >&2; exit 2; }
import importlib.util, sys
miss = [m for m in sys.argv[1:] if importlib.util.find_spec(m) is None]
if miss: print('missing Python modules:', ', '.join({'yaml': 'PyYAML (yaml)'}.get(m, m) for m in miss), file=sys.stderr); sys.exit(1)
PYEOF
[ -x "$BUILD/tune_routes" ] || { echo "no $BUILD/tune_routes: build the repo first" >&2; exit 2; }
REPO=$(cd "$HERE/../.." && pwd); WORKLOAD=${WORKLOAD:-thin}
if [ ! -f "$WL/manifest2.csv" ]; then
  case "$WORKLOAD" in
    thin) echo "== 0. generating the thin workload (experiments 2) into $WL"; "$PY" -m logds.AGREE.data_gen.gen_current_dataset "$WL" --workers "${GEN_WORKERS:-4}"
          (cd "$WL" && sha256sum -c --quiet "$REPO/data/route_tree/1c_config_A/wl_thin.sha256") || { echo "the generated workload differs from the reference (wl_thin.sha256)" >&2; exit 2; } ;;
    all)  echo "== 0. generating the full grid into $WL"; "$PY" -m logds.AGREE.data_gen.gen_current_dataset "$WL" --workers "${GEN_WORKERS:-4}" --all ;;
    exp3) EXPD=${EXP_DIR:-$OUT/experiments}; echo "== 0. generating the experiment-3 tensors into $EXPD, cases into $WL"
          [ -f "$EXPD/einsum.yaml" ] || "$PY" -m logds.AGREE.data_gen.gen_experiments --out "$EXPD" --suite einsum
          "$PY" -m logds.AGREE.data_gen.make_exp3_cases --exp "$EXPD" --out "$WL" ;;
    dir)  echo "no $WL/manifest2.csv" >&2; exit 2 ;;
    *)    echo "WORKLOAD must be thin, all, exp3 or dir" >&2; exit 2 ;;
  esac
fi
echo "workload: $WORKLOAD ($WL, $(($(wc -l < "$WL/manifest2.csv") - 1)) cases)"
# sudo is needed for SHIELD / GOVERNOR: ask for the password ONCE now and keep the timestamp alive (no prompt in the middle of a run; no need to run this script as root)
SUDO_KEEP=
if [ "${SHIELD:-0}" = 1 ] || [ "${GOVERNOR:-0}" = 1 ]; then
  if [ "$(id -u)" != 0 ]; then sudo -v && { P=$$; while kill -0 "$P" 2>/dev/null; do sudo -n true 2>/dev/null; sleep 45; done & SUDO_KEEP=$!; }; fi
fi
SH=(); [ "${SHIELD:-0}" = 1 ] && SH=(--shield)
EXTRA=(--mem-gb "${MEM_GB:-6}" --case-timeout "${CASE_TIMEOUT:-600}"); [ "${COVER:-1}" = 0 ] && EXTRA+=(--cover-scales "")

select_cpus() {   # $1 = number of cores -> "primary_list siblings_list" on stdout, the ranking on stderr
  if [ -n "${CPUS:-}" ]; then echo "$CPUS $("$PY" -m logds.AGREE.experiments.commons.bench_cores siblings "$CPUS")"; else "$PY" -m logds.AGREE.experiments.commons.bench_cores select "$1"; fi
}
echo "== 1. cores"; read -r PRIMARY SIBLINGS < <(select_cpus "$CORES" 2> >(tee "$OUT/check/cores.log" >&2)); echo "primary: $PRIMARY   with SMT siblings: $SIBLINGS"
GOVSAVE=()
restore_governor() { for e in "${GOVSAVE[@]}"; do echo "${e#*:}" | sudo tee "/sys/devices/system/cpu/cpu${e%%:*}/cpufreq/scaling_governor" >/dev/null 2>&1 || true; done; }
if [ "${GOVERNOR:-0}" = 1 ]; then
  trap restore_governor EXIT   # the previous governors come back when the script ends (also on error / Ctrl-C)
  IFS=, read -ra A <<< "$SIBLINGS"
  for c in "${A[@]}"; do g=/sys/devices/system/cpu/cpu$c/cpufreq/scaling_governor; [ -f "$g" ] || { echo "cpu$c: no cpufreq (nothing to set)" >&2; continue; }
    GOVSAVE+=("$c:$(cat "$g")"); echo performance | sudo tee "$g" >/dev/null || echo "cannot set the governor of cpu$c" >&2; done
  echo "governor: performance on $SIBLINGS (was: ${GOVSAVE[*]:-n/a})"
fi
echo "== 2/3. cross-talk check on $CORES core(s)"
if [ "$CORES" -gt 1 ]; then
  "$PY" -m logds.AGREE.experiments.exp3.run_experiment3 table-check --cases-dir "$WL" --build-dir "$BUILD" --out "$OUT/check" --cpus "$PRIMARY" --reps "$REPS" "${SH[@]}" > "$OUT/check/check.log" 2>&1 \
    || { echo "the cross-talk check failed; its output ($OUT/check/check.log):" >&2; tail -25 "$OUT/check/check.log" >&2; exit 1; }
  tail -4 "$OUT/check/check.log"
  GM=$(sed -n 's/.*geometric mean \([0-9.]*\).*/\1/p' "$OUT/check/check.log" | tail -1)
  if [ -n "$GM" ] && awk -v g="$GM" -v m="$CROSSTALK_MAX" 'BEGIN { exit !(g > m) }'; then
    echo "cross-talk $GM > $CROSSTALK_MAX: running on ONE core"; CORES=1; read -r PRIMARY SIBLINGS < <(select_cpus 1 2>/dev/null)
  fi
fi
echo "== 4. table: $SESSIONS sessions x $REPS repetitions on cores $PRIMARY"
"$PY" -m logds.AGREE.experiments.exp3.run_experiment3 table --cases-dir "$WL" --build-dir "$BUILD" --out "$OUT/run" --cpus "$PRIMARY" --sessions "$SESSIONS" --reps "$REPS" "${SH[@]}" "${EXTRA[@]}"
echo "== 5. merge"
"$PY" -m logds.AGREE.experiments.exp3.reports.merge_exp3 "$OUT/run"
echo "done. Send back: $OUT/run/table_reps.csv.gz $OUT/run/table_cells.csv.gz $OUT/run/meta.json $OUT/run/runlog.csv $OUT/check/*.log"
