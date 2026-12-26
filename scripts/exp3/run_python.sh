#!/usr/bin/env bash
# [WORKLOAD=thin|exp3] run_python.sh <workload_dir|experiments_dir> <out_dir> [cores=3] [sessions=3]
#
# The PYTHON counterpart of the route table (what the optional gate and the "where are we heading" comparison need), measured with the same core handling as run_table.sh
# (fastest physical cores, pinned, SHIELD=1 / GOVERNOR=1 / CPUS=... as there). One thread (OMP / MKL = 1, torch.set_num_threads(1)); sessions run at the same time, one per core.
#
#   WORKLOAD=thin (default)  <workload_dir> = the directory of run_table.sh (needs its *.ref.*.npy reference files, which gen_current_dataset.py writes):
#        python/logds/AGREE/experiments/exp1bc/scale_python3.py = every Python route (torch CSR / torch dense / scipy CSR / torch.einsum) timed FROM THE SAME COO input of the C++ call, conversions charged;
#        columns py_best_tot / einsum_tot + the MAD of each. FORWARD pass only (the script has no backward). One CSV per session: <out>/py3_s<k>.csv.   Needs numpy, scipy, torch.
#   WORKLOAD=exp3            <workload_dir> = the `experiments` directory (gen_experiments.py --suite einsum; run_table.sh WORKLOAD=exp3 writes it to <out>/experiments):
#        run_experiment3.py e2e --arms python = the hand-written PyTorch variants of the 36 cases (python/logds/AGREE/experiments/commons/bench_yaml.py --hand, forward + backward as in experiment 3), one row per
#        (case, rep, session). Needs the built bench_yaml (for the case list) and torch + pyyaml in PYTHON_BIN.
# Environment:  SHIELD=1 GOVERNOR=1 CPUS=3,5,7 (as run_table.sh)   PYTHON_BIN=python3 (the interpreter WITH torch)   REPS=3 (exp3 only)   BUILD=<build dir> (exp3 only, default ./build)
# Re-run to resume (a finished session / part is skipped).  The end of the run merges everything (merge_python.py, also runnable by hand): send back python_thin.csv.gz + python_thin_cells.csv.gz (thin) or python_exp3.csv.gz + python_exp3_cells.csv.gz (exp3), plus python_env.txt, cores.log, runlog.csv.
set -euo pipefail
export PYTHONPATH="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)/python${PYTHONPATH:+:$PYTHONPATH}"   # the logds package of this checkout (no install needed)
WL=${1:?workload_dir or experiments_dir}; OUT=${2:?out_dir}; CORES=${3:-3}; SESSIONS=${4:-3}
HERE=$(cd "$(dirname "$0")" && pwd); PY=${PYTHON:-python3}; PYB=${PYTHON_BIN:-python3}; WORKLOAD=${WORKLOAD:-thin}; mkdir -p "$OUT"
"$PYB" - > "$OUT/python_env.txt" <<'PYEOF' || { echo "the interpreter needs numpy, scipy and torch (PYTHON_BIN=...)" >&2; exit 2; }
import sys, platform, numpy, scipy, torch
print(sys.version.split()[0], platform.platform(), 'numpy', numpy.__version__, 'scipy', scipy.__version__, 'torch', torch.__version__, 'threads', torch.get_num_threads())
PYEOF
cat "$OUT/python_env.txt"
# sudo is needed for SHIELD / GOVERNOR: ask for the password ONCE now and keep the timestamp alive (no prompt in the middle of a run; no need to run this script as root)
SUDO_KEEP=
if [ "${SHIELD:-0}" = 1 ] || [ "${GOVERNOR:-0}" = 1 ]; then
  if [ "$(id -u)" != 0 ]; then sudo -v && { P=$$; while kill -0 "$P" 2>/dev/null; do sudo -n true 2>/dev/null; sleep 45; done & SUDO_KEEP=$!; }; fi
fi
GOVSAVE=(); restore_governor() { for e in "${GOVSAVE[@]}"; do echo "${e#*:}" | sudo tee "/sys/devices/system/cpu/cpu${e%%:*}/cpufreq/scaling_governor" >/dev/null 2>&1 || true; done; }
if [ -n "${CPUS:-}" ]; then PRIMARY=$CPUS; SIBLINGS=$("$PY" -m logds.AGREE.experiments.commons.bench_cores siblings "$CPUS"); else read -r PRIMARY SIBLINGS < <("$PY" -m logds.AGREE.experiments.commons.bench_cores select "$CORES" 2> >(tee "$OUT/cores.log" >&2)); fi
echo "primary: $PRIMARY   with SMT siblings: $SIBLINGS"
if [ "${GOVERNOR:-0}" = 1 ]; then trap restore_governor EXIT; IFS=, read -ra A <<< "$SIBLINGS"
  for c in "${A[@]}"; do g=/sys/devices/system/cpu/cpu$c/cpufreq/scaling_governor; [ -f "$g" ] || continue; GOVSAVE+=("$c:$(cat "$g")"); echo performance | sudo tee "$g" >/dev/null || echo "cannot set the governor of cpu$c" >&2; done; fi
SHIELDED=0; [ "${SHIELD:-0}" = 1 ] && SHIELDED=1
if [ "$WORKLOAD" = exp3 ]; then
  BUILD=${BUILD:-build}; [ -x "$BUILD/bench_yaml" ] || { echo "no $BUILD/bench_yaml (BUILD=...)" >&2; exit 2; }
  SH=(); [ $SHIELDED = 1 ] && SH=(--shield)
  "$PY" -m logds.AGREE.experiments.exp3.run_experiment3 e2e --build-dir "$BUILD" --config "$WL/einsum.yaml" --out "$OUT" --cpus "$PRIMARY" --sessions "$SESSIONS" --reps "${REPS:-3}" --arms python --python "$PYB" "${SH[@]}"
  "$PY" -m logds.AGREE.experiments.exp3.reports.merge_python "$OUT"; exit 0
fi
[ -f "$WL/manifest2.csv" ] || { echo "no $WL/manifest2.csv (run_table.sh generates it)" >&2; exit 2; }
if [ $SHIELDED = 1 ]; then "$PY" -m logds.AGREE.experiments.commons.bench_cores shield-only "$SIBLINGS" || exit 1; trap '"$PY" -m logds.AGREE.experiments.commons.bench_cores release; restore_governor' EXIT; fi
IFS=, read -ra P <<< "$PRIMARY"; PIDS=()
for ((s = 0; s < SESSIONS; s++)); do
  cpu=${P[$((s % ${#P[@]}))]}; csv="$OUT/py3_s$s.csv"
  [ -f "$csv.done" ] && { echo "session $s: done"; continue; }
  # sessions beyond the number of cores wait for the core to be free: run them in rounds
  ( "$PY" -m logds.AGREE.experiments.commons.bench_cores run $([ $SHIELDED = 1 ] && echo --shielded) "$cpu" -- "$PYB" -m logds.AGREE.experiments.exp1bc.scale_python3 "$WL" --csv "$csv.tmp" ${PY_ONLY:+--only "$PY_ONLY"} \
      && mv "$csv.tmp" "$csv" && touch "$csv.done" ) &
  PIDS+=($!); if [ ${#PIDS[@]} -ge ${#P[@]} ]; then wait "${PIDS[@]}"; PIDS=(); fi
done
[ ${#PIDS[@]} -gt 0 ] && wait "${PIDS[@]}"
echo "done: $(ls "$OUT"/py3_s*.csv 2>/dev/null | wc -l) session file(s) in $OUT"
"$PY" -m logds.AGREE.experiments.exp3.reports.merge_python "$OUT"
