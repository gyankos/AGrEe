#!/usr/bin/env bash
# run_sessions.sh <cases_dir> <out_dir> <session> [core=0] [tune_routes=/tmp/cfg_avx2/tune_routes]
# One SESSION = one full measurement pass of the route table (the settings of the table of configuration A: reps 5, native binding, streamed + dense/coo deliveries,
# forward + backward, one process per case, 5 GB / 120 s per case), ON ONE CORE, into <out_dir>/s<session>/<case>.csv: ONE ROW PER REPETITION (ms, rep_idx) with the session id on every row (--rep-rows 1 --session S).
# The spread, the outliers and the between-session offsets are derived from these repeated rows by the consumer (meta.py cells()); nothing is pre-summarised. Resumable: a case with a part file is skipped.
# The order of the families is rotated with the session number so that a drift of the machine over the run does not always hit the same family; the 96 `cover` cases are appended at the end.
# The q.* layout columns are written by the tune_routes of this commit. Nothing else may run on the timing core, and nothing may be built meanwhile. `merge_sessions.py` joins the parts.
set -uo pipefail
WL=${1:?cases_dir}; OUT=${2:?out_dir}; S=${3:?session}; CORE=${4:-0}; TR=${5:-/tmp/cfg_avx2/tune_routes}
export LD_LIBRARY_PATH=${MKL_LIB:-/tmp/pt_env/lib}:${LD_LIBRARY_PATH:-}; mkdir -p "$OUT"; P="$OUT/s$S"; T="$OUT/unused_s$S.csv"; LOG="$OUT/session_$S.log"
FAM=(batched chain3 star triangle outer2); N=${#FAM[@]}
echo "session $S start $(date -Is) core $CORE host $(hostname) $(grep -m1 'model name' /proc/cpuinfo | cut -d: -f2)" >> "$LOG"
for ((i = 0; i < N; i++)); do
  f=${FAM[$(((i + S - 1) % N))]}
  echo "$(date -Is) family $f load $(cut -d' ' -f1-3 /proc/loadavg) mhz $(grep -m1 'cpu MHz' /proc/cpuinfo | cut -d: -f2)" >> "$LOG"
  taskset -c "$CORE" "$TR" measure "$WL" "$T" --only "$f" --rep-rows 1 --session "$S" --parts-dir "$P" --reps 5 --bind native --wants dense,coo --stream 1 --isolate 1 --mem-limit-gb 5 --case-timeout 120 >> "$LOG" 2>&1
done
echo "$(date -Is) cover" >> "$LOG"
taskset -c "$CORE" "$TR" cover "$T" --parts-dir "$P" --rep-rows 1 --session "$S" --scales 1,2,4,8 --densities 0.5,1,2 --bind native --reps 5 >> "$LOG" 2>&1
echo "session $S done $(date -Is)" >> "$LOG"
