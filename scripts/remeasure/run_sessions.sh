#!/usr/bin/env bash
# run_sessions.sh <cases_dir> <out_dir> <session> [core=0] [tune_routes=/tmp/cfg_avx2/tune_routes]
# One SESSION = one full measurement pass of the route table (the settings of the table of configuration A: reps 5, native binding, streamed + dense/coo deliveries,
# forward + backward, one process per case, 5 GB / 120 s per case), into <out_dir>/table_s<session>.csv, ON ONE CORE. It is resumable: a case already in the table is skipped (re-run the same command).
# The order of the families is rotated with the session number so that a drift of the machine over the run does not always hit the same family; the 96 `cover` cases are appended at the end.
# Spread columns (ms_q25 ms_q75 ms_min ms_max ms_mad reps_done) and the q.* layout columns are written by the tune_routes of this commit. Nothing else may run on the timing core, and nothing may be built meanwhile.
set -uo pipefail
WL=${1:?cases_dir}; OUT=${2:?out_dir}; S=${3:?session}; CORE=${4:-0}; TR=${5:-/tmp/cfg_avx2/tune_routes}
export LD_LIBRARY_PATH=${MKL_LIB:-/tmp/pt_env/lib}:${LD_LIBRARY_PATH:-}; mkdir -p "$OUT"; T="$OUT/table_s$S.csv"; LOG="$OUT/session_$S.log"
FAM=(batched chain3 star triangle outer2); N=${#FAM[@]}
echo "session $S start $(date -Is) core $CORE host $(hostname) $(grep -m1 'model name' /proc/cpuinfo | cut -d: -f2)" >> "$LOG"
for ((i = 0; i < N; i++)); do
  f=${FAM[$(((i + S - 1) % N))]}
  echo "$(date -Is) family $f load $(cut -d' ' -f1-3 /proc/loadavg) mhz $(grep -m1 'cpu MHz' /proc/cpuinfo | cut -d: -f2)" >> "$LOG"
  taskset -c "$CORE" "$TR" measure "$WL" "$T" --only "$f" --reps 5 --bind native --wants dense,coo --stream 1 --isolate 1 --mem-limit-gb 5 --case-timeout 120 >> "$LOG" 2>&1
done
echo "$(date -Is) cover" >> "$LOG"
taskset -c "$CORE" "$TR" cover "$T" --scales 1,2,4,8 --densities 0.5,1,2 --bind native --reps 5 >> "$LOG" 2>&1
echo "session $S done $(date -Is)" >> "$LOG"
