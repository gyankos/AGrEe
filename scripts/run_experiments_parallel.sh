#!/usr/bin/env bash
# run_experiments_parallel.sh - the experiments of run_experiments.sh spread over many cores (one timing core per worker).
#
#   scripts/run_experiments_parallel.sh [options]
#     --workers N          number of timing workers, each pinned to its own core            (default: cores/2, at least 1)
#     --core-step K        use cores 0,K,2K,... (K=2 skips the hyper-thread sibling on most Intel boxes; check `lscpu -e`)  (default 2)
#     --build-cores N      cores used to compile, BEFORE any timing starts                    (default all)
#     --build-dir DIR      CMake build tree                                                   (default build_exp)
#     --mkl-root DIR       prefix with include/mkl.h and lib/libmkl_rt.so[.3]                  (default $MKLROOT, else /opt/intel/oneapi/mkl/latest, else /tmp/pt_env)
#     --python PY          python with torch + numpy + pyyaml                                  (default python3)
#     --suites LIST        jit, jit_memory, einsum                                             (default all three)
#     --engines LIST       legacy,cold,auto,auto_bound,auto_prev,auto_bound_open,auto_prior,auto_bound_prior,auto_bound_open_prior
#                                                                                              (default legacy,cold,auto,auto_bound,auto_bound_open)
#     --prior FILE         learned prior JSON (needed by the *_prior engines)                  (default data/structural_dataset/learned_prior.json if present)
#     --reps N             repetitions per case, each in its own process                       (default 5)
#     --quick              smoke-test grid
#     --no-build | --no-gen | --no-python | --no-cpp
#     --exp-dir DIR        generated experiments                                               (default experiments)
#     --out DIR            results                                                             (default results/<timestamp>)
#
# Timing quality: every job runs ALL engines and the Python variants of one (case, rep) back to back on ONE core, so the engines of a row are compared under
# the same load. Running many workers at once shares the memory bandwidth and the last-level cache, which inflates the large cases: use workers <= cores/2
# (the default) and compare rows only inside the same run. For headline numbers of the biggest shapes re-run them with --workers 1.
# Every worker writes its own CSV (no concurrent appends); they are merged at the end into OUT/all.csv with the same schema as run_experiments.sh.
set -euo pipefail
export PYTHONPATH="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/python${PYTHONPATH:+:$PYTHONPATH}"   # the logds package of this checkout (no install needed)
cd "$(dirname "$0")/.."
NCPU=$(nproc --all 2>/dev/null || echo 2)
WORKERS=$(( NCPU / 2 )); [ $WORKERS -ge 1 ] || WORKERS=1
STEP=2; BCORES=$NCPU; BUILD=build_exp; PY=python3; SUITES=jit,jit_memory,einsum
ENGINES=legacy,cold,auto,auto_bound,auto_bound_open; REPS=5; QUICK=""; OUT=""; EXP=experiments
PRIOR=""; [ -f data/structural_dataset/learned_prior.json ] && PRIOR=data/structural_dataset/learned_prior.json
MKL="${MKLROOT:-}"; [ -n "$MKL" ] || { for d in /opt/intel/oneapi/mkl/latest /tmp/pt_env; do [ -f "$d/include/mkl.h" ] && MKL=$d && break; done; }
DO_BUILD=1; DO_GEN=1; DO_CPP=1; DO_PY=1
while [ $# -gt 0 ]; do case "$1" in
  --workers) WORKERS=$2; shift 2;; --core-step) STEP=$2; shift 2;; --build-cores) BCORES=$2; shift 2;; --build-dir) BUILD=$2; shift 2;;
  --mkl-root) MKL=$2; shift 2;; --python) PY=$2; shift 2;; --suites) SUITES=$2; shift 2;; --engines) ENGINES=$2; shift 2;; --prior) PRIOR=$2; shift 2;;
  --reps) REPS=$2; shift 2;; --quick) QUICK=--quick; shift;; --out) OUT=$2; shift 2;; --exp-dir) EXP=$2; shift 2;; --no-build) DO_BUILD=0; shift;; --no-gen) DO_GEN=0; shift;;
  --no-python) DO_PY=0; shift;; --no-cpp) DO_CPP=0; shift;; -h|--help) sed -n 2,24p "$0"; exit 0;; *) echo "unknown option $1" >&2; exit 2;; esac; done
[ -n "$OUT" ] || OUT=results/$(date +%Y%m%d_%H%M%S)
mkdir -p "$OUT/parts"
[ $(( (WORKERS - 1) * STEP )) -lt "$NCPU" ] || { echo "workers=$WORKERS with core-step=$STEP needs more than $NCPU cores; lower one of them" >&2; exit 2; }
case ",$ENGINES," in *prior*) [ -f "$PRIOR" ] || { echo "the *_prior engines need --prior FILE" >&2; exit 2; };; esac

if [ $DO_BUILD = 1 ]; then
  [ -n "$MKL" ] || { echo "MKL not found: install oneAPI MKL (see README, scripts/bootstrap_deps.sh --with-mkl) or pass --mkl-root" >&2; exit 2; }
  MKLLIB=$(ls "$MKL"/lib/libmkl_rt.so* "$MKL"/lib/intel64/libmkl_rt.so* 2>/dev/null | head -1)
  cmake -S . -B "$BUILD" -DCMAKE_BUILD_TYPE=Release -DLOGDS_BLAS=MKL -DLOGDS_MKL_ROOT="$MKL" -DLOGDS_BLAS_INCLUDE_DIR="$MKL/include" \
      -DLOGDS_BLAS_LIBRARY="$MKLLIB" -DLOGDS_OPENMP=OFF -DLOGDS_MARCH_NATIVE=OFF -DLOGDS_WITH_TORCH=OFF -DLOGDS_BUILD_EXAMPLES=ON -DLOGDS_BUILD_TESTS=OFF > "$OUT/cmake.log" 2>&1
  cmake --build "$BUILD" --target bench_yaml -j"$BCORES" > "$OUT/build.log" 2>&1 || { tail -30 "$OUT/build.log"; exit 1; }
fi
[ -x "$BUILD/bench_yaml" ] || { echo "$BUILD/bench_yaml missing (build first)" >&2; exit 1; }
[ $DO_GEN = 1 ] && "$PY" -m logds.AGREE.data_gen.gen_experiments --out "$EXP" $QUICK --suite all 2>&1 | tail -1
[ -z "$MKL" ] || export LD_LIBRARY_PATH="$MKL/lib:$MKL/lib/intel64:${LD_LIBRARY_PATH:-}"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1   # 1 thread per job, as in the reference runs

# Ctrl-C / SIGTERM stops EVERYTHING in one shot: background workers ignore SIGINT in a non-interactive shell, so the parent kills the whole process tree itself.
# From another terminal:  kill $(cat OUT/pid)   (the pid is written there)
echo $$ > "$OUT/pid"
killtree() { local c; for c in $(pgrep -P "$1" 2>/dev/null); do killtree "$c"; done; kill -TERM "$1" 2>/dev/null || true; }
abort() { trap - INT TERM; echo; echo "aborting: killing all workers (partial CSVs stay in $OUT/parts)"; killtree $$; exit 130; }
trap abort INT TERM

# job list: "suite|case|rep"; reps are the OUTER loop so that a partial run still has complete repetitions
JOBS="$OUT/jobs.txt"; : > "$JOBS"
for rep in $(seq 1 "$REPS"); do for s in ${SUITES//,/ }; do
  cfg="$EXP/$s.yaml"; [ -f "$cfg" ] || { echo "missing $cfg" >&2; continue; }
  for c in $("$BUILD/bench_yaml" --config "$cfg" --list); do echo "$s|$c|$rep" >> "$JOBS"; done
done; done
NJ=$(wc -l < "$JOBS"); echo "$NJ jobs on $WORKERS workers (cores 0,$STEP,... step $STEP), $REPS reps, engines $ENGINES"

run_job() {   # $1 core  $2 "suite|case|rep"  $3 worker
  local core=$1 s c rep w=$3; IFS='|' read -r s c rep <<< "$2"
  local cfg="$EXP/$s.yaml" part="$OUT/parts/w$w"
  if [ $DO_CPP = 1 ]; then for eng in ${ENGINES//,/ }; do
    local e=$eng flag=""
    case "$eng" in auto_prev) e=auto; flag=--no-meta-gate;; cold) e=auto; flag=--cold;; auto_bound) e=auto; flag=--sparse-inputs;;
      auto_prior) e=auto; flag="--prior $PRIOR";; auto_bound_prior) e=auto; flag="--sparse-inputs --prior $PRIOR";;
      auto_bound_open) e=auto; flag="--sparse-inputs --open-gate";; auto_bound_open_prior) e=auto; flag="--sparse-inputs --open-gate --prior $PRIOR";; esac
    taskset -c "$core" "$BUILD/bench_yaml" --config "$cfg" --case "$c" --impl std --engine "$e" $flag --variant jit --csv "$part.cpp.csv" 2>/dev/null \
      || echo "skipped std $eng $c" >> "$OUT/skipped.txt"
  done; fi
  if [ $DO_PY = 1 ]; then
    local hand=""; [ "$s" = einsum ] && hand="--hand --variants none"
    taskset -c "$core" "$PY" -m logds.AGREE.experiments.commons.bench_yaml --config "$cfg" --case "$c" $hand --csv "$part.py.csv" > /dev/null 2>&1 || echo "skipped python $c" >> "$OUT/skipped.txt"
  fi
}

# static round-robin queues, one per core; the heaviest cases (largest n) are spread because the list is ordered by case
pids=()
for w in $(seq 0 $((WORKERS - 1))); do
  core=$((w * STEP))
  ( i=0; while IFS= read -r job; do
      if [ $((i % WORKERS)) -eq $w ]; then run_job "$core" "$job" "$w"; echo "w$w done $job" >> "$OUT/progress.log"; fi; i=$((i + 1))
    done < "$JOBS" ) &
  pids+=($!)
done
( while kill -0 "${pids[0]}" 2>/dev/null; do sleep 60; echo "$(date +%T) $(wc -l < "$OUT/progress.log" 2>/dev/null || echo 0)/$NJ jobs"; done ) &
mon=$!
fail=0; for p in "${pids[@]}"; do wait "$p" || fail=1; done; kill "$mon" 2>/dev/null || true
trap - INT TERM

# merge: same schema as run_experiments.sh (header once, one row per measurement)
merge() { local out=$1; shift; local first=1; for f in "$@"; do [ -s "$f" ] || continue; if [ $first = 1 ]; then cat "$f"; first=0; else tail -n +2 "$f"; fi; done > "$out"; }
merge "$OUT/cpp.csv" "$OUT"/parts/w*.cpp.csv
merge "$OUT/python.csv" "$OUT"/parts/w*.py.csv
merge "$OUT/all.csv" "$OUT/cpp.csv" "$OUT/python.csv"
echo "results: $OUT/all.csv  ($(($(wc -l < "$OUT/all.csv") - 1)) rows); skipped: $( [ -f "$OUT/skipped.txt" ] && wc -l < "$OUT/skipped.txt" || echo 0)"
echo "summary:  $PY -m logds.AGREE.experiments.commons.summarise_experiments $OUT/all.csv   (check its usage line)"
exit $fail
