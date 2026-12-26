#!/usr/bin/env bash
# run_six.sh - the three experiments, C++ and Python, as SIX independent jobs on six cores. Ctrl-C stops all of them.
#   B=build/bench_yaml PY=python3 X=experiments CORES="0 2 4 6 8 10" REPS=3 OUT=results scripts/run_six.sh      (generate X first: python -m logds.AGREE.data_gen.gen_experiments --out experiments --suite all)
export PYTHONPATH="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/python${PYTHONPATH:+:$PYTHONPATH}"   # the logds package of this checkout (no install needed)
cd "$(dirname "$0")/.."; B=${B:-build/bench_yaml}; PY=${PY:-python3}; X=${X:-experiments}; REPS=${REPS:-3}; OUT=${OUT:-results/$(date +%m%d_%H%M)}; set -- ${CORES:-0 2 4 6 8 10}; mkdir -p "$OUT"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1; trap 'kill 0' INT TERM
# cpp CORE SUITE "bench_yaml flags": every case x REPS x flag-set, one process each, all on CORE   (flag-set = one engine; ';' separates several)
cpp() { for r in $(seq $REPS); do for c in $($B --config $X/$2.yaml --list); do IFS=';'; for f in $3; do unset IFS; taskset -c $1 $B --config $X/$2.yaml --case $c --impl std --variant jit $f --csv $OUT/cpp_$2.csv 2>/dev/null; done; unset IFS; done; done; }
py()  { for r in $(seq $REPS); do for c in $($PY -m logds.AGREE.experiments.commons.bench_yaml --config $X/$2.yaml --list); do taskset -c $1 $PY -m logds.AGREE.experiments.commons.bench_yaml --config $X/$2.yaml --case $c $3 --csv $OUT/py_$2.csv >/dev/null 2>&1; done; done; }
E="--engine legacy;--engine auto --cold;--engine auto;--engine auto --sparse-inputs;--engine auto --sparse-inputs --open-gate"
cpp $1 jit        "$E" &
cpp $2 jit_memory "$E" &
cpp $3 einsum     "$E" &
py  $4 jit        ""   &
py  $5 jit_memory ""   &
py  $6 einsum     "--hand --variants none" &
wait; echo "csv files in $OUT (cpp_*.csv, py_*.csv: same schema, cat them, header once)"
