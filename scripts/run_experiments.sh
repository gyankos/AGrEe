#!/usr/bin/env bash
# run_experiments.sh - configure + build with the flags the benchmarks need, generate the experiments, run them (C++ and Python), merge the CSVs.
#
#   scripts/run_experiments.sh [options]
#     --build-dir DIR      CMake build tree                          (default /tmp/cfg_avx2)
#     --mkl-root DIR       prefix with include/mkl.h and lib/libmkl_rt.so (default /tmp/pt_env)
#     --python PY          python with torch + numpy + pyyaml        (default /tmp/pt_env/bin/python)
#     --exp-dir DIR        generated experiments                     (default experiments)
#     --out DIR            results                                   (default results/<timestamp>)
#     --suites LIST        comma list of jit (exp 1: the 36 original points, no einsum node), jit_memory (exp 2: same points + prototype memory/gate einsum block with a sparse P), einsum (exp 3: single-node suite vs the hand-written Python variants only)   (default all three)
#     --engines LIST       C++ einsum engines: legacy, cold (Auto engine from a cold start: fresh process, compiled-in models + tree, no feedback, no exploration; engine column auto-cold), auto (warm: feedback + exploration on, the full engine), auto_bound (auto + sparse inputs bound as COO, only meaningful where X is sparse: experiment 3), auto_prev (hand-set gate)   (default legacy,cold)
#     --prior FILE         learned prior (JSON from python/logds/AGREE/models/others/fit_route_learner.py --prior-out) for the engines auto_prior / auto_bound_prior
#     --impls LIST         C++ backends                              (default std)
#     --py-variants LIST   PyTorch variants of the jit suites (default eager,script,script_fused; script_fused needs the NNC/LLVM CPU fuser and is skipped with a message where torch lacks it)
#     --reps N             repetitions of every case, one process each (default 3)
#     --quick              small grid (smoke test)
#     --no-build | --no-gen | --no-cpp | --no-python
#     --build-core N / --run-core N   cores for building / timing (default 1 / 0; never build while timing: the phases are sequential here)
# Flags fixed here (the setting of the current experiments): Release, MKL BLAS, Highway SIMD (dynamic dispatch, no raw intrinsics), no OpenMP, no -march=native (portable),
# tests and examples on. Every case runs in its OWN process (cold caches, no state shared between cases) pinned to the timing core.
set -euo pipefail
export PYTHONPATH="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/python${PYTHONPATH:+:$PYTHONPATH}"   # the logds package of this checkout (no install needed)
cd "$(dirname "$0")/.."
BUILD=/tmp/cfg_avx2; MKL=/tmp/pt_env; PY=/tmp/pt_env/bin/python; EXP=experiments; OUT=""; SUITES=jit,jit_memory,einsum; ENGINES=legacy,cold; IMPLS=std; REPS=3
PYVAR=""; PRIOR=""; QUICK=""; DO_BUILD=1; DO_GEN=1; DO_CPP=1; DO_PY=1; BCORE=1; RCORE=0
while [ $# -gt 0 ]; do case "$1" in
  --build-dir) BUILD=$2; shift 2;; --mkl-root) MKL=$2; shift 2;; --python) PY=$2; shift 2;; --exp-dir) EXP=$2; shift 2;; --out) OUT=$2; shift 2;;
  --suites) SUITES=$2; shift 2;; --engines) ENGINES=$2; shift 2;; --impls) IMPLS=$2; shift 2;; --reps) REPS=$2; shift 2;; --py-variants) PYVAR=$2; shift 2;; --prior) PRIOR=$2; shift 2;; --quick) QUICK=--quick; shift;;
  --no-build) DO_BUILD=0; shift;; --no-gen) DO_GEN=0; shift;; --no-cpp) DO_CPP=0; shift;; --no-python) DO_PY=0; shift;;
  --build-core) BCORE=$2; shift 2;; --run-core) RCORE=$2; shift 2;; -h|--help) sed -n 2,22p "$0"; exit 0;; *) echo "unknown option $1" >&2; exit 2;; esac; done
[ -n "$OUT" ] || OUT=results/$(date +%Y%m%d_%H%M%S)
mkdir -p "$OUT"

if [ $DO_BUILD = 1 ]; then
  taskset -c "$BCORE" cmake -S . -B "$BUILD" -DCMAKE_BUILD_TYPE=Release -DLOGDS_BLAS=MKL -DLOGDS_MKL_ROOT="$MKL" -DLOGDS_BLAS_INCLUDE_DIR="$MKL/include" \
      -DLOGDS_BLAS_LIBRARY="$MKL/lib/libmkl_rt.so.3" -DLOGDS_OPENMP=OFF -DLOGDS_MARCH_NATIVE=OFF -DLOGDS_WITH_TORCH=OFF -DLOGDS_BUILD_EXAMPLES=ON -DLOGDS_BUILD_TESTS=ON > "$OUT/cmake.log"
  taskset -c "$BCORE" cmake --build "$BUILD" --target bench_yaml logds_tests -j1 > "$OUT/build.log" 2>&1 || { tail -20 "$OUT/build.log"; exit 1; }
fi
[ $DO_GEN = 1 ] && "$PY" -m logds.AGREE.data_gen.gen_experiments --out "$EXP" $QUICK --suite all 2>&1 | tail -1
export LD_LIBRARY_PATH="$MKL/lib:${LD_LIBRARY_PATH:-}"
CSV_CPP="$OUT/cpp.csv"; CSV_PY="$OUT/python.csv"
for s in ${SUITES//,/ }; do
  cfg="$EXP/$s.yaml"; [ -f "$cfg" ] || { echo "missing $cfg" >&2; continue; }
  engines_s=$ENGINES
  for case in $("$BUILD/bench_yaml" --config "$cfg" --list); do
    for rep in $(seq 1 "$REPS"); do
      if [ $DO_CPP = 1 ]; then for impl in ${IMPLS//,/ }; do for eng in ${engines_s//,/ }; do
        flag=""; e=$eng; if [ "$eng" = auto_prev ]; then e=auto; flag=--no-meta-gate; elif [ "$eng" = cold ]; then e=auto; flag=--cold; elif [ "$eng" = auto_bound ]; then e=auto; flag=--sparse-inputs; elif [ "$eng" = auto_prior ]; then e=auto; flag="--prior $PRIOR"; elif [ "$eng" = auto_bound_prior ]; then e=auto; flag="--sparse-inputs --prior $PRIOR"; elif [ "$eng" = auto_bound_open ]; then e=auto; flag="--sparse-inputs --open-gate"; elif [ "$eng" = auto_bound_open_prior ]; then e=auto; flag="--sparse-inputs --open-gate --prior $PRIOR"; fi
        taskset -c "$RCORE" "$BUILD/bench_yaml" --config "$cfg" --case "$case" --impl "$impl" --engine "$e" $flag --variant jit --csv "$CSV_CPP" 2>/dev/null || echo "skipped $impl $eng $case (unsupported)" >> "$OUT/skipped.txt"
      done; done; fi
      if [ $DO_PY = 1 ]; then
        hand=""; [ -n "$PYVAR" ] && hand="--variants $PYVAR"; [ "$s" = einsum ] && hand="--hand --variants none"   # experiment 3: only the hand-written Python variants of the single node
        taskset -c "$RCORE" "$PY" -m logds.AGREE.experiments.commons.bench_yaml --config "$cfg" --case "$case" $hand --csv "$CSV_PY" 2> >(grep -v -i warn >&2) || true
      fi
    done
  done
done
# merged file: same schema, one row per measurement (rep is the order of appearance; the compare script takes medians)
{ head -1 "$CSV_CPP" 2>/dev/null || head -1 "$CSV_PY"; tail -q -n +2 "$CSV_CPP" "$CSV_PY" 2>/dev/null; } > "$OUT/all.csv"
echo "results: $OUT/all.csv  ($(($(wc -l < "$OUT/all.csv") - 1)) rows)"
