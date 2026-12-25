#!/usr/bin/env bash
# [SHIELD=1] [GOVERNOR=1] [CPU=n] run_exp1.sh <build_dir> <out_dir>
#
# EXPERIMENT 1 (1a): the JIT gated-MLP pipeline WITHOUT the einsum node (suite jit_gated_mlp: batch / width / depth sweeps, forward and forward+backward, 17 cases x 2 phases):
# the C++ backends (std, numcpp) against the PyTorch variants (eager, script). The pipeline has NO einsum node, so the ForeSum engines and their gates are never called and all engines are
# the same code (the reference run shows them equal within noise): the default is the baseline engine only (ENGINES=legacy,cold,auto,auto_bound to run them anyway, as a noise estimate). Then
#   python/logds/AGREE/experiments/exp1a/reports/analyze_1a.py        the comparison table C++ vs Python (geomean speed-up, % of wins), the most correlated dimensions, one row per instance
#   python/logds/AGREE/experiments/exp1a/reports/compare_exp1.py      the same tables next to the reference run (data/results_3exp/all.csv, our VM), the machine factor, the scalability sweeps (+ plot) and the compliance checks
#   python/logds/AGREE/experiments/exp1a/reports/plot_exp1.py         the final figure (sweeps, time vs FLOPs, speed-up, cold time), axis scales chosen by auto_scale; exp1_fig_<phase>.png/pdf + the log-log exponents
# One timing core (the fastest physical core; CPU=n forces one), every (case, engine, repetition) in its own process pinned to it (scripts/run_experiments.sh), nothing built here (<build_dir> has bench_yaml).
# Environment:  PYTHON_BIN=python3 (needs torch, numpy, pyyaml, matplotlib for the plot)  REPS=3  IMPLS=std,numcpp  ENGINES=legacy  MKL_ROOT=<prefix with lib/ if the build uses MKL>
#               REF=data/results_3exp/all.csv   SHIELD=1 / GOVERNOR=1 as in run_table.sh   QUICK=1 (smoke test)  PY_VARIANTS=eager,script,compile (compile = torch.compile, Inductor; needs a C++ compiler on PATH; script_fused needs the NNC / LLVM CPU fuser, which the pip CPU wheels lack (torch._C._llvm_enabled() is False, error "LLVM Backend not found"): it is skipped with 'variant script_fused unavailable' and the reference run has no such rows either)
# Re-run: the C++/Python measurements are repeated in full (about 4x less than with all engines, i.e. a few minutes per backend on one core). Send back <out_dir>/analysis/ (exp1_report.md, exp1_scalability.png, 1a_summary.md), all.csv, cores.log.
set -euo pipefail
export PYTHONPATH="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)/python${PYTHONPATH:+:$PYTHONPATH}"   # the logds package of this checkout (no install needed)
BUILD=${1:?build_dir (with bench_yaml)}; OUT=${2:?out_dir}; HERE=$(cd "$(dirname "$0")" && pwd); REPO=$(cd "$HERE/../.." && pwd)
PY=${PYTHON:-python3}; PYB=${PYTHON_BIN:-python3}; REPS=${REPS:-3}; IMPLS=${IMPLS:-std,numcpp}; ENGINES=${ENGINES:-legacy}; REF=${REF:-$REPO/data/results_3exp/all.csv}
[ -x "$BUILD/bench_yaml" ] || { echo "no $BUILD/bench_yaml: build it (cmake --build $BUILD --target bench_yaml)" >&2; exit 2; }
# the timed kernels are single-threaded: MKL / OpenMP must not start their own thread pools (spinning threads pinned to one core slow every MKL call down)
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-1} MKL_NUM_THREADS=${MKL_NUM_THREADS:-1} MKL_DYNAMIC=${MKL_DYNAMIC:-FALSE} MKL_THREADING_LAYER=${MKL_THREADING_LAYER:-SEQUENTIAL}
mkdir -p "$OUT"
# the build that is measured: compiler, flags, architecture options, BLAS (a different compiler / -march changes the absolute times, so it is part of the result)
{ echo "date: $(date -Is)"; echo "host: $(hostname) $(lscpu | grep -m1 'Model name' | sed 's/.*: *//')"; echo "bench_yaml sha256: $(sha256sum "$BUILD/bench_yaml" | cut -c1-16)"
  grep -E "^(CMAKE_BUILD_TYPE|CMAKE_CXX_COMPILER|CMAKE_CXX_FLAGS|CMAKE_CXX_FLAGS_RELEASE|LOGDS_[A-Z_]*|MKL[A-Z_]*|CMAKE_CXX_COMPILER_VERSION):" "$BUILD/CMakeCache.txt" 2>/dev/null
  echo "--- libraries linked by bench_yaml:"; ldd "$BUILD/bench_yaml" 2>/dev/null | grep -iE "mkl|blas|omp|tbb|numa" || echo "(no MKL / BLAS / OpenMP library: the built-in GEMM kernel is in use)"
  "$(grep -m1 '^CMAKE_CXX_COMPILER:' "$BUILD/CMakeCache.txt" 2>/dev/null | cut -d= -f2)" --version 2>/dev/null | head -2; } > "$OUT/build_info.txt" 2>&1 || true
"$PYB" -c "import numpy, torch, yaml" 2>/dev/null || { echo "$PYB needs numpy, torch and PyYAML:  $PYB -m pip install -r $REPO/requirements.txt" >&2; exit 2; }
"$PYB" -c "import numpy, scipy, torch, platform, sys; print(sys.version.split()[0], platform.platform(), 'numpy', numpy.__version__, 'torch', torch.__version__, 'threads', torch.get_num_threads())" > "$OUT/python_env.txt"
SUDO_KEEP=
if [ "${SHIELD:-0}" = 1 ] || [ "${GOVERNOR:-0}" = 1 ]; then
  if [ "$(id -u)" != 0 ]; then sudo -v && { P=$$; while kill -0 "$P" 2>/dev/null; do sudo -n true 2>/dev/null; sleep 45; done & SUDO_KEEP=$!; }; fi
fi
GOVSAVE=(); restore_governor() { for e in "${GOVSAVE[@]}"; do echo "${e#*:}" | sudo tee "/sys/devices/system/cpu/cpu${e%%:*}/cpufreq/scaling_governor" >/dev/null 2>&1 || true; done; }
if [ -n "${CPU:-}" ]; then PRIMARY=$CPU; SIBLINGS=$("$PY" -m logds.AGREE.experiments.commons.bench_cores siblings "$CPU"); else read -r PRIMARY SIBLINGS < <("$PY" -m logds.AGREE.experiments.commons.bench_cores select 1 2> >(tee "$OUT/cores.log" >&2)); fi
echo "timing core: $PRIMARY   with SMT siblings: $SIBLINGS"
cleanup() { restore_governor; [ "${SHIELD:-0}" = 1 ] && "$PY" -m logds.AGREE.experiments.commons.bench_cores release; true; }; trap cleanup EXIT
if [ "${GOVERNOR:-0}" = 1 ]; then IFS=, read -ra A <<< "$SIBLINGS"
  for c in "${A[@]}"; do g=/sys/devices/system/cpu/cpu$c/cpufreq/scaling_governor; [ -f "$g" ] || continue; GOVSAVE+=("$c:$(cat "$g")"); echo performance | sudo tee "$g" >/dev/null || echo "cannot set the governor of cpu$c" >&2; done; fi
SHIELDED=; if [ "${SHIELD:-0}" = 1 ]; then "$PY" -m logds.AGREE.experiments.commons.bench_cores shield-only "$SIBLINGS"; SHIELDED=--shielded; fi
QK=; [ "${QUICK:-0}" = 1 ] && QK=--quick
echo "== 1. the experiment-1 inputs (python/logds/AGREE/data_gen/gen_experiments.py --suite jit)"
"$PYB" -m logds.AGREE.data_gen.gen_experiments --out "$OUT/experiments" --suite jit $QK 2>&1 | tail -1
echo "== 2. measuring (C++ backends $IMPLS x engines $ENGINES, PyTorch variants; $REPS repetitions, one process each, on cpu $PRIMARY)"
"$PY" -m logds.AGREE.experiments.commons.bench_cores run $SHIELDED "$PRIMARY" -- bash "$REPO/scripts/run_experiments.sh" --no-build --no-gen --build-dir "$BUILD" --exp-dir "$OUT/experiments" --out "$OUT" \
    --suites jit --impls "$IMPLS" --engines "$ENGINES" --reps "$REPS" --py-variants "${PY_VARIANTS:-eager,script}" --python "$PYB" --mkl-root "${MKL_ROOT:-/nonexistent}" --run-core "$PRIMARY" $QK
echo "== 3. analysis"
"$PYB" -m logds.AGREE.experiments.exp1a.reports.analyze_1a "$OUT/all.csv" --out "$OUT/analysis" > /dev/null
"$PYB" -m logds.AGREE.experiments.exp1a.reports.compare_exp1 "$OUT/all.csv" --ref "$REF" --out "$OUT/analysis"
"$PYB" -m logds.AGREE.data_gen.make_manifest "$OUT/experiments" --out "$OUT/experiments/manifest_sizes.csv" > /dev/null && "$PYB" -m logds.AGREE.experiments.exp1a.reports.plot_exp1 "$OUT/all.csv" --manifest "$OUT/experiments/manifest_sizes.csv" --out "$OUT/analysis" || echo "(figure skipped: matplotlib missing?)"
echo "done: $OUT/analysis (send it back with $OUT/all.csv, cores.log, python_env.txt, build_info.txt)"
