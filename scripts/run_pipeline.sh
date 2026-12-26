#!/usr/bin/env bash
# run_pipeline.sh <build_dir> <work_dir> [phases]   - the WHOLE evidence pipeline on one clean machine: experiments 1a, 1b/1c and 3 (1d = 1a + the einsum node), with the noise floor and held-out models
#
# Everything is the project's own protocol (pinned timing core from bench_cores.py, SHIELD / GOVERNOR as in run_table.sh, one process per timed case, nothing else running while timing). The phases run in this order
# (timings first, training and analysis never overlap a timing phase because the phases are sequential):
#   env        build / python / cpu description (-> W/env/): compiler, flags, BLAS, lscpu, governor, bench_cores ranking; written once, kept with the results
#   exp3tab    route table of the 36 exact experiment-3 tensors, ONE ROW PER REPETITION, SESSIONS sessions                    -> W/exp3/table/run/table_{reps,cells}.csv.gz
#   noise      noise floor of that table (within / between sessions, first-repetition bias, decidable vs ambiguous cases)     -> W/exp3/noise/noise_floor.{md,png}   (exit 3 = machine state NOT clean: stop and fix)
#   exp1a      the gated-MLP pipeline without the einsum node, C++ vs PyTorch + report and figures (run_exp1.sh)              -> W/exp1a/analysis/
#   1bc        run_1bc.sh with all its phases (table, python, prep, train, ablate, analyze)                                   -> W/exp1bc/report/{1bc_summary.md,diagnosis.md,1b_oracles.png,1c_regret.png}
#   thintable  only the route table of the thin workload (1bc phases table+prep), the training data of exp3models; scripts/run_exp3.sh uses it instead of the whole 1bc
#   python3    the hand-written Python variants of experiment 3 are timed inside exp3e2e (arm python); nothing to run alone
#   (THIN_TABLE=<table.csv of an earlier 1bc run> lets exp3models run without the 1bc phase; without models the main e2e runs only legacy / cold / python and the fs arms come from the folds)
#   exp3models FINAL models from the whole thin table of 1bc (the 36 exp3 cases are not in it = held out)                      -> W/exp3/models/
#   exp3e2e    end-to-end arms legacy / cold / fs_gate / fs_open / python on the 36 cases, interleaved per (case, repetition)  -> W/exp3/e2e/e2e_<arm>.csv
#   exp3folds  K-fold CROSS-VALIDATION on the exp3 table, folds by BASE case (a case and its gradients stay together): per fold models trained on the other folds only, then fs_gate / fs_open / cold / legacy on the held-out cases
#                                                                                                                              -> W/exp3/folds/fold_<i>/ (models, e2e)
#   exp3report tables and figures: W/exp3/report/{exp3_report.md,exp3_speedup.png,exp3_scatter.png}  (models from the thin table)  and  W/exp3/report_folds/ (every case scored by models that never saw it; python from the main run)
# `exp3report` first checks (commons/pincheck.py) that every recorded core in the results is the one timing core.
# Default phases: "env exp3tab noise exp1a 1bc exp3models exp3e2e exp3folds exp3report". Each phase is resumable (re-run the same command); a finished phase is skipped by its sub-script.
#
# Environment (all optional):
#   SHIELD=1 GOVERNOR=1     isolate / performance-governor the timing cores (needs sudo; recommended: this is what makes the machine "stable")
#   PYTHON_BIN              python with torch + scipy + pyyaml for the Python timings and the exp1a / exp3 generators (default python3)
#   PYTHON                  analysis python (numpy pandas matplotlib scikit-learn torch; default python3);  TRAIN_CORE=1 core for training (never the timing core)
#   CPU=n                   force the ONE timing core (default: bench_cores picks it once and every timed phase uses it)
#   SESSIONS=3 REPS=5       table sizes (sessions are sequential passes on the one core);   E2E_SESSIONS=3 E2E_REPS=3   end-to-end;   FOLDS=4   QUICK=1  a smoke test (1 session, few reps, 2 folds, exp1a quick)
#   MEM_GB=6               memory cap (GB, prlimit --as) of every Python / PyTorch run of the end-to-end phases (CLAUDE.md: never exceed ~7 GB); a case that needs more is MISSING in the figures
#   FORCE=1                re-time the selected end-to-end arms even if they are marked done (with E2E_ARMS=pyplan: only the PyTorch plan arm, e.g. after changing MEM_GB)
#   PY_VARIANTS=eager,script,compile   PyTorch plans of the pyplan arm (default eager,script = torch.jit.trace; compile = torch.compile). Adding one needs FORCE=1 E2E_ARMS=pyplan (all variants of an arm are timed together, in one session)
#   E2E_ARMS=pyplan        only these end-to-end arms (legacy,cold,python,pyplan,fs_gate,fs_open); finished arms are skipped anyway
#   NOISE_MAX=1.10          clean-machine limit of the median between-session spread; above it `noise` stops the pipeline (NOISE_MAX=0 = report only)
set -euo pipefail
BUILD=${1:?build_dir (cmake build with bench_yaml and tune_routes)}; W=${2:?work_dir}; PH=${3:-"env exp3tab noise exp1a 1bc exp3models exp3e2e exp3folds exp3report"}
HERE=$(cd "$(dirname "$0")" && pwd); REPO=$(cd "$HERE/.." && pwd); PYA=${PYTHON:-python3}; PYB=${PYTHON_BIN:-python3}; TC=${TRAIN_CORE:-1}
CORES=${CORES:-3}; SESSIONS=${SESSIONS:-3}; REPS=${REPS:-5}; ES=${E2E_SESSIONS:-3}; ER=${E2E_REPS:-3}; K=${FOLDS:-4}; NOISE_MAX=${NOISE_MAX:-1.10}; MEM_GB=${MEM_GB:-6}
PYV=eager,script; EXTRA_PV=${PY_VARIANTS:-}; for v in ${EXTRA_PV//,/ }; do [[ ",$PYV," == *",$v,"* ]] || PYV="$PYV,$v"; done   # eager and script are always timed with the extra variants: a pyplan part is replaced as a whole, so a compile-only run would drop the stored eager / JIT rows
if [ "${QUICK:-0}" = 1 ]; then CORES=1; SESSIONS=2; REPS=2; ES=1; ER=1; K=2; fi
SH=(); [ "${SHIELD:-0}" = 1 ] && SH=(--shield)
# ONE timing core for every timed phase (table, 1b/1c table + python + ablation, exp1a, end-to-end, folds): chosen once by bench_cores.py (or forced with CPU=n) and kept in W/env/timing_core, so the training labels, the
# end-to-end test and the ablation all come from the same physical core. Sessions are sequential passes on it (CORES is therefore 1).
mkdir -p "$W/env"; export PYTHONPATH="$REPO/python:${PYTHONPATH:-}"
FPNOW=$( (hostname; grep -m1 "model name" /proc/cpuinfo; nproc --all) | sha256sum | cut -c1-12 )
if [ -n "${CPU:-}" ]; then TCPU=$CPU; TSIB=$("$PYA" -m logds.AGREE.experiments.commons.bench_cores siblings "$CPU")
elif [ -s "$W/env/timing_core" ]; then read -r TCPU TSIB FP < "$W/env/timing_core"
  [ "$FP" = "$FPNOW" ] || { echo "$W/env/timing_core was chosen on another machine / CPU state ($FP, now $FPNOW): remove it (and the old results) to start clean" >&2; exit 2; }
else read -r TCPU TSIB < <("$PYA" -m logds.AGREE.experiments.commons.bench_cores select 1 2> "$W/env/timing_core.rank"); echo "$TCPU $TSIB $FPNOW" > "$W/env/timing_core"; fi
[ -s "$W/env/timing_core" ] && [ -z "${FP:-}" ] && { read -r P0 _ < "$W/env/timing_core"; [ "$P0" = "$TCPU" ] || { echo "CPU=$TCPU differs from the core of this work directory ($P0): one work directory = one core" >&2; exit 2; }; }
[ -s "$W/env/timing_core" ] || echo "$TCPU $TSIB $FPNOW" > "$W/env/timing_core"
CORES=1; export CPUS=$TCPU CPU=$TCPU TIME_CORE=$TCPU
case ",$TSIB," in *",$TC,"*) echo "TRAIN_CORE=$TC is the timing core or its SMT sibling ($TCPU / $TSIB): set TRAIN_CORE to another cpu" >&2; exit 2 ;; esac
echo "timing core: $TCPU (SMT siblings $TSIB)   training core: $TC"
# the governor of the timing core and its siblings during the whole run (the sub-scripts set it for their own phases; the end-to-end / fold phases and the ablation have no such option, so it is set here and restored at the end)
GOVSAVE=(); restore_governor() { for e in "${GOVSAVE[@]}"; do echo "${e#*:}" | sudo tee "/sys/devices/system/cpu/cpu${e%%:*}/cpufreq/scaling_governor" >/dev/null 2>&1 || true; done; }
if [ "${GOVERNOR:-0}" = 1 ]; then trap restore_governor EXIT; [ "$(id -u)" = 0 ] || sudo -v; IFS=, read -ra GA <<< "$TSIB"
  for c in "${GA[@]}"; do g=/sys/devices/system/cpu/cpu$c/cpufreq/scaling_governor; [ -f "$g" ] || continue; GOVSAVE+=("$c:$(cat "$g")"); echo performance | sudo tee "$g" >/dev/null || echo "cannot set the governor of cpu$c" >&2; done; fi
has() { [[ " $PH " == *" $1 "* ]]; }
pincheck() { "$PYA" -m logds.AGREE.experiments.commons.pincheck "$W" "$TCPU" | tail -4; }
mkdir -p "$W"
for b in bench_yaml tune_routes; do [ -x "$BUILD/$b" ] || { echo "no $BUILD/$b: build the repo first (cmake --build $BUILD --target $b)" >&2; exit 2; }; done
X3=$W/exp3; EXPD=$X3/experiments; WL3=$X3/wl; TAB3=$X3/table; MOD=$X3/models; E2E=$X3/e2e; FOL=$X3/folds
step() { echo; echo "=================== $1 ($(date +%T)) ==================="; }

if has env; then step env; mkdir -p "$W/env"
  { echo "date: $(date -Is)"; echo "host: $(hostname)"; lscpu; echo; echo "kernel: $(uname -r)"; echo "git: $(git -C "$REPO" rev-parse HEAD 2>/dev/null) $(git -C "$REPO" status --short 2>/dev/null | wc -l) modified files"
    for t in bench_yaml tune_routes; do echo "$t sha256: $(sha256sum "$BUILD/$t" | cut -c1-16)"; done
    grep -E "^(CMAKE_BUILD_TYPE|CMAKE_CXX_COMPILER|CMAKE_CXX_FLAGS|CMAKE_CXX_FLAGS_RELEASE|LOGDS_[A-Z_]*|MKL[A-Z_]*):" "$BUILD/CMakeCache.txt" 2>/dev/null
    echo "--- libraries linked by bench_yaml:"; ldd "$BUILD/bench_yaml" 2>/dev/null | grep -iE "mkl|blas|omp|tbb|numa" || echo "(none)"; } > "$W/env/build_info.txt" 2>&1 || true
  "$PYB" -c "import sys, platform, numpy, torch; print(sys.version.split()[0], platform.platform(), 'numpy', numpy.__version__, 'torch', torch.__version__, 'threads', torch.get_num_threads())" > "$W/env/python_env.txt" 2>&1 || echo "PYTHON_BIN has no torch: $PYB" >&2
  for c in $(ls /sys/devices/system/cpu | grep -E '^cpu[0-9]+$' | head -64); do g=/sys/devices/system/cpu/$c/cpufreq/scaling_governor; [ -f "$g" ] && echo "$c $(cat "$g")"; done > "$W/env/governors.txt" 2>/dev/null || true
  cp "$W/env/timing_core.rank" "$W/env/timing_core.txt" 2>/dev/null; echo "timing core $TCPU siblings $TSIB" >> "$W/env/timing_core.txt"; echo "environment written to $W/env/"
fi

if has exp3tab; then step "exp3tab: route table of the exact experiment-3 tensors"
  WORKLOAD=exp3 EXP_DIR="$EXPD" PYTHON="$PYB" "$HERE/exp3/run_table.sh" "$WL3" "$BUILD" "$TAB3" "$CORES" "$SESSIONS" "$REPS"
fi

if has noise; then step "noise: is the machine stable enough for noise-free labels?"; mkdir -p "$X3/noise"
  set +e; "$PYA" -m logds.AGREE.experiments.exp3.reports.noise_floor "$TAB3/run" --out "$X3/noise" --max-spread "$([ "$NOISE_MAX" = 0 ] && echo 1e9 || echo "$NOISE_MAX")"; rc=$?; set -e
  if [ "$rc" = 3 ]; then echo "STOP: the machine state is not clean (see $X3/noise/noise_floor.md). Fix pinning / shield / governor and re-run exp3tab; or NOISE_MAX=0 to go on anyway." >&2; exit 3; fi
fi

if has exp1a; then step "exp1a: gated MLP without the einsum node"
  PYTHON="$PYA" PYTHON_BIN="$PYB" QUICK="${QUICK:-0}" "$HERE/exp3/run_exp1.sh" "$BUILD" "$W/exp1a"
fi

if has 1bc; then step "1bc: structural workloads, ablation vs best Python"
  PYTHON="$PYA" PYTHON_BIN="$PYB" CORES=$CORES SESSIONS=$SESSIONS REPS=$REPS "$HERE/run_1bc.sh" "$BUILD" "$W/exp1bc"
  mkdir -p "$W/exp1bc"; [ -f "$W/exp1bc/table.csv" ] || zcat "$W/exp1bc/table/run/table_cells.csv.gz" > "$W/exp1bc/table.csv"
fi

if has thintable; then step "thintable: route table of the thin workload (training data for the models; no Python timings, no ablation)"
  PYTHON="$PYA" PYTHON_BIN="$PYB" CORES=$CORES SESSIONS=$SESSIONS REPS=$REPS "$HERE/run_1bc.sh" "$BUILD" "$W/exp1bc" "table prep"
fi

if has exp3models; then [ -n "${MODELS_DIR:-}" ] && { MOD=$MODELS_DIR; echo "using the given models $MOD"; } || { step "exp3models: final models from the whole thin table (the 36 exp3 cases are held out)"
  THIN=${THIN_TABLE:-$W/exp1bc/table.csv}; [ -s "$THIN" ] || { echo "no thin table $THIN: run the 1bc phase, or give THIN_TABLE=<table.csv of an earlier 1bc run>" >&2; exit 2; }
  PYTHON="$PYA" TRAIN_CORE=$TC "$HERE/exp3/make_models.sh" "$THIN" "$MOD" "$BUILD"; }
fi
[ -n "${MODELS_DIR:-}" ] && MOD=$MODELS_DIR

if has exp3e2e; then step "exp3e2e: end-to-end arms on the 36 cases"
  [ -f "$EXPD/einsum.yaml" ] || "$PYB" -m logds.AGREE.data_gen.gen_experiments --out "$EXPD" --suite einsum
  EX=(); if [ -s "$MOD/experts.bin" ] || [ -s "$MOD/experts.txt" ]; then EX+=(--models "$MOD"); [ -n "${E2E_ARMS:-}" ] && EX+=(--arms "$E2E_ARMS"); else EX+=(--arms "${E2E_ARMS:-legacy,cold,python,pyplan}"); fi   # models present: all arms incl. fs_gate / fs_open
  "$PYA" -m logds.AGREE.experiments.exp3.run_experiment3 e2e --build-dir "$BUILD" --config "$EXPD/einsum.yaml" --out "$E2E" --cpus "$TCPU" --sessions "$ES" --reps "$ER" --python "$PYB" "${SH[@]}" --mem-gb "$MEM_GB" --py-variants "$PYV" $([ "${FORCE:-0}" = 1 ] && echo --force) "${EX[@]}"
  "$PYA" -m logds.AGREE.experiments.exp3.reports.merge_exp3 "$E2E"
fi

if has exp3folds; then step "exp3folds: $K-fold cross-validation by base case on the exp3 table"
  mkdir -p "$FOL"; [ -s "$FOL/table.csv" ] || zcat "$TAB3/run/table_cells.csv.gz" > "$FOL/table.csv"
  "$PYA" -m logds.AGREE.experiments.exp3.make_folds "$FOL/table.csv" "$FOL" --k "$K" --seed 7
  for i in $(seq 0 $((K - 1))); do
    PYTHON="$PYA" TRAIN_CORE=$TC "$HERE/exp3/make_models.sh" "$FOL/fold_${i}_train.csv" "$FOL/fold_$i/models" "$BUILD"
    "$PYA" -m logds.AGREE.experiments.exp3.run_experiment3 e2e --build-dir "$BUILD" --config "$EXPD/einsum.yaml" --out "$FOL/fold_$i/e2e" --cpus "$TCPU" --sessions "$ES" --reps "$ER" \
        --models "$FOL/fold_$i/models" --arms legacy,cold,fs_gate,fs_open --cases "$(paste -sd, "$FOL/fold_${i}_cases.txt")" "${SH[@]}"
    "$PYA" -m logds.AGREE.experiments.exp3.reports.merge_exp3 "$FOL/fold_$i/e2e"
  done
fi

if has exp3report; then step "exp3report"; pincheck || { echo "STOP: some evidence was timed on another core (see above)" >&2; exit 4; }
  [ -s "$E2E/e2e_fs_gate.csv" ] && "$PYA" -m logds.AGREE.experiments.exp3.reports.analyze_exp3 "$E2E" --out "$X3/report" --title "experiment 3 (1d): models trained on the thin table" && "$PYA" -m logds.AGREE.experiments.exp3.reports.scalability_exp3 "$X3/report/exp3_table.csv"
  if ls "$FOL"/fold_*/e2e/e2e_fs_gate.csv >/dev/null 2>&1; then
    "$PYA" -m logds.AGREE.experiments.exp3.reports.analyze_exp3 $(ls -d "$FOL"/fold_*/e2e) --python-dir "$E2E" --out "$X3/report_folds" --title "experiment 3 (1d): $K-fold CV on its own table"
    "$PYA" -m logds.AGREE.experiments.exp3.reports.scalability_exp3 "$X3/report_folds/exp3_table.csv"
  fi
  echo; echo "SEND BACK:  tar czf results_$(hostname).tgz -C $W env exp3/noise exp3/report exp3/report_folds exp3/table/run/meta.json exp3/table/run/runlog.csv exp3/e2e exp3/folds/fold_*/e2e exp1a/analysis exp1bc/report"
  echo "(add exp3/table/run/table_reps.csv.gz and exp1bc/table/run/table_reps.csv.gz if you want the raw repetitions; they are large)"
fi
