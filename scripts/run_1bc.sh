#!/usr/bin/env bash
# run_1bc.sh - experiments 1b / 1c (exp 2 = the 507-case thin workload; WORKLOAD=exp3 for the 36 experiment-3 tensors) in separate, resumable PHASES, one shared analysis.
#   run_1bc.sh <build_dir> <work_dir> [phases="table python prep train ablate analyze"]
#   env: PYTHON_BIN (python with torch+scipy for the Python timings)  PYTHON (analysis python: numpy pandas matplotlib; LightGBM only for the optional gbm phase)  SHIELD=1 GOVERNOR=1 (cores isolation, needs sudo)
#        CORES=3 SESSIONS=3 REPS=5 (table)   SPLITS="7 8 9"   WORKLOAD=thin|exp3   TIME_CORE=0 (ablate; the table/python phases choose their own quiet cores)   MKL_LIB=<dir of libmkl>
# Phases (each can be run alone; finished work is skipped when you re-run):
#   table    C++ route table, one row per repetition, every route x delivery (dense/coo/stream), forward + gradients + cover cases   -> W/table/run/table_{reps,cells}.csv.gz     (~2 h per session on one core)
#   python   every Python implementation timed from the same COO input, conversions charged (FORWARD)                                 -> W/py/python_thin_cells.csv.gz            (do NOT run it together with `table`)
#   prep     table_cells.csv.gz -> W/table.csv (the file train_splits.sh / analyze_1bc.py read)
#   train    for each split S: split by BASE case, cost models (train only), CART experts, student                                   -> W/splits/{abl_*,experts_,student_}S
#   ablate   the REAL automatic pick (decision + kernel + delivery, cold, one process, one core, 15 reps) for L1 baseline / L2 cost / L3 experts+student (+ student, studentok, gateway; each also *_notier) -> W/ab/ab_<variant>_<S>.csv
#   analyze  1b (three oracles A/B/C vs best Python) + 1c (L1/L2/L3 vs oracle C and vs torch.einsum) + diagnosis (wrong route vs decision cost) + figures -> W/report/{1bc_summary.md,diagnosis.md,*.png,*.csv}
# Oracles: A = dense delivery without stream.*, B = dense with stream.*, C = ANY delivery (dense/coo/any) with stream.* (the reference interpretation: Python's scipy/torch-CSR results are sparse).
set -euo pipefail
BUILD=${1:?build_dir}; W=${2:?work_dir}; PH=${3:-"table python prep train ablate analyze"}
HERE=$(cd "$(dirname "$0")" && pwd); REPO=$(cd "$HERE/.." && pwd); PYA=${PYTHON:-python3}; WL=${WORKLOAD:-thin}; SPLITS=${SPLITS:-"7 8 9"}; TC=${TIME_CORE:-0}
CORES=${CORES:-3}; SESSIONS=${SESSIONS:-3}; REPS=${REPS:-5}; mkdir -p "$W"
export TUNE_ROUTES="$BUILD/tune_routes"; export MKL_LIB=${MKL_LIB:-$(dirname "$(find "$BUILD/.." /usr/lib /opt -name 'libmkl_rt*' 2>/dev/null | head -1)" 2>/dev/null || echo /tmp/pt_env/lib)}
has() { [[ " $PH " == *" $1 "* ]]; }
if has table;  then WORKLOAD=$WL "$HERE/exp3/run_table.sh" "$W/wl_$WL" "$BUILD" "$W/table" "$CORES" "$SESSIONS" "$REPS"; fi
if has python; then
  [ "$WL" = thin ] || { echo "the python phase of exp3 is run_python.sh with WORKLOAD=exp3 (see scripts/exp3/README.md section 5)"; }
  PYTHON_BIN=${PYTHON_BIN:?set PYTHON_BIN to a python with torch, scipy} "$HERE/exp3/run_python.sh" "$W/wl_$WL" "$W/py" "$CORES" "$SESSIONS"; "$PYA" "$HERE/exp3/merge_python.py" "$W/py"
fi
if has prep;  then zcat "$W/table/run/table_cells.csv.gz" > "$W/table.csv"; echo "table.csv: $(($(wc -l < "$W/table.csv") - 1)) rows"; fi
if has train; then PYTHON=$PYA "$HERE/train_splits.sh" "$W/table.csv" "$W/splits" "$SPLITS" 1; fi
if has ablate; then "$HERE/run_ablation_cpp.sh" "$W/wl_$WL" "$W/splits" "$W/ab" "$TC" "$SPLITS"; fi
if has analyze; then
  R="$W/report"; mkdir -p "$R"
  "$PYA" "$HERE/analyze_1bc.py" --table "$W/table.csv" --py3 "$W/py/python_thin_cells.csv.gz" --manifest "$W/wl_$WL/manifest2.csv" --ablation "$W/ab" --out "$R" > "$R/analyze.log"
  "$PYA" "$HERE/diagnose_1c.py" --table "$W/table.csv" --py3 "$W/py/python_thin_cells.csv.gz" --ablation "$W/ab" --out "$R" > /dev/null
  "$PYA" "$HERE/plot_1bc.py" "$R"; echo "report: $R/1bc_summary.md  $R/diagnosis.md  $R/1b_oracles.png  $R/1c_regret.png"
fi
