#!/usr/bin/env bash
# run_1bc.sh - experiments 1b / 1c on the THIN workload (507 cases) in separate, resumable PHASES, one shared analysis. (The helpers live in scripts/exp3/ only for historical reasons: run_table.sh, run_python.sh and
#   merge_python.py serve both workloads. Experiment 3 / 1d is NOT run by this script: see scripts/exp3/README.md.)
#   run_1bc.sh <build_dir> <work_dir> [phases="table python prep train ablate analyze"]
#   free folder names (as with run_table.sh / run_python.sh by hand): WL_DIR (default W/wl_thin)  TABLE_DIR (default W/table)  PY_DIR (default W/py)  AB_DIR (W/ab)  SPLIT_DIR (W/splits)  REPORT_DIR (W/report)
#        e.g. existing data:  WL_DIR=wl_thin TABLE_DIR=table PY_DIR=py_thin scripts/run_1bc.sh build work "prep train ablate analyze"
#   env: PYTHON_BIN (python with torch+scipy for the Python timings)  PYTHON (analysis python: numpy pandas matplotlib; LightGBM only for the optional gbm phase)  SHIELD=1 GOVERNOR=1 (cores isolation, needs sudo)
#        CORES=3 SESSIONS=3 REPS=5 (table)   SPLITS="7 8 9"   TIME_CORE=0 (ablate; the table/python phases choose their own quiet cores)   MKL_LIB=<dir of libmkl>
# Phases (each can be run alone; finished work is skipped when you re-run):
#   table    C++ route table, one row per repetition, every route x delivery (dense/coo/stream), forward + gradients + cover cases   -> W/table/run/table_{reps,cells}.csv.gz     (~2 h per session on one core)
#   python   every Python implementation timed from the same COO input, conversions charged (FORWARD)                                 -> W/py/python_thin_cells.csv.gz            (do NOT run it together with `table`)
#   prep     table_cells.csv.gz -> W/table.csv (the file train_splits.sh / analyze_1bc.py read)
#   train    for each split S: split by BASE case, cost models (train only), CART experts, student                                   -> W/splits/{abl_*,experts_,student_}S
#   ablate   the REAL automatic pick (decision + kernel + delivery, cold, one process, one core, 15 reps) for L1 baseline / L2 cost / L3 experts+student (+ student, studentok, gateway; each also *_notier) -> W/ab/ab_<variant>_<S>.csv
#   analyze  1b (three oracles A/B/C vs best Python) + 1c (L1/L2/L3 vs oracle C and vs torch.einsum) + diagnosis (wrong route vs decision cost) + figures -> W/report/{1bc_summary.md,diagnosis.md,*.png,*.csv}
# Oracles: A = dense delivery without stream.*, B = dense with stream.*, C = ANY delivery (dense/coo/any) with stream.* (the reference interpretation: Python's scipy/torch-CSR results are sparse).
set -euo pipefail
export PYTHONPATH="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/python${PYTHONPATH:+:$PYTHONPATH}"   # the logds package of this checkout (no install needed)
BUILD=${1:?build_dir}; W=${2:?work_dir}; PH=${3:-"table python prep train ablate analyze"}
HERE=$(cd "$(dirname "$0")" && pwd); REPO=$(cd "$HERE/.." && pwd); PYA=${PYTHON:-python3}; SPLITS=${SPLITS:-"7 8 9"}; TC=${TIME_CORE:-0}
WLD=${WL_DIR:-$W/wl_thin}; TAB=${TABLE_DIR:-$W/table}; PYD=${PY_DIR:-$W/py}; ABD=${AB_DIR:-$W/ab}; SPD=${SPLIT_DIR:-$W/splits}; RPT=${REPORT_DIR:-$W/report}
CORES=${CORES:-3}; SESSIONS=${SESSIONS:-3}; REPS=${REPS:-5}; mkdir -p "$W"
export TUNE_ROUTES="$BUILD/tune_routes"; export MKL_LIB=${MKL_LIB:-$(dirname "$(find "$BUILD/.." /usr/lib /opt -name 'libmkl_rt*' 2>/dev/null | head -1)" 2>/dev/null || echo /tmp/pt_env/lib)}
has() { [[ " $PH " == *" $1 "* ]]; }
if has table;  then WORKLOAD=thin "$HERE/exp3/run_table.sh" "$WLD" "$BUILD" "$TAB" "$CORES" "$SESSIONS" "$REPS"; fi
if has python; then
  PYTHON_BIN=${PYTHON_BIN:?set PYTHON_BIN to a python with torch, scipy} WORKLOAD=thin "$HERE/exp3/run_python.sh" "$WLD" "$PYD" "$CORES" "$SESSIONS"; "$PYA" -m logds.AGREE.experiments.exp3.reports.merge_python "$PYD"
fi
if has prep;  then zcat "$TAB/run/table_cells.csv.gz" > "$W/table.csv"; echo "table.csv: $(($(wc -l < "$W/table.csv") - 1)) rows"; fi
if has train; then PYTHON=$PYA "$HERE/train_splits.sh" "$W/table.csv" "$SPD" "$SPLITS" 1; fi
if has ablate; then "$HERE/run_ablation_cpp.sh" "$WLD" "$SPD" "$ABD" "$TC" "$SPLITS"; fi
if has analyze; then
  R="$RPT"; mkdir -p "$R"
  "$PYA" -m logds.AGREE.experiments.exp1bc.reports.analyze_1bc --table "$W/table.csv" --py3 "$PYD/python_thin_cells.csv.gz" --manifest "$WLD/manifest2.csv" --ablation "$ABD" --out "$R" > "$R/analyze.log"
  "$PYA" -m logds.AGREE.experiments.exp1bc.reports.diagnose_1c --table "$W/table.csv" --py3 "$PYD/python_thin_cells.csv.gz" --ablation "$ABD" --out "$R" > /dev/null
  "$PYA" -m logds.AGREE.experiments.exp1bc.reports.plot_1bc "$R"; echo "report: $R/1bc_summary.md  $R/diagnosis.md  $R/1b_oracles.png  $R/1c_regret.png"
fi
