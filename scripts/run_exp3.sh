#!/usr/bin/env bash
# run_exp3.sh <build_dir> <work_dir>  - ONLY the last experiment (3 = 1d: the 1a gated-MLP pipeline with the einsum node added), nothing of 1a / 1b / 1c is re-run.
# Phases (a wrapper of run_pipeline.sh, same pinning, one saved timing core, resumable):
#   env, exp3tab (route table of the 36 tensors, W/exp3/table), noise (stops with exit 3 if the machine state is not clean),
#   exp3e2e (legacy / cold / python on the 36 cases; plus fs_gate / fs_open when THIN_TABLE is given), exp3folds (K-fold by base case: models trained on the OTHER folds, scored on the held-out cases), exp3report.
# The ForeSum arms come from the cross-validation folds (self-contained, trained on this machine's own table). To ALSO score the final thin-table models give THIN_TABLE=<table.csv of a 1bc run>.
# No workload / table directories to pass: everything is under <work_dir>/exp3 (wl, table, noise, e2e, folds, report, report_folds).
# usage: run_exp3.sh <build_dir> <work_dir> [phase ...]      (no phase = all)
# env: MEM_GB=6 (memory cap of the Python runs) E2E_ARMS=pyplan SHIELD=1 GOVERNOR=1 PYTHON_BIN=<python with torch> PYTHON=<analysis python> TRAIN_CORE=<cpu other than the timing core> CPU=<force the timing core> QUICK=1 FOLDS=4 SESSIONS=3 REPS=5 E2E_SESSIONS=3 E2E_REPS=3 NOISE_MAX=1.10
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd); B=${1:?build_dir}; W=${2:?work_dir}; shift 2
if [ $# -gt 0 ]; then PH="$*"   # explicit phases, e.g.: run_exp3.sh build work exp3e2e exp3report   (with E2E_ARMS=pyplan to time only that arm)
else PH="env exp3tab noise"; [ -n "${THIN_TABLE:-}" ] && PH="$PH exp3models"; PH="$PH exp3e2e exp3folds exp3report"; fi
exec "$HERE/run_pipeline.sh" "$B" "$W" "$PH"
