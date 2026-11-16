#!/bin/bash
# STEP 1
#SHIELD=1 GOVERNOR=1 WORKLOAD=thin scripts/exp3/run_table.sh wl_thin build_intel table 3 3 5
#SHIELD=1 GOVERNOR=1 scripts/exp3/run_python.sh wl_thin py_thin 3 3
#SHIELD=1 GOVERNOR=1 COVER=0 WORKLOAD=exp3 scripts/exp3/run_table.sh wl_exp3 build_intel table_exp3 3 3 5
#SHIELD=1 GOVERNOR=1 WORKLOAD=exp3 BUILD=build_intel scripts/exp3/run_python.sh table_exp3/experiments py_exp3 3 3

# STEP 2
SHIELD=1 GOVERNOR=1 WL_DIR=wl_thin TABLE_DIR=table \
  scripts/run_1bc.sh build_intel work "table"

# 2) Python timings of the thin workload (forward only)
SHIELD=1 GOVERNOR=1 PYTHON_BIN=/home/gyankos/AGREE/pyenv WL_DIR=wl_thin PY_DIR=py_thin \
  scripts/run_1bc.sh build_intel work "python"

# 3) train on core 1, time the real automatic pick on core 0, analyse and plot
WL_DIR=wl_thin TABLE_DIR=table PY_DIR=py_thin \
  scripts/run_1bc.sh build_intel work "prep train ablate analyze"
