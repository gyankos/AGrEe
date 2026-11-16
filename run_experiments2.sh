#!/bin/bash
SHIELD=1 GOVERNOR=1 WORKLOAD=thin scripts/exp3/run_table.sh wl_thin build_intel table 3 3 5
SHIELD=1 GOVERNOR=1 scripts/exp3/run_python.sh wl_thin py_thin 3 3
SHIELD=1 GOVERNOR=1 COVER=0 WORKLOAD=exp3 scripts/exp3/run_table.sh wl_exp3 build_intel table_exp3 3 3 5
SHIELD=1 GOVERNOR=1 WORKLOAD=exp3 BUILD=build_intel scripts/exp3/run_python.sh table_exp3/experiments py_exp3 3 3
