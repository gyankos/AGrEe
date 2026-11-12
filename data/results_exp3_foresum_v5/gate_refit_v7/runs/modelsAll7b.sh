#!/usr/bin/env bash
set -e; cd /home/claude/exp; export LD_LIBRARY_PATH=/tmp/pt_env/lib; TR=/tmp/cfg_avx2/tune_routes; PY=/tmp/pt_env/bin/python; H=/home/claude/agree/scripts; O=modelsAll7; T=table_thin_v7.csv
taskset -c 1 $PY $H/student_stack.py $T $T $O/est.csv --seed 7 --all --phase bwd --export-student $O/student_bwd.txt > $O/student_bwd.log 2>&1 || echo "student_bwd failed $?"
taskset -c 1 $PY $H/model_selection/fit_gateway.py $T $O/gateway --phase fwd > $O/gateway.log 2>&1 || echo "gw fwd failed $?"
taskset -c 1 $PY $H/model_selection/fit_gateway.py $T $O/gateway_bwd --phase bwd --classes classes.tsv > $O/gateway_bwd.log 2>&1 || echo "gw bwd failed $?"
echo DONE
