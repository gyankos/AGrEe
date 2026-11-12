#!/usr/bin/env bash
# deployment models (trained on the whole table v7, all routes incl. the new backward routes): cost models, experts (shared file), per-direction students, per-direction gateways
set -e; cd /home/claude/exp; export LD_LIBRARY_PATH=/tmp/pt_env/lib; TR=/tmp/cfg_avx2/tune_routes; PY=/tmp/pt_env/bin/python; H=/home/claude/agree/scripts; O=modelsAll7; T=table_thin_v7.csv
taskset -c 1 $TR fit $T $O/models.txt > $O/fit.log 2>&1
taskset -c 1 $TR estimate $T --models $O/models.txt --write $O/est.csv > $O/est.log 2>&1
taskset -c 1 $PY $H/expert_stack.py $T $T $O/est.csv --seed 7 --all --export $O/experts.txt > $O/experts.log 2>&1
for P in fwd bwd; do taskset -c 1 $PY $H/student_stack.py $T $T $O/est.csv --seed 7 --all --phase $P --export-student $O/student_$P.txt > $O/student_$P.log 2>&1; done
taskset -c 1 $PY $H/model_selection/fit_gateway.py $T $O/gateway --phase fwd > $O/gateway.log 2>&1
taskset -c 1 $PY $H/model_selection/fit_gateway.py $T $O/gateway_bwd --phase bwd --classes classes.tsv > $O/gateway_bwd.log 2>&1
echo DONE
