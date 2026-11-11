#!/usr/bin/env bash
# experiment 3 (single einsum node, hand-written Python variants) with the deployment decision: legacy planner / cold compiled-in / ForeSum+gateway (models trained on the whole table v4), interleaved per case and repetition, core 0
cd /home/claude/agree; export LD_LIBRARY_PATH=/tmp/pt_env/lib; B=/tmp/cfg_avx2; EXP=/home/claude/exp/experiments; O=/home/claude/exp/exp2; M=/home/claude/exp/modelsAll; PY=/tmp/pt_env/bin/python
cfg=$EXP/jit_memory.yaml
for case in $($B/bench_yaml --config $cfg --list); do
  for rep in 1 2 3; do
    taskset -c 0 $B/bench_yaml --config $cfg --case $case --impl std --engine legacy --variant jit --csv $O/cpp_legacy.csv 2>/dev/null
    taskset -c 0 $B/bench_yaml --config $cfg --case $case --impl std --engine auto --cold --variant jit --csv $O/cpp_cold.csv 2>/dev/null
    env LOGDS_EXPERTS=$M/experts.txt LOGDS_STUDENT=$M/student.txt LOGDS_GATEWAY=$M/gateway.txt taskset -c 0 $B/bench_yaml --config $cfg --case $case --impl std --engine auto --cold --variant jit --csv $O/cpp_fs.csv 2>/dev/null
    taskset -c 0 $PY python/examples/bench_yaml.py --config $cfg --case $case  --csv $O/python.csv 2> >(grep -v -i warn >&2) || true
  done
done
echo DONE
