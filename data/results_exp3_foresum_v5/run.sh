#!/usr/bin/env bash
# experiment 3 (1d) re-measured: same suite (einsum.yaml), same protocol/flags as exp3/run.sh; engines legacy / cold / ForeSum+gateway with the v4 deployment models (fs4, as before) and with the v5 models (fs5: per-direction students and gateways, new backward routes). Core 0, interleaved, 3 reps.
cd /home/claude/agree; export LD_LIBRARY_PATH=/tmp/pt_env/lib; B=/tmp/cfg_avx2; EXP=/home/claude/exp/experiments; O=/home/claude/exp/exp3b; M4=/home/claude/exp/modelsAll; M5=/home/claude/exp/modelsAll5; PY=/tmp/pt_env/bin/python
cfg=$EXP/${SUITE:-einsum}.yaml
FS5="LOGDS_EXPERTS=$M5/experts.txt LOGDS_STUDENT=$M5/student_fwd.txt LOGDS_STUDENT_BWD=$M5/student_bwd.txt LOGDS_GATEWAY=$M5/gateway.txt LOGDS_GATEWAY_BWD=$M5/gateway_bwd.txt"
for case in $($B/bench_yaml --config $cfg --list); do
  for rep in 1 2 3; do
    taskset -c 0 $B/bench_yaml --config $cfg --case $case --impl std --engine legacy --variant jit --csv $O/cpp_legacy.csv 2>/dev/null
    taskset -c 0 $B/bench_yaml --config $cfg --case $case --impl std --engine auto --cold --variant jit --csv $O/cpp_cold.csv 2>/dev/null
    env LOGDS_EXPERTS=$M4/experts.txt LOGDS_STUDENT=$M4/student.txt LOGDS_GATEWAY=$M4/gateway.txt taskset -c 0 $B/bench_yaml --config $cfg --case $case --impl std --engine auto --cold --variant jit --csv $O/cpp_fs4.csv 2>/dev/null
    env $FS5 taskset -c 0 $B/bench_yaml --config $cfg --case $case --impl std --engine auto --cold --variant jit --csv $O/cpp_fs.csv 2>/dev/null
    taskset -c 0 $PY python/examples/bench_yaml.py --config $cfg --case $case --hand --variants none --csv $O/python.csv 2> >(grep -v -i warn >&2) || true
  done
done
echo DONE
