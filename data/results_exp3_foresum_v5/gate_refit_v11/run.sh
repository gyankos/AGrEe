#!/usr/bin/env bash
# experiment 3 (1d) with the v7 deployment models (new route chainsp.pairwise.dense in the table): sparse inputs bound natively; ForeSum+gateway with the meta gate ON and OPEN. Core 0, interleaved, 3 reps. Python column: exp3b/python.csv.
cd /home/claude/agree; export LD_LIBRARY_PATH=/tmp/pt_env/lib; B=/tmp/cfg_avx2; EXP=/home/claude/exp/experiments; O=/home/claude/exp/exp3p; M=/home/claude/exp/modelsAll8
cfg=$EXP/einsum.yaml
FS="LOGDS_EXPERTS=$M/experts.txt LOGDS_STUDENT=$M/student_fwd.txt LOGDS_STUDENT_BWD=$M/student_bwd.txt LOGDS_GATEWAY=$M/gateway.txt LOGDS_GATEWAY_BWD=$M/gateway_bwd.txt"
for case in $($B/bench_yaml --config $cfg --list | grep star); do
  for rep in 1 2 3; do
    env $FS taskset -c 0 $B/bench_yaml --config $cfg --case $case --impl std --engine auto --cold --sparse-inputs --variant jit --csv $O/cpp_fs8p_gate.csv 2>/dev/null
    env $FS taskset -c 0 $B/bench_yaml --config $cfg --case $case --impl std --engine auto --cold --sparse-inputs --open-gate --variant jit --csv $O/cpp_fs8p_open.csv 2>/dev/null
  done
done
echo DONE
