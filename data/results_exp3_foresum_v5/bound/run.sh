#!/usr/bin/env bash
# experiment 3 (1d), apples to apples against the pre-built Python variants: the sparse inputs are bound natively (--sparse-inputs, no conversion charged to C++), legacy / cold / ForeSum+gateway (v5 models). Core 0, interleaved, 3 reps. Python column: exp3b/python.csv (same suite, same machine, earlier the same day).
cd /home/claude/agree; export LD_LIBRARY_PATH=/tmp/pt_env/lib; B=/tmp/cfg_avx2; EXP=/home/claude/exp/experiments; O=/home/claude/exp/exp3c; M5=/home/claude/exp/modelsAll5
cfg=$EXP/einsum.yaml
FS5="LOGDS_EXPERTS=$M5/experts.txt LOGDS_STUDENT=$M5/student_fwd.txt LOGDS_STUDENT_BWD=$M5/student_bwd.txt LOGDS_GATEWAY=$M5/gateway.txt LOGDS_GATEWAY_BWD=$M5/gateway_bwd.txt"
for case in $($B/bench_yaml --config $cfg --list); do
  for rep in 1 2 3; do
    taskset -c 0 $B/bench_yaml --config $cfg --case $case --impl std --engine legacy --sparse-inputs --variant jit --csv $O/cpp_legacy.csv 2>/dev/null
    taskset -c 0 $B/bench_yaml --config $cfg --case $case --impl std --engine auto --cold --sparse-inputs --variant jit --csv $O/cpp_cold.csv 2>/dev/null
    env $FS5 taskset -c 0 $B/bench_yaml --config $cfg --case $case --impl std --engine auto --cold --sparse-inputs --variant jit --csv $O/cpp_fs.csv 2>/dev/null
  done
done
echo DONE
