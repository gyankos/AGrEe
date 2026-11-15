#!/usr/bin/env bash
# gate labels measured with the CURRENT engine and the v7 ForeSum models deployed (what the engine actually runs under the gate), free and BOUND inputs, bigger shapes. Core 0, one grid point per process.
export LD_LIBRARY_PATH=/tmp/pt_env/lib; FG=/tmp/cfg_avx2/fit_gate; O=/home/claude/exp/gate7e; M=/home/claude/exp/modelsAll8
export LOGDS_EXPERTS=$M/experts.txt LOGDS_STUDENT=$M/student_fwd.txt LOGDS_STUDENT_BWD=$M/student_bwd.txt LOGDS_GATEWAY=$M/gateway.txt LOGDS_GATEWAY_BWD=$M/gateway_bwd.txt
for g in train val; do
  N=$(taskset -c 0 $FG measure --grid $g --count 1 | tail -1)
  for ((i=0;i<N;i++)); do
    timeout 600 taskset -c 0 $FG measure --grid $g --index $i --csv $O/$g.csv 2>>$O/err.log || echo "$g $i failed" >> $O/failed.log
  done
done
echo DONE
