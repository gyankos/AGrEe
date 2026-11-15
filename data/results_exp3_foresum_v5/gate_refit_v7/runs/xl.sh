#!/usr/bin/env bash
# missing training data at the scale of experiment 3 (rank-2 chain3 / star / batched, numel 5e7 and 1e8: the thin workloads stop at 1e7) with EVERY route (incl. chainsp, dfused.star), forward + every backward case, native binds;
# then the new dense star route on all existing star bases (all three thin workload sets). Core 0, one process per case.
export LD_LIBRARY_PATH=/tmp/pt_env/lib; TR=/tmp/cfg_avx2/tune_routes; N=/home/claude/exp/newk
taskset -c 0 $TR measure /tmp/wl_thin_xl $N/xl_new.csv --backward 1 --bind native --stream 1 --threads 1 --isolate 1 --mem-limit-gb 6 --case-timeout 900 --reps 3 > $N/xl.log 2>&1 || echo "xl failed"
for d in /tmp/wl_thin /tmp/wl_thin_large /tmp/wl_thin_small; do
  taskset -c 0 $TR measure $d $N/dfstar_new.csv --only star_ --backward 1 --routes dfused.star.dense --bind native --stream 1 --threads 1 --isolate 1 --mem-limit-gb 6 --case-timeout 300 --reps 3 >> $N/dfstar.log 2>&1 || echo "dfstar failed $d"
done
echo XL_DONE
