#!/usr/bin/env bash
# the new sparse-chain route (chainsp.pairwise.dense) on every chain3 / star base case of the thin workloads, forward and every backward case (native binds), core 0, one process per case
export LD_LIBRARY_PATH=/tmp/pt_env/lib; O=/home/claude/exp/newk/chainsp_new.csv
tail -n +2 /home/claude/exp/newk/chainsp_bases.csv | while IFS=, read b d fam; do
  [ -e $d/$b.o0.dims.npy ] || continue
  timeout 600 taskset -c 0 /tmp/cfg_avx2/tune_routes measure $d $O --only "$b" --backward 1 --routes chainsp.pairwise.dense --bind native --stream 1 --threads 1 --isolate 1 --mem-limit-gb 6 --case-timeout 300 --reps 3 >/dev/null 2>&1 || echo "fail $b"
done
echo CHAINSP_DONE
