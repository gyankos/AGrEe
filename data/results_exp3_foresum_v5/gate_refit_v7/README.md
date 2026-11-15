# Gate refit (v7) - experiment 3 (1d)

Why the gate was wrong (found by measurement, in order):
1. Labels of the gate (`fit_gate`) were stale/coarse: grid stopped at n=4096, no bound (pinned) sparse inputs, no operand count/direction features, no wide-batched family.
2. The "Routes" label of every batched/spmm point was a DENSE timing: the hand-set pre-gate (`spmm_over_gemm`) still ran when the learned gate was only disabled (`gated_dense` 100% of calls). Harness now uses exactly `--open-gate`.
3. In the engine the hand-set ratio gate overruled a ROUTES verdict of the learned gate and charged conversion even to bound operands. It now applies only when the learned gate has not decided.
4. Fused dense star kernels were not registered routes (`dfused.star.dense`) and chainsp had no rows; XL workloads (numel 5e7/1e8) were missing from the table (table v7 = v6 + xl_new + dfstar_new).

Experiment 3, 72 points, ForeSum+gateway, bound sparse inputs, core 0, median of 3 reps (`exp3_final/exp3_v7j_table.csv`):

| variant | vs fair Python | vs best pre-built Python (wins/72) |
|---|---|---|
| v6 gate (old) | 2.41x | 0.99x (43) |
| v7 models, old gate | 2.52x | 1.04x (47) |
| v7 models, refit gate (labels corrected) | 3.93x | 1.62x (55) |
| v7 models, gate open | 3.43x | 1.42x (45) |
| best of gate/open (oracle) | 5.30x | 2.19x (64) |

Per family vs best pre-built: batched 0.60->0.93x, chain3 0.51->1.48x, spmm 1.35->2.02x, star 2.36->2.51x.
Remaining losses: tiny cases (batched n<=256, chain3 n512: below `min_dense_work_ns` the hand gate still runs), spmm n8192 fwd_bwd (~14 ms vs 5.7 ms: models/kernels, not the gate), star with the gate open (0.54x: the gate rescues it).
Gate validation (disjoint shapes, 1040 pts): regret +10.2% vs oracle (old gate +60%); 5-fold CV +7.9%.
`runs/` has the scripts (xl.sh, modelsAll7*.sh, gate label measurement, experiment 3).
