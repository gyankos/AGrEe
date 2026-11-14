# Gate refit v8 + experiment 3 re-run
Gate trained on labels re-measured with the v8 models (canonical-legacy fix, phase-correct harness): val regret +12.4% (embedded v7d gate: +71% on these labels), 5-fold CV +7.3%.
Experiment 3 (72 points), geomean speedup vs best pre-built Python / wins: gate 1.85x 62/72 (was 1.62x 55/72); open gate 1.53x 50/72; best-of 2.32x 68/72. Vs fair Python: gate 4.48x.
Per family (vs best): batched 1.56 (was 0.93), chain3 1.50, spmm 2.02, star 2.47.
Remaining losses: chain3 n512 d<=0.01 (gate picks dense, 0.24 ms; open gate 0.057 ms), spmm n512 d0.001 fwd_bwd, batched n1024 d0.001.
