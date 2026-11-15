# gate refit v11 = v10 + 300 extra star-family training points (grid `trainstar`: sizes 32-384, densities 0.03-0.25, none of the experiments' cells); experts and student unchanged
Gate regret vs oracle: train +5.0 %, validation +7.6 % (v10: +4.9 % / +11.5 %). Train set = gate_refit_v10/train.csv.gz + train_star_extra.csv.gz.
Experiment 3, star cases only (3 reps, median, core 0): star_n64_d0.1 fwd_bwd 0.140 -> 0.0128 ms (v10 -> v11); star geomean vs best Python 1.89x -> 2.19x, wins 16 -> 17 of 18. Remaining loss: star_n512_d0.01 fwd_bwd (0.173 vs 0.155 ms).
Other families were not re-run with this gate (the gate changed only where star routes apply; to be confirmed in the final full run).

> **CORRECTION (2026-11-13):** the labels behind this gate (gate7g) were measured while a stray second measurement loop was running on core 0 (each point measured twice, with contention; 5894 train rows vs a grid of 3216). Treat the gate and the regret figures above as superseded by gate_refit_v12. The experiment-3 timings in this directory were taken after all loops had finished and are valid measurements.
