# gate refit v10 (engine with node decision cache, dense_args star path, tape fallback present but not entered)
Labels re-measured on core 0 (fit_gate measure, set_cold, modelsAll8): 5894 train / 3620 validation points.
Gate (CART depth 5): regret vs oracle train +4.9 %, validation +11.5 % (the previously embedded gate: +68.2 % / +72.3 % on these labels).
Experiment 3 (run.sh, 3 reps, median, core 0) vs exp 3m, geomean speedup vs best Python: gate 2.39x -> 2.65x (wins 66 -> 70 of 72), open 2.15x -> 2.54x; vs fair Python 5.80x -> 6.42x. Star family 1.42x -> 1.89x.
Losses vs best Python (3n gate): star_n512_d0.01 fwd_bwd (0.190 vs 0.155 ms), star_n64_d0.1 fwd_bwd (0.140 vs 0.052 ms; the gate now opens where the previous gate chose dense: 0.0137 ms in a single check - a regression of this gate, not tuned away).
