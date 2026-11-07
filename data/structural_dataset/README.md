# Structural route dataset (measured labels, structural inputs)

- `route_timings.csv`: every route that accepts each of 830 queries, timed on core 0 (`tune_routes add-eq`, 2 reps, median). `want=any` = native output, `want=dense` = run + conversion to a dense result (what the tape consumes). 438 experiment-style queries (forward and gradient einsums, sizes/densities beyond the experiments) + 400 random equations (rank up to 8, random label roles, transposed forms, sparse x sparse).
  The query is fully described by the case name `eq|<equation with , as +>|<spec>&<spec>` (S:dims:density / D:dims); random operands, seeds in `collect_commands.sh`.
- `learner_report.txt`: `scripts/fit_route_learner.py` output (regret per policy under random 5-fold, two extrapolation splits by dense FLOP, and random-equations -> experiment-equations transfer). Inputs of the learners are structural only (ranks, log2 extents padded to 8, densities, exact FLOP/nnz/byte counts); labels are the measured times; no predicted time is an input.
- `learner_fit.json`: the fitted per-route power-law model, the softmax score and the regret tree (arrays), for a compact C++ dump.
- `cost_model_shipped_picks.csv`: what the registry (`choose`, shipped models) ranks first/second/third on every query.
Limits: noise (2 reps) puts a floor under every regret; the pinned-COO flag is not in this dataset (add-eq has no bound operands).
