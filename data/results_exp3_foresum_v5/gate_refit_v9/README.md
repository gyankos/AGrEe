# Gate refit v9 (cold labels, node slot) + experiment 3 re-run
Labels re-measured with fit_gate cold (no feedback, like bench --cold) and the routes timing through a per-node DecisionSlot (deployment cost). Gate val regret +11.7% (previous embedded gate: +67% on these labels), 5-fold CV +10.8%.
Experiment 3 (72 points; node_memo=32), geomean vs best pre-built Python / wins: gate 2.39x 66/72 (was 1.85x 62/72), open 2.15x 58/72, best-of 2.59x 66/72; vs fair Python 5.80x.
Per family (vs best): batched 2.43, chain3 2.62, spmm 3.62, star 1.42 (was 2.47).
Known regression: star (n>=512, d>=0.01) with bound sparse inputs: the gate picks Routes (dfused.star.dense) whose labels in fit_gate (0.034 ms) differ from the benchmark (0.099 ms) for the same route; dense is 0.032 ms. Hypothesis (not yet verified): in the tape the bound sparse input has no dense twin and the route densifies it per call, which the harness (dense data always present) does not pay.
