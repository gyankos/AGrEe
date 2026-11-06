# Benchmark data

All timings: 1 thread, pinned to one core (taskset), medians over repetitions; 2-core / 7 GB machine. CSV schema: suite,case,attrs,impl,variant,engine,phase,threads,reps,median_ms,min_ms,err_out,err_grad,extra
(err_* = max relative error against the float64 reference; extra = engine counters).

## results_3exp/  (three experiments, 2026-11-05/06)
- `all.csv`        FINAL merged table behind `summary.md`: Python rows from session 1, C++ std rows (legacy, auto-cold, auto, auto+bound) from ONE interleaved run, C++ numcpp rows from one interleaved run.
- `raw_std_all_engines_interleaved.csv`, `raw_numcpp.csv`  the interleaved C++ runs (use these for any C++ engine comparison). numcpp skips the 3-D cases (star, batched).
- `raw_session1_std_legacy_cold_python.csv`  first session (legacy + auto-cold + Python). Legacy ran 10-17% slower than in later sessions: do not compare its C++ rows with later C++ rows; its Python rows are the Python reference of `all.csv` (so Python-vs-C++ ratios carry that drift).
- `raw_session2_*_not_interleaved.csv`  warm auto / auto+bound measured in a separate session from legacy: kept for transparency only, superseded by the interleaved run.
- `tensors.csv`  every tensor of every case: rank, dims, numel, nnz, density.
- `summary.md`   speed-ups / regret per group; per-workload table for the einsum suite.
- Experiments: 1 = jit (suite jit_gated_mlp), 2 = jit_memory (jit_gated_mlp_memory: + prototype memory/gate einsums with sparse P), 3 = einsum (single-node sparse suite, vs hand-written Python variants only).
- Engines: legacy; auto-cold (compiled-in models + tree, no feedback/exploration); auto (full engine); auto+bound (sparse inputs bound as COO).
- Binary: commit 09e035c (row-sum sharing included) for the interleaved runs; session 1 used 941ed3d without row-sum sharing.

## results_full/  earlier full run (2190 rows, 2026-11-05, frozen binary before the star-backward kernel): einsum + jit_einsum (old Linear->einsum model) suites, auto vs auto-prev (hand-set gate) vs Python.

## gate_meta/  training (564 rows) and validation (370 rows) measurements of the meta gate (fit_gate measure): per row the features, the measured times of Legacy / Dense / Routes, and the model predictions.

## experiments_config/  the generated configs and model files (no tensors: 400+ MB). Regenerate deterministically:
    python scripts/gen_experiments.py --out experiments --suite all
