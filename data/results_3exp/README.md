# Benchmark data of the three experiments (2026-11-06)
Schema of every CSV: suite,case,attrs,impl,variant,engine,phase,threads,reps,median_ms,min_ms,err_out,err_grad,extra (extra = engine counters: auto_used, gated_dense, memo_hits, convert_ms, pinned_hits, sparse_inputs, gated_legacy, dense_fused, calls). One thread, core 0, 3 repetitions per row (the summaries take the median of the repetitions' medians).

* `all.csv`  the merged table behind `summary.md`: Python rows from session 1, std C++ rows from the interleaved run, numcpp rows from the numcpp run.
* `summary.md`  per-group speed-ups and regrets, per backend; `tensors.csv` (+ `tensors_sparse_operands.md`)  rank, dimensions, nnz, density of every tensor.
* `raw/session1_std_legacy_cold_python.csv`  first run: C++ std legacy + auto-cold (binary before the later auto optimisations: no row-sum sharing) and ALL Python variants (eager/script/script_fused, hand-written dense/sparse variants, `*_pre` = sparse tensors built outside the timing).
* `raw/std_warm_auto_session2.csv`, `raw/std_auto_bound_session2.csv`  warm auto / auto+bound from a later session: NOT comparable with session-1 legacy (machine drift of 10-17% between sessions). Kept for the record only.
* `raw/std_all_engines_interleaved.csv`  the comparable std C++ data: legacy, auto-cold, auto (warm), auto+bound measured case by case in ONE run (latest binary). `raw/numcpp.csv`  same for numcpp (2-D cases only).
* `configs/`  the generated experiment configs and model files (tensors are not stored: `scripts/gen_experiments.py --out DIR` regenerates them deterministically). `../results_prev_full/`  the earlier full run (older binary, einsum + Linear-as-einsum suites) for reference.
Caveats: Python numbers carry the session-1 machine state (+-10-15% vs C++ columns); medians of 3 repetitions jitter up to +-25% on the largest cases (e.g. chain3 n=8192, d=0.001).
