# Experiment 3 (1d): real timings for the learned models

What the scripts measure, and what to send back. Nothing here is a mock: every number comes from the project's own binaries on your machine.

## 0. Prerequisites
* Build the repo (same flags as before, AVX2 config) so that `tune_routes` and `bench_yaml` exist in `<build>`; keep the build directory.
* `tune_routes` of THIS commit writes the spread of the repeats (`ms_q25 ms_q75 ms_min ms_max ms_mad reps_done`): a binary built before this commit stores only the median, so do not reuse an old build.
* `python3` with the standard library only for the runner. `merge_exp3.py` needs pandas (can be run on the results here).
* For `e2e`: `experiments/einsum.yaml` + tensors from `python scripts/gen_experiments.py --out experiments --suite einsum` (needs torch / numpy / pyyaml), and a model directory (see 3).

## 1. Cores and cross-talk (do this first, 2 minutes)
`select_cores.py` (yours) picks physical cores away from CPU 0; `--shield` additionally runs every item under `sudo cset shield --exec` and removes the shield at the end.
```
python3 scripts/exp3/make_exp3_queries.py exp3/queries.tsv
python3 scripts/exp3/run_exp3.py check --queries exp3/queries.tsv --build-dir BUILD --out exp3/check --cores 2 [--shield]
```
It times 3 queries alone on one core and then on all selected cores AT THE SAME TIME and prints the slowdown. About 1.00-1.03: running cores in parallel is safe. Above 1.10: use `--cores 1`. (Shared L3 and memory bandwidth can make parallel timing differ; I will not assume it.)

## 2. Route labels (the data for the experts / student / teacher)
Which tensors are timed (choose one):
* **exact experiment-3 tensors (recommended)**: `python3 scripts/exp3/make_exp3_cases.py --exp experiments --out exp3/cases` links the files that `gen_experiments.py --suite einsum` wrote into a `tune_routes measure` case directory; add `--cases-dir exp3/cases` to the `routes` command below. Every session and repeat times the SAME tensors.
* default (no `--cases-dir`): same shapes and densities, but `tune_routes add-eq` draws its own tensor from the spec (uniform random pattern, a fixed seed per query: identical in every session, but not the .npy files of experiment 3).
```
python3 scripts/exp3/run_exp3.py routes --queries exp3/queries.tsv --build-dir BUILD --out exp3/routes --cores 2 --sessions 4 --reps 7 [--shield]
python3 scripts/exp3/merge_exp3.py exp3/routes
```
* 36 queries = the 36 cases of experiment 3 with exactly their shapes and densities (spmm, chain3, star, batched; forward + the gradient einsums), every applicable route, binding `native` (the sparse input bound as in experiment 3), deliveries dense / coo / stream. Add `--bind native,all:pinned,all:fresh` for the training-table bindings: ~10-15x more time per query (a single chain3 n=512 query took 480 s per session with them).
* One SESSION = one pass over the 36 queries in a seeded random order on one core; sessions are spread over the cores. Between-session offsets and heavy outliers are real and I model them, so use >= 3 sessions (4 recommended); `--reps 7` repeats inside every (query, route) and stores median / quartiles / min / max / MAD.
* One process per query (`taskset`), failures recorded as rows (`--isolate 1`: killed / timeout / oom), resumable: re-run the same command and finished items are skipped (`exp3/routes/done/`). Parts are written atomically.
* Do not build or run anything else on the selected cores while it runs. `runlog.csv` records the load and the clock frequency before every item.
* Send back: `exp3/routes/table_exp3_routes.csv`, `meta.json`, `runlog.csv`.

## 3. End-to-end arms (needs the models to compare)
```
python3 scripts/exp3/run_exp3.py e2e --build-dir BUILD --config experiments/einsum.yaml --out exp3/e2e --cores 2 --sessions 3 --reps 3 \
        --models MODELDIR --python /path/to/python-with-torch
```
Arms: `legacy`, `cold` (compiled-in decision), `fs_gate` / `fs_open` (ForeSum with experts / student / gateway from MODELDIR, meta gate on / open) and `python` (hand-written variants). Interleaved per (case, rep). Run it only against the final model directory: the route labels of section 2 do not depend on any model.
The new teacher / student is not exported to C++ yet, so today `fs_*` runs the current CART experts (the baseline arm); the new model will be one more arm.
