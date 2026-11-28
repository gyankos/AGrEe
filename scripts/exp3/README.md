# Experiment 3 (1d): real timings for the learned models

What the scripts measure, and what to send back. Nothing here is a mock: every number comes from the project's own binaries on your machine.

## 0. Prerequisites
* Build the repo (same flags as before, AVX2 config) so that `tune_routes` and `bench_yaml` exist in `<build>`; keep the build directory.
* `tune_routes` of THIS commit writes ONE ROW PER REPETITION (`ms` of that run, `rep_idx` = its order, `session` on every row) with `--rep-rows 1`, which the runner passes; a binary built before this commit stores only the median, so do not reuse an old build. The spread, the outliers and the between-session offsets are derived from the repeated rows by the model code, never pre-summarised.
* `python3` with the standard library only for the runner. `merge_exp3.py` needs pandas (can be run on the results here).
* For `e2e`: `experiments/einsum.yaml` + tensors from `python -m logds.AGREE.data_gen.gen_experiments --out experiments --suite einsum` (needs torch / numpy / pyyaml), and a model directory (see 3).

## 1. Cores and cross-talk (do this first, 2 minutes)
`select_cores.py` (yours) picks physical cores away from CPU 0; `--shield` additionally runs every item under `sudo cset shield --exec` and removes the shield at the end.
```
python3 -m logds.AGREE.data_gen.make_exp3_queries exp3/queries.tsv
python3 -m logds.AGREE.experiments.exp3.run_experiment3 check --queries exp3/queries.tsv --build-dir BUILD --out exp3/check --cores 2 [--shield]
```
It times 3 queries alone on one core and then on all selected cores AT THE SAME TIME and prints the slowdown. About 1.00-1.03: running cores in parallel is safe. Above 1.10: use `--cores 1`. (Shared L3 and memory bandwidth can make parallel timing differ; I will not assume it.)

## 2. Route labels (the data for the experts / student / teacher)
Which tensors are timed (choose one):
* **exact experiment-3 tensors (recommended)**: `python3 -m logds.AGREE.data_gen.make_exp3_cases --exp experiments --out exp3/cases` links the files that `gen_experiments.py --suite einsum` wrote into a `tune_routes measure` case directory; add `--cases-dir exp3/cases` to the `routes` command below. Every session and repeat times the SAME tensors.
* default (no `--cases-dir`): same shapes and densities, but `tune_routes add-eq` draws its own tensor from the spec (uniform random pattern, a fixed seed per query: identical in every session, but not the .npy files of experiment 3).
```
python3 -m logds.AGREE.experiments.exp3.run_experiment3 routes --queries exp3/queries.tsv --build-dir BUILD --out exp3/routes --cores 2 --sessions 4 --reps 7 [--shield]
python3 -m logds.AGREE.experiments.exp3.reports.merge_exp3 exp3/routes
```
* 36 queries = the 36 cases of experiment 3 with exactly their shapes and densities (spmm, chain3, star, batched; forward + the gradient einsums), every applicable route, binding `native` (the sparse input bound as in experiment 3), deliveries dense / coo / stream. Add `--bind native,all:pinned,all:fresh` for the training-table bindings: ~10-15x more time per query (a single chain3 n=512 query took 480 s per session with them).
* One SESSION = one pass over the 36 queries in a seeded random order on one core; sessions are spread over the cores. Between-session offsets and heavy outliers are real and I model them, so use >= 3 sessions (4 recommended); `--reps 7` repeats inside every (query, route) and stores every repetition as its own row.
* One process per query (`taskset`), failures recorded as rows (`--isolate 1`: killed / timeout / oom), resumable: re-run the same command and finished items are skipped (`exp3/routes/done/`). Parts are written atomically.
* Do not build or run anything else on the selected cores while it runs. `runlog.csv` records the load and the clock frequency before every item.
* Send back: `exp3/routes/table_exp3_routes.csv`, `meta.json`, `runlog.csv`.

## 3. End-to-end arms (needs the models to compare)
```
# MODELDIR (once, from the whole thin table; core 1, resumable, ~minutes):
scripts/exp3/make_models.sh work/table.csv MODELDIR BUILD
# -> experts.txt student_fwd.txt student_bwd.txt gateway.txt gateway_bwd.txt (+ models.txt, est.csv)
python3 -m logds.AGREE.experiments.exp3.run_experiment3 e2e --build-dir BUILD --config experiments/einsum.yaml --out exp3/e2e --cores 2 --sessions 3 --reps 3 \
        --models MODELDIR --python /path/to/python-with-torch
```
Arms: `legacy`, `cold` (compiled-in decision), `fs_gate` / `fs_open` (ForeSum with experts / student / gateway from MODELDIR, meta gate on / open) and `python` (hand-written variants). Interleaved per (case, rep). Run it only against the final model directory: the route labels of section 2 do not depend on any model.
The new teacher / student is not exported to C++ yet, so today `fs_*` runs the current CART experts (the baseline arm); the new model will be one more arm.

## 4. The route table the models are trained on (re-measured with repeated rows)
The table of configuration A has ONE row (the median of 5 runs, one session) per (case, route, delivery): no repeated rows, so no spread or jitter can be learned. `run_experiment3.py table` measures it again, every repetition as its own row, in several sessions (a between-session offset is jitter the model must see; the first repetition of a cell is also systematically slower, which the rows keep).
```
# 0. WHICH TENSORS: WORKLOAD=thin (default; experiments 2 = 1b/1c, 507 cases, the original configuration of the branch start) | all (1385-case grid) | exp3 (experiment 3 = 1d, the 36 exact
#    tensors; needs torch + pyyaml) | dir (an existing directory). run_table.sh generates the workload by itself when <workload> has no manifest2.csv; the manual commands below are the same.
# 1. the workload (generated, deterministic; 507 cases, ~5000 small files) and its check
python3 -m logds.AGREE.data_gen.gen_current_dataset wl_thin --workers 4          # needs numpy
(cd wl_thin && sha256sum -c --quiet ../data/route_tree/1c_config_A/wl_thin.sha256)   # prints nothing when every file is identical
# 2. everything else in one go: pick + isolate + pin the fastest physical cores, cross-talk check (falls back to one core above 1.10), the sessions, the merge. Resumable.
SHIELD=1 GOVERNOR=1 WORKLOAD=thin scripts/exp3/run_table.sh wl_thin BUILD table 3 3 5        # <workload> <build> <out> [cores=3] [sessions=3] [reps=5]   (WORKLOAD=exp3 scripts/exp3/run_table.sh wl_exp3 BUILD table_exp3 3 3 5 for the experiment-3 tensors)
```
* Same settings as the table of configuration A (reps 5, native binding, forward + gradients, deliveries dense / coo / stream, one process per case, 6 GB and 600 s per case), plus the 96 `cover` cases (every registered algorithm on its witness query). `--cover-scales ""` skips them.
* `python/logds/AGREE/experiments/commons/bench_cores.py` does the core handling (also usable alone): `select N` ranks the PHYSICAL cores by the speed they have right now (a short spin loop pinned to each core, one at a time; cpufreq as a fallback), keeps one logical cpu per core, avoids cpu 0, prefers already-isolated cores and stays on one NUMA node; `shield N [--governor]` isolates them with `sudo cset shield` together with their SMT siblings, which stay idle; `run CPU -- cmd` pins a command; `release` removes the shield. The kernels are single-threaded: N cores = N sessions at the same time, each pinned to its own core. `SHIELD=1` needs `sudo` and `cpuset` (`apt install cpuset`); without it the jobs are only pinned with `taskset`.
* One item = one case in one process; one SESSION = one pass over all cases in a seeded random order on one core. Time: ~1.7 hours of one core of the 2.1 GHz sandbox per session; `run_table.sh` checks the cross-talk first and falls back to one core by itself.
* The new q.* columns (the layout of the first three operands: sparse/dense, stored entries, contracted-axis runs, inner block, output order) are written by this build; they are what tells the two gradients of an outer product apart.
* Send back: `table/run/table_reps.csv.gz` (one slim row per repetition: case, route, want, thr, status, ms, rep_idx, session, core), `table/run/table_cells.csv.gz` (one row per cell with every feature column and the median), `meta.json`, `runlog.csv`. A table measured on another machine is NOT comparable with one measured here: the whole pipeline (experts, student, GBM) is retrained on the new table, so train and test splits must both come from it.

Python dependencies: `pip install -r requirements.txt` (repo root; `requirements-extra.txt` adds LightGBM, Optuna, pytest). `run_table.sh` checks the modules it needs before it starts measuring.

## 5. The Python counterpart (for the optional gate and the comparison)
`run_table.sh` measures only the C++ routes. The Python times come from `run_python.sh`, with the same core handling (`SHIELD=1 GOVERNOR=1 CPUS=...`), one thread, one session per core:
```
# experiments 2 (1b/1c): python/logds/AGREE/experiments/exp1bc/scale_python3.py on the thin workload, every Python route timed from the same COO input, conversions charged (FORWARD only); one CSV per session
PYTHON_BIN=/path/to/python-with-torch SHIELD=1 GOVERNOR=1 scripts/exp3/run_python.sh wl_thin py_thin 3 3
# experiment 3 (1d): the hand-written PyTorch variants of the 36 cases, forward + backward (run_experiment3.py e2e --arms python)
WORKLOAD=exp3 BUILD=BUILD PYTHON_BIN=/path/to/python-with-torch scripts/exp3/run_python.sh table_exp3/experiments py_exp3 3 3
```
Send back `py_thin/py3_s*.csv` (+ `python_env.txt`) and `py_exp3/` (parts, meta.json, runlog.csv). Do not run it at the same time as the C++ table: both want the quiet cores.

## 6. Experiment 1 (1a) on your machine
`run_exp1.sh <build_dir> <out_dir>` measures the JIT gated-MLP pipeline (batch / width / depth sweeps, fwd and fwd+bwd): C++ backends std and numcpp (baseline engine only: the pipeline has no einsum node, so the ForeSum engines and gates are not involved) against PyTorch eager / script, on one fast physical core (`CPU=n` to force one; `SHIELD=1 GOVERNOR=1` as above), then runs `analyze_1a.py` (the comparison table) and `compare_exp1.py` (the same tables next to the reference run `data/results_3exp/all.csv`, the machine factor, the scalability sweeps with a plot and the compliance checks). The build must contain `bench_yaml`; set `MKL_ROOT` if it was built with MKL. A few minutes per backend. Send back `<out>/analysis/`, `all.csv`, `cores.log`, `python_env.txt`.

## 7. Experiments 1b / 1c in one command (phases)
`scripts/run_1bc.sh <build> <work> [phases]` chains: `table` -> `python` -> `prep` -> `train` -> `ablate` -> `analyze` (each resumable, each runnable alone). Typical:
```
SHIELD=1 GOVERNOR=1 PYTHON_BIN=/path/to/python-with-torch scripts/run_1bc.sh build work "table"      # ~2 h/session; then the Python timings WITHOUT the table running:
SHIELD=1 GOVERNOR=1 PYTHON_BIN=/path/to/python-with-torch scripts/run_1bc.sh build work "python"
scripts/run_1bc.sh build work "prep train ablate analyze"                                              # train on core 1, time the real automatic pick on core 0
```
Report: `work/report/1bc_summary.md` (1b: best C++ vs best Python for the three oracles A dense/no-stream, B dense/stream, C any delivery/stream = reference; 1c: L1 baseline / L2 cost model / L3 experts+student, regret vs oracle C, speed-up vs torch.einsum),
`diagnosis.md` (per variant: wrong-route loss vs decision/delivery cost, size tiers, worst cases, costly pick -> oracle confusions), `1b_oracles.png`, `1c_regret.png`. Send back `work/report/`, `work/ab/` and `work/table/run/*`.
Folder names are free: `WL_DIR=wl_thin TABLE_DIR=table PY_DIR=py_thin AB_DIR=... SPLIT_DIR=... REPORT_DIR=...` (defaults `work/wl_thin`, `work/table`, `work/py`, ...), so data produced by hand with run_table.sh / run_python.sh can be reused. The script is for the THIN workload (1b/1c); experiment 3 / 1d is section 2-5 above.

## 8. The whole pipeline on a clean machine: `scripts/run_pipeline.sh`
One command for experiments 1a, 1b/1c and 3 (1d = 1a + the einsum node), with the noise floor and held-out models; every phase is resumable and uses the pinning of `run_table.sh` (`SHIELD=1 GOVERNOR=1`).
```
pip install -r requirements.txt
SHIELD=1 GOVERNOR=1 PYTHON=python3 PYTHON_BIN=python3 scripts/run_pipeline.sh BUILD work            # all phases (many hours); QUICK=1 = smoke test
scripts/run_pipeline.sh BUILD work "env exp3tab noise"                                                # first only the clean-machine evidence (route table + noise floor of experiment 3)
```
Phases: `env exp3tab noise exp1a 1bc exp3models exp3e2e exp3folds exp3report` (see the header of the script). `noise` writes `work/exp3/noise/noise_floor.md`: within-session and between-session spread, first-repetition bias, and which cases are DECIDABLE (same best route in every session, runner-up slower than the noise); it stops the pipeline (exit 3) when the median between-session spread exceeds `NOISE_MAX` (1.10), because labels from that machine state are not clean.
Reports: `work/exp1a/analysis/`, `work/exp1bc/report/` (1bc_summary.md, diagnosis.md, 1b_oracles.png, 1c_regret.png), `work/exp3/report/` (exp3_report.md, exp3_speedup.png, exp3_scatter.png; models from the thin table) and `work/exp3/report_folds/` (K-fold cross-validation by base case on the experiment-3 table: every case is scored by models that did not train on it; every loss is printed next to the arm's own repetition spread, so a loss inside the noise is not read as a misclassification). The last lines of the run print the `tar` command with what to send back.


## 9. Model files: binary by default

`make_models.sh` writes `experts.bin` (fixed-width arrays; C++ loads it in about 1 ms for 3 MB instead of ~47 ms of `istream` parsing). `EXPERTS_TEXT=1` also writes the readable `experts.txt`;
`fit_expert_stack.py --export experts.bin [--export-text experts.txt]` is the same switch for a direct run, and `agree_pipeline.py --experts-text` for the whole pipeline. C++ reads either format.
An old model directory that has only `experts.txt` is converted, not retrained (`make_models.sh` does it, or by hand):

    python -m logds.AGREE.models.expert_stack.trees.cart.experts_io pack   experts.txt experts.bin --check
    python -m logds.AGREE.models.expert_stack.trees.cart.experts_io unpack experts.bin experts.txt --names <a text experts file with the names>
    python -m logds.AGREE.models.expert_stack.trees.cart.experts_io info   experts.bin

Both give the same model (checked field by field and by predictions). The student and gateway files are small and stay text. `bench_yaml` loads every model file once at start-up, before the timed phases.
