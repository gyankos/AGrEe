# Configuration A: the data behind the ForeSum 1c results (code = git tag `foresum-1c-v2`, commit 35e58c9)

| file | what |
|---|---|
| `reproduce_cases.sh`, `wl_thin.sha256` | the workload is GENERATED, not stored: `scripts/gen_current_dataset.py <dir>` = `gen_workloads.py --max-nnz 2600 --seed 20261103 --R 16 --cases data/workloads/current_cases.txt` (507 cases of the 1385-case grid; operands seeded per case name). The script regenerates it and checks the sha256 of all 4893 operand/reference files (verified identical to the ones the results used). The regenerated `manifest2.csv` has three extra columns (SND_1..3) that the original lacks; every other field is identical |
| `table_thin.csv.gz` (+ `.params`) | the measured route table (`tune_routes measure`, reps 5, bind native, stream 1, threads 1) |
| `splits_models_python.tar.gz` | held-out splits 7/8/9 (`abl_test_S.csv`, `abl_train_S.csv`), models trained on the train split only (`abl_models_S.txt`, `experts_S.txt`, `student_S.txt`), `py3_mad.csv` (Python end-to-end timings with MAD), `abl1c_v2/` (per-case autotime results of every variant), `machine.conf` |

Reproduce: build the tag, extract the cases to /tmp/wl_thin and the splits to a work dir, then `scripts/run_ablation_cpp.sh /tmp/wl_thin <split_dir> <out> 0` and `scripts/analyze_1bc.py` (see `1bc_summary.md` in the parent directory).
Configuration B (profiling fixes, patch in `data/route_tree/1c_config_B/`) is a separate, later configuration; its numbers are never mixed with these.
