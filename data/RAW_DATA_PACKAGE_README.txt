AGREE - raw data of the experiments (manual-upload package)
===========================================================
IMPORTANT: nothing was ever pushed to osf.io. This sandbox has no network access and no OSF credentials, so the earlier upload plan was never executed. This package is the same
content, prepared for you to upload (or just to check) yourself.

Contents (see manifest.csv: archive_part, path, bytes, sha256 of the uncompressed file, status, description; 624 files)
  agree_raw_1_tables.*            route time tables v7/v8/v9 (v9 = training table of the deployed models), star fill rows
  agree_raw_2_experiment_results.* experiment-3 (1d) runs exp3m/n/p/q (gate on/open, 3 interleaved reps, core 0, with run.sh), Python variants (exp3b/python.csv), 1b/1c outputs,
                                  auto_final_7/8/9, ablation (models-vs-gate), rowmeasure (50 re-measured rows, passes 1-4 complete, pass 5 partial, failed.log = 19 timeouts), picks (.dot)
  agree_raw_3_models_and_labels.* deployed models v9, v8, gate labels (gate7j = clean labels of the v12 gate) and the contaminated artifacts
  agree_raw_4_configs.*           experiment configs (yaml) and model structure files
  agree_raw_5_repo_data.*         the repository data/ directory (also on GitHub: gyankos/AGREE, branch experiments/1abc-reproducible)
  tensors_sha256.csv              sha256 of every input tensor (.npy, 1.7 GB) - the tensors themselves are NOT included; scripts/gen_experiments.py regenerates them deterministically.

status column
  clean         usable
  earlier       older run kept for completeness
  superseded    older table / model version
  contaminated  measured while a stray measurement loop shared the machine (disclosed earlier): kept only for transparency, do NOT use as labels / training data. Paths contain "contaminated" or are
                gate7g / gate7h / gate7i_models_contaminated / modelsAll9_contaminated.

How to check
  tar xzf each part (they unpack to exp/... and repo/data/...), compare sha256sum with manifest.csv. The experiment loop that produced the exp3* CSVs is the run.sh next to them.
  Win counts use the project verdict rule (scripts/bench_common.py verdict: effect size >= 2 via 1.4826*MAD AND |diff| > 0.002 ms + 5 % of the min), not raw medians.
  Between-session jitter of identical routes is ~1.19x median (max/min), so end-to-end results from different sessions are only comparable when interleaved.
