# GBM verifier (veto role) on split 9: tuned settings, CV tables, final test run

Produced 2026-11-14 by `tune_gbm_cv.py` and `cascade_real.py` (commit ff3cc5c), protocol of `scripts/metaexpert/HANDOFF.md`:
data = `1c_config_A` split 9 (`abl_train_9` / `abl_test_9`, committed `abl_test_est_9.csv.gz`, sha256 checked); CV and tuning inside `abl_train_9` only;
`abl_test_9` scored once, with the configuration below.

| file | what it is |
|---|---|
| `gbm_veto_best.json` | the selected configuration: LightGBM hyperparameters + veto `K=3, m=-0.1028`; best of the 12 COMPLETE Optuna trials (pooled CV x1.0812) |
| `optuna_veto.journal` | every Optuna trial (Optuna `JournalStorage` file). 4 trials (11, 13-15) were PRUNED after 2 folds: their stored value is a 2-fold partial, not a result |
| `cv_folds.csv` | the 5 grouped folds (StratifiedGroupKFold by base case, stratified by tensor family): validation share of base cases, families and routes |
| `cv_veto_best.csv` | per-fold rows with the selected configuration: student top1, CART top1+ok, CART top3, CART all, CART veto, GBM veto, GBM top3, GBM all (+ overrides helped/hurt) |
| `cv_veto_grid.csv` | the same rows for the pre-Optuna hand setting (`hp_hand_grid.json`: 1500 rounds, lr 0.1, 31 leaves), veto K, m from the grid |
| `hp_hand_grid.json` | that hand setting |
| `cascade_real_9_final.csv` / `.log` | the single test-split run: all `cascade_real.py` rows, the veto overrides (helped / hurt) |

## Results

CV, 5 folds of `abl_train_9` (2714 validation samples), pooled mean ratio, paired 95% CI by base-case bootstrap:

| row | CV | vs student top1 |
|---|---|---|
| student top1 (= CART top1+ok, deployed) | x1.0937 | |
| CART veto (K5, m -0.10) | x1.0859 | -0.0078 [-0.0166, -0.0005] |
| **GBM veto (K3, m -0.10)** | **x1.0812** | **-0.0125 [-0.0238, -0.0032]**, all 5 folds better |
| GBM top3 | x1.0826 | -0.0111 [-0.0264, +0.0022] |
| GBM veto vs CART veto | | -0.0046 [-0.0172, +0.0062] (GBM hyperparameters tuned on these folds) |

Test split 9 (1922 samples, 0 failing picks in every row):

| row | mean | best | within 5% |
|---|---|---|---|
| student top1 + CART ok (deployed) | x1.057 | 59.9% | 97.0% |
| **GBM veto** | **x1.055** | **61.0%** | **97.1%** (116 overrides: 73 helped, 43 hurt) |
| CART veto | x1.060 | 58.8% | 96.7% (229 overrides: 108 helped, 121 hurt) |
| student top3 / top5 + GBM | x1.052 / x1.053 | 59.4 / 58.9% | 96.5 / 96.1% |
| student top3 / top5 + CART | x1.079 / x1.087 | 54.3 / 52.7% | 94.7 / 94.2% |
| GBM / CART over all candidates | x1.054 / x1.116 | 59.4 / 47.6% | 96.0 / 92.5% |

The test gains over the deployed pick (0.002-0.005) are inside the CV noise; the clear result is the GBM as verifier of a top-3/5 shortlist (and over all candidates) against CART.

## Reproduce (repo root; data unpacked to `~/exp` as in HANDOFF.md)

```
python scripts/metaexpert/tune_gbm_cv.py prepare --exp ~/exp
python scripts/metaexpert/tune_gbm_cv.py eval --exp ~/exp --params data/route_tree/1c_config_A/gbm_veto_split9/gbm_veto_best.json
python -m scripts.metaexpert.cascade_real --exp ~/exp --suffix 9 --gbm-params data/route_tree/1c_config_A/gbm_veto_split9/gbm_veto_best.json --cart-veto 5,-0.1
```
One Optuna worker at a time: each holds ~3.2 GB (5 folds + 3 quantile models); two exceeded the 8 GB limit.
