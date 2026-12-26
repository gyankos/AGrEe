# 1. Compiling the project and installing the dependencies

```
cmake .. -DCMAKE_BUILD_TYPE=Release   -DLOGDS_BLAS=MKL -DLOGDS_MKL=ON   -DLOGDS_OPENMP=OFF -DLOGDS_WITH_TORCH=OFF -DLOGDS_BUILD_EXAMPLES=ON
```

# 2. Experimental evaluation

## 2a. Running experiment 1

```{bash}
SHIELD=1 GOVERNOR=1 PY_VARIANTS=eager,script,compile scripts/exp3/run_exp1.sh build_intel/ exp1_out_v2

# run_exp1.sh already writes the reports and figures to exp1_out_v2/analysis/. To redo only the figure, or to profile one case:
export PYTHONPATH=$PWD/python
python -m logds.AGREE.data_gen.make_manifest exp1_out_v2/experiments --out exp1_out_v2/experiments/manifest_sizes.csv
python -m logds.AGREE.experiments.exp1a.reports.plot_exp1 exp1_out_v2/all.csv --manifest exp1_out_v2/experiments/manifest_sizes.csv --out exp1_2r
python -m logds.AGREE.experiments.exp1a.reports.profile_exp1 --build build_intel \
  --experiments exp1_out_v2/experiments --case L4_H128_B8192 --cpu 6 --out exp1_out_v2/analysis
```

## 2b. Running experiment 2

First, run the training data for fitting the predictive models for ForSum:

```{bash}
SHIELD=1 GOVERNOR=1 WORKLOAD=thin scripts/exp3/run_table.sh wl_thin build table 3 3 5
SHIELD=1 GOVERNOR=1   scripts/exp3/run_python.sh wl_thin py_thin 3 3

# 1) C++ route table (about 2 h per session); never run it at the same time as the Python timings
SHIELD=1 GOVERNOR=1 WL_DIR=wl_thin TABLE_DIR=table \
  scripts/run_1bc.sh build work "table"

# 2) Python timings of the thin workload (forward only)
SHIELD=1 GOVERNOR=1 PYTHON_BIN=/path/to/python-with-torch WL_DIR=wl_thin PY_DIR=py_thin \
  scripts/run_1bc.sh build work "python"

# 3) train on core 1, time the real automatic pick on core 0, analyse and plot
WL_DIR=wl_thin TABLE_DIR=table PY_DIR=py_thin \
  scripts/run_1bc.sh build work "prep train ablate analyze"
```

## 2c. Running experiment 3

First, run the training data for fitting the predictive models for ForSum:

```{bash}
WORKLOAD=exp3 scripts/exp3/run_table.sh wl_exp3  build table_exp3 3 3 5 
WORKLOAD=exp3 BUILD=build scripts/exp3/run_python.sh table_exp3/experiments_py py_exp3 3 3

# 1) C++ route table (about 2 h per session); never run it at the same time as the Python timings
SHIELD=1 GOVERNOR=1 WORKLOAD=exp3 \
  scripts/exp3/run_table.sh wl_exp3 build table_exp3 3 3 5

# 2) Python timings of the thin workload (forward only)
WORKLOAD=exp3 BUILD=build SHIELD=1 GOVERNOR=1 \
  scripts/exp3/run_python.sh table_exp3/experiments py_exp3 3 3

# 3) train on core 1, time the real automatic pick on core 0, analyse and plot
WORKLOAD=exp3 WL_DIR=wl_exp3 TABLE_DIR=table_exp3 PY_DIR=py_exp3 \
  scripts/run_1bc.sh build work "prep train ablate analyze"
```
