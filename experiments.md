# 1. Compiling the project and installing the dependencies

```
make .. -DCMAKE_BUILD_TYPE=Release   -DLOGDS_BLAS=MKL -DLOGDS_MKL=ON   -DLOGDS_OPENMP=OFF -DLOGDS_WITH_TORCH=OFF -DLOGDS_BUILD_EXAMPLES=ON
```

# 2. Experimental evaluation

## 2a. Running experiment 1

```{bash}
SHIELD=1 GOVERNOR=1 PY_VARIANTS=eager,script,compile scripts/exp3/run_exp1.sh build_intel/ exp1_out_v2
python scripts/make_manifest.py exp1_out/experiments/
python scripts/plot_exp1.py exp1_out_v2/all.csv  --manifest exp1_out_v2/experiments/manifest_sizes.csv --out exp1_2r
python scripts/profile_exp1.py --build build_intel \
  --experiments exp1_out_v2/experiments --case L4_H128_B8192 --cpu 6 --out exp1_out_v2/analysis

```

## 2b. Running experiment 2

First, run the training data for fitting the predictive models for ForSum:

```{bash}
SHIELD=1 GOVERNOR=1 WORKLOAD=thin scripts/exp3/run_table.sh wl_thin build table 3 3 5
HIELD=1 GOVERNOR=1   scripts/exp3/run_python.sh wl_thin py_thin 3 3
```

## 2c. Running experiment 3

First, run the training data for fitting the predictive models for ForSum:

```{bash}
WORKLOAD=exp3 scripts/exp3/run_table.sh wl_exp3  build table_exp3 3 3 5 
WORKLOAD=exp3 BUILD=build scripts/exp3/run_python.sh table_exp3/experiments_py py_exp3 3 3
```
