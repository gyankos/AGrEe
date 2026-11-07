#!/usr/bin/env bash
export OMP_NUM_THREADS=1 
export MKL_NUM_THREADS=1 
export OPENBLAS_NUM_THREADS=1 
source pyenv/bin/activate
#measure takes a cases directory, so check scripts/gen_cases.py’s manifest layout and the other family generators for its exact input before relying on this.
#python scripts/gen_cases.py cases --ranks 2,3,4,5,6,7,8 --numels 5,1e1,5e1,1e2,5e2,1e3,5e3,1e4,5e4,1e5,5e5,1e6,5e6,1e7,5e7,1e8 --dens 1e-4,1e-3,1e-2,1e-1,0.2,0.4,0.5   # ttm / ss sweep tensors
python scripts/gen_workloads.py cases
# the other families come from gen_workloads.py, gen_spgemm.py and gen_mttkrp.py
taskset -c 0 build/tune_routes measure cases table.csv --wants dense,coo --reps 5      # one process per case
build/tune_routes fit table.csv models.txt              # per-route power-law terms, relative-error NNLS, leave-one-rank-out CV
build/tune_routes prune table.csv models.txt            # drop routes that are never needed
build/tune_routes conversions models.txt                # conv.* parameters
build/tune_routes gate table.csv models.txt --want dense
build/tune_routes emit models.txt > src/backends/routes_defaults.inc
