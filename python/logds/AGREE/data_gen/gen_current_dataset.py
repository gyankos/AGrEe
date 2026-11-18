#!/usr/bin/env python3
"""gen_current_dataset.py <out_dir> [--workers N] - generates the dataset the ablation / expert / student experiments use (the "thin" workload).

It is gen_workloads.py with the parameters of the current dataset:
    --max-nnz 2600 --seed 20261103 (default) --R 16 (default)
over the full grid (5 families x ranks 2..7 x numel targets 5..1e8 x densities 1e-4..0.5; 1385 cases survive max-nnz 2600 and the per-family size guards),
restricted with --cases to the 507 cases of data/workloads/current_cases.txt (the thinned subset kept for the learning experiments: 108 batched, 97 chain3, 111 star, 103 triangle, 88 outer2;
operand sizes up to 1.1e7 cells and 2520 non-zeros). Operands are seeded per case name (seed + crc32(name)), so every case is byte-identical to the one used so far (checked by --verify on a few cases).
To get the complete grid instead:  gen_workloads.py <dir> --max-nnz 2600     (1385 cases);  the original default is --max-nnz 1e7.
Usage: gen_current_dataset.py <out_dir> [--workers N] [--all]   (--all: the 1385-case grid, no thinning)
"""
import sys, os, subprocess, argparse
ap = argparse.ArgumentParser(); ap.add_argument('out'); ap.add_argument('--workers', default=None); ap.add_argument('--all', action='store_true'); a = ap.parse_args()
from logds.AGREE.experiments.commons.paths import repo_root
here = os.path.dirname(os.path.abspath(__file__)); root = repo_root()
cmd = [sys.executable, os.path.join(here, 'gen_workloads.py'), a.out, '--max-nnz', '2600', '--seed', '20261103', '--R', '16']
if not a.all: cmd += ['--cases', os.path.join(root, 'data', 'workloads', 'current_cases.txt')]
if a.workers: cmd += ['--workers', str(a.workers)]
print(' '.join(cmd)); sys.exit(subprocess.call(cmd))
