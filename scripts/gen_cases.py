#!/usr/bin/env python3
"""Generate the scalability-sweep tensors ONCE; the C++ engine (bench_scale) and the Python routes (scale_python.py) both load these files, so every
route sees byte-identical data.

Independent variables: tensor rank r in 2..7, target element count (1e4..1e8, uniform extents n = round(numel^(1/r))), density (1e-4 .. 0.5).
Family ttm: C[a..,z] = sum_k A[a..,k] B[k,z]   (A sparse rank r, B dense n x R)           eq e.g. 'abcd,dz->abcz' for r=4
Family ss : same with B sparse (n x R, density 0.2)                                         (sparse result)
Layout under <out>/: manifest.csv, <case>.A.{dims,keys,vals}.npy, <case>.B.npy (dense B) or <case>.B.{dims,keys,vals}.npy (sparse B).
Usage: gen_cases.py <out_dir> [--ranks 2,3,..] [--numels 1e4,..] [--dens ...] [--max-nnz 1e7] [--R 16]"""
import sys, os, csv, math, zlib, argparse, numpy as np
ap = argparse.ArgumentParser()
ap.add_argument('out'); ap.add_argument('--ranks', default='2,3,4,5,6,7'); ap.add_argument('--numels', default='1e4,1e5,1e6,1e7,1e8')
ap.add_argument('--dens', default='1e-4,1e-3,1e-2,1e-1,0.5'); ap.add_argument('--max-nnz', type=float, default=1e7); ap.add_argument('--R', type=int, default=16)
ap.add_argument('--ss-max-numel', type=float, default=1e7); ap.add_argument('--seed', type=int, default=20261103)
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)
rows = []
LET = 'abcdefghij'
def sample_keys(rng, numel, nnz):
    if nnz > numel // 3:   # dense-ish: mask in chunks
        keys = []
        for lo in range(0, numel, 1 << 24):
            hi = min(numel, lo + (1 << 24)); m = rng.random(hi - lo) < nnz / numel
            keys.append(np.nonzero(m)[0].astype(np.int64) + lo)
        return np.concatenate(keys)
    k = np.unique(rng.integers(0, numel, int(nnz * 1.05) + 16, dtype=np.int64))
    while len(k) < nnz:
        k = np.unique(np.concatenate([k, rng.integers(0, numel, int(nnz) - len(k) + 16, dtype=np.int64)]))
    rng.shuffle(k); return np.sort(k[:nnz])
def save_sparse(prefix, dims, keys, vals):
    np.save(prefix + '.dims.npy', np.array(dims, dtype=np.int64)); np.save(prefix + '.keys.npy', keys.astype(np.int64)); np.save(prefix + '.vals.npy', vals.astype(np.float32))
for r in map(int, a.ranks.split(',')):
    for tn in map(float, a.numels.split(',')):
        n = max(2, round(tn ** (1.0 / r))); dims = [n] * r; numel = n ** r
        for d in map(float, a.dens.split(',')):
            nnz = max(8, int(round(d * numel)))
            if nnz > a.max_nnz or nnz > numel: continue
            for fam in ('ttm', 'ss'):
                if fam == 'ss' and numel > a.ss_max_numel: continue
                name = f"{fam}_r{r}_n{n}_d{d:g}"
                rng = np.random.default_rng(a.seed + zlib.crc32(name.encode()) % (1 << 20))
                keys = sample_keys(rng, numel, nnz); vals = rng.uniform(-1, 1, len(keys)).astype(np.float32)
                save_sparse(os.path.join(a.out, name + '.A'), dims, keys, vals)
                lab = LET[:r]; eq = f"{lab},{lab[-1]}z->{lab[:-1]}z"
                R = a.R
                if fam == 'ttm':
                    np.save(os.path.join(a.out, name + '.B.npy'), rng.uniform(-1, 1, (n, R)).astype(np.float32)); bnnz = n * R
                else:
                    bn = max(8, int(0.2 * n * R)); bk = sample_keys(rng, n * R, bn)
                    save_sparse(os.path.join(a.out, name + '.B'), [n, R], bk, rng.uniform(-1, 1, len(bk)).astype(np.float32)); bnnz = len(bk)
                rows.append(dict(case=name, family=fam, eq=eq, rank=r, n=n, numel=numel, density=d, nnz=len(keys), R=R, b_nnz=bnnz))
                print(name, len(keys), flush=True)
with open(os.path.join(a.out, 'manifest.csv'), 'w', newline='') as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0].keys()), lineterminator='\n'); w.writeheader(); w.writerows(rows)
print(len(rows), 'cases')
