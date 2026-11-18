#!/usr/bin/env python3
"""The sparse x sparse matrix-product family (A2): C = A @ B with BOTH operands sparse ("ik,kj->ij", roles SS, sparse delivery), written to <dir>/manifest2.csv + operand files in the
same layout as gen_workloads.py (<case>.o0 / .o1 dims|keys|vals, <case>.ref.{cells,val,mag}).
  n x n operands at n in {100, 316, 1000, 3162, 10000}, density in {1e-3, 1e-2, 1e-1}, skew alpha in {0 (uniform), 0.8, 1.3}: row and column indices are drawn with probability ~ (i+1)^-alpha,
  the SAME hub ids in A's columns and B's rows (the worst case: hub columns of A meet hub rows of B). Cases whose product would exceed --max-flops or --max-out are skipped.
  The reference is the exact float64 product on 100 cells (50 in the support of C, 50 random).
Usage: gen_spgemm.py <dir> [--max-flops 3e8] [--max-out 2e7]"""
import os, csv, zlib, argparse, numpy as np, scipy.sparse as sps
ap = argparse.ArgumentParser(); ap.add_argument('out'); ap.add_argument('--max-flops', type=float, default=3e8); ap.add_argument('--max-out', type=float, default=2e7); ap.add_argument('--seed', type=int, default=20261104)
a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
NS = [100, 316, 1000, 3162, 10000]; DENS = [1e-3, 1e-2, 1e-1]; SKEW = [0.0, 0.8, 1.3]
def probs(n, alpha):
    p = (np.arange(n) + 1.0) ** (-alpha); return p / p.sum()
def draw(rng, n, nnz, pr, pc):
    keys = np.empty(0, dtype=np.int64)
    for _ in range(8):
        m = int((nnz - len(keys)) * 1.3) + 16
        r = rng.choice(n, m, p=pr); c = rng.choice(n, m, p=pc)
        keys = np.unique(np.concatenate([keys, r.astype(np.int64) * n + c]))
        if len(keys) >= nnz: break
    if len(keys) > nnz: keys = np.sort(rng.choice(keys, nnz, replace=False))
    return keys
rows = []
for n in NS:
    for d in DENS:
        for al in SKEW:
            nnz = max(8, int(round(d * n * n)))
            if nnz > n * n // 2: continue
            name = f"spgemm_n{n}_d{d:g}_s{al:g}"; rng = np.random.default_rng(a.seed + zlib.crc32(name.encode()) % (1 << 20))
            hub = probs(n, al); uni = probs(n, 0.0)
            # A: rows ~ uniform, columns ~ hub ; B: rows ~ hub, columns ~ uniform  (skew sits on the contracted label)
            ka = draw(rng, n, nnz, uni, hub); kb = draw(rng, n, nnz, hub, uni)
            va = rng.uniform(-1, 1, len(ka)).astype(np.float32); vb = rng.uniform(-1, 1, len(kb)).astype(np.float32)
            A = sps.csr_matrix((va.astype(np.float64), (ka // n, ka % n)), shape=(n, n)); B = sps.csr_matrix((vb.astype(np.float64), (kb // n, kb % n)), shape=(n, n))
            flops = float(np.dot(np.bincount(A.indices, minlength=n), np.diff(B.indptr)))
            if flops > a.max_flops: print('skip', name, 'flops', flops); continue
            est_out = n * n * (1 - np.exp(-flops / (n * n)))
            if est_out > a.max_out: print('skip', name, 'out', est_out); continue
            C = A @ B; Cc = C.tocoo(); g = np.random.default_rng(5)
            sel = g.integers(0, max(1, Cc.nnz), 50) if Cc.nnz else np.empty(0, dtype=np.int64)
            cells = list(Cc.row[sel].astype(np.int64) * n + Cc.col[sel]) + [int(x) for x in g.integers(0, n * n, 50)]
            val = [float(C[c // n, c % n]) for c in cells]
            Aa = abs(A); Ba = abs(B); Ma = Aa @ Ba; mag = [float(Ma[c // n, c % n]) for c in cells]
            for k, (kk, vv) in enumerate(((ka, va), (kb, vb))):
                p = os.path.join(a.out, f'{name}.o{k}'); np.save(p + '.dims.npy', np.array([n, n], dtype=np.int64)); np.save(p + '.keys.npy', kk); np.save(p + '.vals.npy', vv)
            for nm, x, dt in (('cells', cells, np.int64), ('val', val, np.float64), ('mag', mag, np.float64)): np.save(os.path.join(a.out, f'{name}.ref.{nm}.npy'), np.asarray(x, dtype=dt))
            rows.append(dict(case=name, family='spgemm', eq='ik,kj->ij', rank=2, n=n, numel=n * n, density=d, nnz=len(ka), R=n, roles='SS', delivery='sparse'))
            print(name, 'nnzA', len(ka), 'nnzB', len(kb), 'flops %.3g' % flops, 'out~%.3g' % est_out, flush=True)
with open(os.path.join(a.out, 'manifest2.csv'), 'w', newline='') as f:
    w = csv.DictWriter(f, fieldnames=['case', 'family', 'eq', 'rank', 'n', 'numel', 'density', 'nnz', 'R', 'roles', 'delivery']); w.writeheader(); w.writerows(rows)
print(len(rows), 'cases')
