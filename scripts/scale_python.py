#!/usr/bin/env python3
"""Python routes (PyTorch CPU, SciPy) on the SAME files as bench_scale (written by gen_cases.py), 1 thread, warm medians.
ttm  (A sparse rank r, B dense):  torch.sparse.mm(CSR, dense), torch dense matmul (A densified), scipy CSR @ dense
ss   (A sparse, B sparse)      :  scipy CSR @ CSR, torch.sparse.mm(CSR, CSR)
Matricisation  C[(a..),z] = A[(a..),k] B[k,z]  is exactly the equation (the contracted label is last in A and first in B). Conversion (CSR build / densify) is timed apart
(conv_ms) and excluded from the product time, like bench_scale's mirror-less routes include theirs: BOTH are reported. Each route has status ok / oom / error.
Usage: scale_python.py <cases_dir> [--csv out.csv] [--reps N] [--only s] [--rlimit-gb G]"""
import os, sys, csv, time, resource, argparse
os.environ.setdefault('OMP_NUM_THREADS', '1'); os.environ.setdefault('MKL_NUM_THREADS', '1')
import numpy as np, scipy.sparse as sp, torch
torch.set_num_threads(1)
ap = argparse.ArgumentParser(); ap.add_argument('dir'); ap.add_argument('--csv', default='scale_python.csv'); ap.add_argument('--reps', type=int, default=5)
ap.add_argument('--only', default=''); ap.add_argument('--rlimit-gb', type=float, default=6.0)
a = ap.parse_args()
lim = int(a.rlimit_gb * 2**30); resource.setrlimit(resource.RLIMIT_AS, (lim, lim))
def timeit(f, reps):
    t0 = time.perf_counter(); r = f(); cold = (time.perf_counter() - t0) * 1e3
    n = 0 if cold > 5000 else 1 if cold > 500 else reps
    ts = []
    for _ in range(n):
        t = time.perf_counter(); f(); ts.append((time.perf_counter() - t) * 1e3)
    ts.sort(); return (ts[len(ts)//2] if ts else cold), cold, r
def route(res, name, f, reps, err):
    try:
        ms, cold, r = timeit(f, reps); res[name] = ('ok', ms, err(r))
    except (MemoryError, RuntimeError) as e:
        res[name] = ('oom' if ('alloc' in str(e).lower() or isinstance(e, MemoryError)) else 'error: ' + str(e)[:60].replace(',', ';').replace('\n', ' '), -1, -1)
def load_sparse(prefix):
    dims = np.load(prefix + '.dims.npy'); keys = np.load(prefix + '.keys.npy'); vals = np.load(prefix + '.vals.npy'); return dims, keys, vals
names = ['torch_csr', 'torch_dense', 'scipy_csr']
rows = list(csv.DictReader(open(os.path.join(a.dir, 'manifest.csv'))))
out = open(a.csv, 'w', newline=''); w = csv.writer(out)
w.writerow(['case', 'family', 'conv_csr_ms', 'conv_dense_ms'] + [f'{n}_{x}' for n in names for x in ('status', 'ms', 'err_u')])
rng = np.random.default_rng(99)
for r in rows:
    name = r['case']
    if a.only and a.only not in name: continue
    fam = r['family']; R = int(r['R'])
    acase = r.get('a_case') or name
    dims, keys, vals = load_sparse(os.path.join(a.dir, acase + '.A'))
    K = int(dims[-1]); M = int(np.prod(dims[:-1]))
    if fam == 'mttkrp':
        rk = len(dims); n = int(dims[0]); strides = [int(np.prod(dims[i+1:])) for i in range(rk)]
        idx = [((keys // strides[i]) % n) for i in range(rk)]
        Fs = [np.load(os.path.join(a.dir, f'{name}.F{i}.npy')) for i in range(1, rk)]
        cells = []
        for s_ in range(100):
            ai = int(idx[0][rng.integers(len(keys))]) if (s_ % 2 == 0 and len(keys)) else int(rng.integers(n)); cells.append((ai, int(rng.integers(R))))
        refv = []; refm = []
        for (ai, z) in cells:
            m = np.nonzero(idx[0] == ai)[0] if len(keys) < 2_000_000 else np.arange(np.searchsorted(keys, ai * strides[0]), np.searchsorted(keys, (ai + 1) * strides[0]))
            t = vals[m].astype(np.float64)
            for i in range(1, rk): t = t * Fs[i-1][idx[i][m], z].astype(np.float64)
            refv.append(t.sum()); refm.append(np.abs(t).sum())
        def err_d(Y):
            Y = np.asarray(Y); return max(abs(float(Y[ai, z]) - rv) / (rm * 5.96e-8 + 1e-30) for (ai, z), rv, rm in zip(cells, refv, refm))
        res = {}
        tv = torch.from_numpy(vals); tidx = [torch.from_numpy(i.astype(np.int64)) for i in idx]; tF = [torch.from_numpy(f) for f in Fs]
        def idxadd():
            P = tv[:, None].expand(-1, R).clone()
            for i in range(1, rk): P *= tF[i-1][tidx[i]]
            O = torch.zeros(n, R); O.index_add_(0, tidx[0], P); return O
        route(res, 'torch_csr', idxadd, a.reps, lambda Y: err_d(Y.numpy()))
        conv_dense = -1
        try:
            t0 = time.perf_counter(); D = np.zeros(int(np.prod(dims)), dtype=np.float32); D[keys] = vals; D = D.reshape(tuple(int(x) for x in dims)); tD = torch.from_numpy(D); conv_dense = (time.perf_counter() - t0) * 1e3
            sub = ''.join(chr(97 + i) for i in range(rk)); ein = sub + ',' + ','.join(f'{chr(97+i)}z' for i in range(1, rk)) + '->az'
            route(res, 'torch_dense', lambda: torch.einsum(ein, tD, *tF), a.reps, lambda Y: err_d(Y.numpy())); del D, tD
        except (MemoryError, RuntimeError, ValueError): res['torch_dense'] = ('oom', -1, -1)
        try:
            Au = sp.csr_matrix((vals, (idx[0], keys % strides[0])), shape=(n, strides[0]))
            def kr():
                KR = Fs[0]
                for f in Fs[1:]: KR = (KR[:, None, :] * f[None, :, :]).reshape(-1, R)
                return Au @ KR
            route(res, 'scipy_csr', kr, a.reps, err_d)
        except (MemoryError, ValueError): res['scipy_csr'] = ('oom', -1, -1)
        w.writerow([name, fam, 0, f'{conv_dense:.3f}'] + [v for nme in names for v in (res.get(nme, ('n/a', -1, -1)))]); out.flush()
        print(name, {k: (v[0], round(v[1], 3)) for k, v in res.items()}, flush=True)
        continue
    t0 = time.perf_counter()
    rowi = keys // K; coli = keys % K
    indptr = np.zeros(M + 1, dtype=np.int64); np.add.at(indptr, rowi + 1, 1) if len(rowi) < 5_000_000 else indptr.__setitem__(slice(1, None), np.bincount(rowi, minlength=M))
    indptr = np.cumsum(indptr)
    A = sp.csr_matrix((vals, coli.astype(np.int32), indptr.astype(np.int32 if len(vals) < 2**31 else np.int64)), shape=(M, K))
    conv_csr = (time.perf_counter() - t0) * 1e3
    if fam == 'ttm':
        B = np.load(os.path.join(a.dir, name + '.B.npy'))
    else:
        bd, bk, bv = load_sparse(os.path.join(a.dir, name + '.B'))
        Bs = sp.csr_matrix((bv, (bk // R, bk % R)), shape=(K, R)); B = Bs.toarray()
    # sampled reference in double (own sampling, same distribution as bench_scale: half rows with entries, half arbitrary)
    cells = []
    for s in range(100):
        row = int(rowi[rng.integers(len(rowi))]) if (s % 2 == 0 and len(rowi)) else int(rng.integers(M)); cells.append((row, int(rng.integers(R))))
    Bd64 = B.astype(np.float64); refv = []; refm = []
    for (row, z) in cells:
        lo, hi = indptr[row], indptr[row + 1]; t = vals[lo:hi].astype(np.float64) * Bd64[coli[lo:hi], z]; refv.append(t.sum()); refm.append(np.abs(t).sum())
    def err_dense(Y):
        Y = np.asarray(Y); return max(abs(float(Y[row, z]) - rv) / (rm * 5.96e-8 + 1e-30) for (row, z), rv, rm in zip(cells, refv, refm))
    def err_sparse(Y):
        Y = Y.tocsr() if sp.issparse(Y) else Y; return max(abs(float(Y[row, z]) - rv) / (rm * 5.96e-8 + 1e-30) for (row, z), rv, rm in zip(cells, refv, refm))
    res = {}; conv_dense = -1
    if fam == 'ttm':
        tA = None
        try:
            tA = torch.sparse_csr_tensor(torch.from_numpy(indptr.astype(np.int64)), torch.from_numpy(coli.astype(np.int64)), torch.from_numpy(vals), size=(M, K)); tB = torch.from_numpy(B)
            route(res, 'torch_csr', lambda: torch.sparse.mm(tA, tB), a.reps, lambda Y: err_dense(Y.numpy()))
        except Exception as e: res['torch_csr'] = ('error: ' + str(e)[:50].replace(',', ';'), -1, -1)
        try:
            t0 = time.perf_counter(); D = A.toarray(); conv_dense = (time.perf_counter() - t0) * 1e3; tD = torch.from_numpy(D)
            route(res, 'torch_dense', lambda: tD @ tB, a.reps, lambda Y: err_dense(Y.numpy())); del D, tD
        except (MemoryError, RuntimeError, ValueError) as e: res['torch_dense'] = ('oom', -1, -1)
        route(res, 'scipy_csr', lambda: A @ B, a.reps, err_dense)
    else:
        route(res, 'scipy_csr', lambda: A @ Bs.tocsr(), a.reps, err_sparse)
        try:
            tA = torch.sparse_csr_tensor(torch.from_numpy(indptr.astype(np.int64)), torch.from_numpy(coli.astype(np.int64)), torch.from_numpy(vals), size=(M, K))
            Bc = Bs.tocsr(); tBs = torch.sparse_csr_tensor(torch.from_numpy(Bc.indptr.astype(np.int64)), torch.from_numpy(Bc.indices.astype(np.int64)), torch.from_numpy(Bc.data), size=(K, R))
            route(res, 'torch_csr', lambda: torch.sparse.mm(tA, tBs), a.reps, lambda Y: err_sparse(sp.csr_matrix(Y.to_dense().numpy())) if Y.numel() < 5e7 else -1)
        except Exception as e: res['torch_csr'] = ('error: ' + str(e)[:50].replace(',', ';'), -1, -1)
    w.writerow([name, fam, f'{conv_csr:.3f}', f'{conv_dense:.3f}'] + [v for n in names for v in (res.get(n, ('n/a', -1, -1)))]); out.flush()
    print(name, {k: (v[0], round(v[1], 3)) for k, v in res.items()}, flush=True)
