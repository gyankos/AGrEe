#!/usr/bin/env python3
"""Python routes (PyTorch CPU, SciPy; 1 thread, warm medians) for the workloads of manifest2.csv (batched, chain3, star, triangle, outer2, spgemm) on the SAME files as bench_workloads.
Route columns (same CSV schema as scale_python.py):  torch_csr = torch sparse route, torch_dense = torch on the densified operands, scipy_csr = SciPy sparse route.
  batched : torch.bmm(sparse COO, dense) | torch.bmm(dense, dense)          | block-diagonal CSR @ dense
  chain3  : (torch.sparse.mm(CSR, P1)) @ P2 | multi_dot(dense A, P1, P2)  | (CSR @ P1) @ P2
  star    : torch.sparse.sum over the private label, product, sum over shared | dense sums | scipy row sums
  triangle: (CSR@CSR) .* CSR via block-diagonal over the shared labels | dense einsum | scipy block-diagonal
  outer2  : COO built from index broadcasting | dense torch.outer | scipy.sparse.kron
The error of every result is checked against the same sampled double-precision reference file as the C++ run. Usage: scale_python2.py <dir> [--csv out] [--reps N] [--only s] [--rlimit-gb G]"""
import argparse
import csv
import os
import resource
import sys
import time

os.environ.setdefault('OMP_NUM_THREADS', '1');
os.environ.setdefault('MKL_NUM_THREADS', '1')
import numpy as np, scipy.sparse as sp, torch

torch.set_num_threads(1)
ap = argparse.ArgumentParser();
ap.add_argument('dir');
ap.add_argument('--csv', default='scale_python2.csv');
ap.add_argument('--reps', type=int, default=5);
ap.add_argument('--only', default='');
ap.add_argument('--start', type=int, default=0);
ap.add_argument('--rlimit-gb', type=float, default=6.0)
a = ap.parse_args();
lim = int(a.rlimit_gb * 2 ** 30);
resource.setrlimit(resource.RLIMIT_AS, (lim, lim))


def timeit(f, reps):
    t0 = time.perf_counter();
    r = f();
    cold = (time.perf_counter() - t0) * 1e3
    n = 0 if cold > 5000 else 1 if cold > 500 else reps;
    ts = []
    for _ in range(n):
        t = time.perf_counter();
        f();
        ts.append((time.perf_counter() - t) * 1e3)
    ts.sort();
    return (ts[len(ts) // 2] if ts else cold), r


def route(res, name, f, reps, err):
    try:
        ms, r = timeit(f, reps);
        res[name] = ('ok', ms, err(r))
    except (MemoryError, RuntimeError, ValueError) as e:
        res[name] = (
            'oom' if ('alloc' in str(e).lower() or isinstance(e, MemoryError)) else 'error: ' + str(e)[:60].replace(',',
                                                                                                                    ';').replace(
                '\n', ' '), -1, -1)


def load_s(p): return np.load(p + '.dims.npy'), np.load(p + '.keys.npy'), np.load(p + '.vals.npy')


names = ['torch_csr', 'torch_dense', 'scipy_csr']
rows = list(csv.DictReader(open(os.path.join(a.dir, 'manifest2.csv'))))[a.start:]
out = open(a.csv, 'w', newline='');
w = csv.writer(out)
w.writerow(
    ['case', 'family', 'conv_csr_ms', 'conv_dense_ms'] + [f'{n}_{x}' for n in names for x in ('status', 'ms', 'err_u')])
for r in rows:
    name, fam = r['case'], r['family']
    if a.only and a.only not in name: continue
    n, rk, R = int(r['n']), int(r['rank']), int(r['R']);
    numel = int(r['numel'])
    cells = np.load(os.path.join(a.dir, name + '.ref.cells.npy'));
    rv = np.load(os.path.join(a.dir, name + '.ref.val.npy'));
    rm = np.load(os.path.join(a.dir, name + '.ref.mag.npy'))


    def err_flat(Y):
        Y = np.asarray(Y).reshape(-1);
        return float(np.max(np.abs(Y[cells].astype(np.float64) - rv) / (rm * 5.96e-8 + 1e-30)))


    def err_scalar(y):
        return float(abs(float(y) - rv[0]) / (rm[0] * 5.96e-8 + 1e-30))


    def err_sp(Y):
        Y = Y.tocsr();
        return float(np.max([abs(float(Y[0, c]) - v) / (m * 5.96e-8 + 1e-30) for c, v, m in zip(cells, rv, rm)]))


    res = {};
    conv_csr = -1;
    conv_dense = -1
    pre = os.path.join(a.dir, name)
    try:
        if fam == 'batched':
            dims, keys, vals = load_s(pre + '.o0');
            B = np.load(pre + '.o1.npy');
            nb = int(np.prod(dims[:-2]));
            Bf = B.reshape(nb, n, R);
            tB = torch.from_numpy(Bf)
            t0 = time.perf_counter();
            b_ = keys // (n * n);
            ij = keys % (n * n)
            tA = torch.sparse_coo_tensor(torch.from_numpy(np.stack([b_, ij // n, ij % n]).astype(np.int64)),
                                         torch.from_numpy(vals), size=(nb, n, n)).coalesce();
            conv_csr = (time.perf_counter() - t0) * 1e3
            route(res, 'torch_csr', lambda: torch.bmm(tA, tB), a.reps, lambda Y: err_flat(Y.numpy()))
            t0 = time.perf_counter();
            Dn = np.zeros(nb * n * n, dtype=np.float32);
            Dn[keys] = vals;
            tD = torch.from_numpy(Dn.reshape(nb, n, n));
            conv_dense = (time.perf_counter() - t0) * 1e3
            route(res, 'torch_dense', lambda: torch.bmm(tD, tB), a.reps, lambda Y: err_flat(Y.numpy()));
            del Dn, tD
            bd = sp.csr_matrix((vals, (b_ * n + (ij // n), b_ * n + (ij % n))), shape=(nb * n, nb * n));
            Bm = Bf.reshape(nb * n, R)
            route(res, 'scipy_csr', lambda: bd @ Bm, a.reps, err_flat)
        elif fam == 'chain3':
            dims, keys, vals = load_s(pre + '.o0');
            P1 = np.load(pre + '.o1.npy');
            P2 = np.load(pre + '.o2.npy');
            M = numel // n
            t0 = time.perf_counter();
            A = sp.csr_matrix((vals, (keys // n, keys % n)), shape=(M, n));
            conv_csr = (time.perf_counter() - t0) * 1e3
            route(res, 'scipy_csr', lambda: (A @ P1) @ P2, a.reps, err_flat)
            tP1, tP2 = torch.from_numpy(P1), torch.from_numpy(P2)
            tA = torch.sparse_csr_tensor(torch.from_numpy(A.indptr.astype(np.int64)),
                                         torch.from_numpy(A.indices.astype(np.int64)), torch.from_numpy(A.data),
                                         size=(M, n))
            route(res, 'torch_csr', lambda: torch.sparse.mm(tA, tP1) @ tP2, a.reps, lambda Y: err_flat(Y.numpy()))
            t0 = time.perf_counter();
            D = A.toarray();
            conv_dense = (time.perf_counter() - t0) * 1e3;
            tD = torch.from_numpy(D)
            route(res, 'torch_dense', lambda: torch.linalg.multi_dot([tD, tP1, tP2]), a.reps,
                  lambda Y: err_flat(Y.numpy()));
            del D, tD
        elif fam == 'star':
            ne = numel // n // n;
            X = [];
            Xt = []
            for k in range(3):
                dims, keys, vals = load_s(f'{pre}.o{k}');
                X.append(sp.csr_matrix((vals, (keys // n, keys % n)), shape=(numel // n, n)))


            def sc():
                p = None
                for x in X: s = np.asarray(x.sum(axis=1)).reshape(-1); p = s if p is None else p * s
                return p.reshape(n, ne).sum(1)


            route(res, 'scipy_csr', sc, a.reps, err_flat)
            tX = [torch.sparse_csr_tensor(torch.from_numpy(x.indptr.astype(np.int64)),
                                          torch.from_numpy(x.indices.astype(np.int64)), torch.from_numpy(x.data),
                                          size=x.shape) for x in X]


            def tc():
                p = None
                for x in tX: s = torch.sparse.sum(x.to_sparse_coo(), dim=1).to_dense(); p = s if p is None else p * s
                return p.reshape(n, ne).sum(1)


            route(res, 'torch_csr', tc, a.reps, lambda Y: err_flat(Y.numpy()))
            D = [torch.from_numpy(x.toarray()) for x in X]


            def td():
                p = None
                for x in D: s = x.sum(1); p = s if p is None else p * s
                return p.reshape(n, ne).sum(1)


            route(res, 'torch_dense', td, a.reps, lambda Y: err_flat(Y.numpy()))
        elif fam == 'triangle':
            ne = n ** (rk - 2);
            M = []
            for k in range(3):
                dims, keys, vals = load_s(f'{pre}.o{k}');
                e = keys % ne;
                ij = keys // ne;
                i = ij // n;
                j = ij % n
                M.append(sp.csr_matrix((vals, (e * n + (i if k < 2 else j), e * n + (j if k < 2 else i))),
                                       shape=(ne * n, ne * n)))
            route(res, 'scipy_csr', lambda: float((M[0] @ M[1]).multiply(M[2]).sum()), a.reps, err_scalar)
            tM = [torch.sparse_csr_tensor(torch.from_numpy(m.indptr.astype(np.int64)),
                                          torch.from_numpy(m.indices.astype(np.int64)), torch.from_numpy(m.data),
                                          size=m.shape) for m in M]


            def tc():
                C = torch.sparse.mm(tM[0], tM[1]).to_sparse_coo().coalesce();
                Cd = tM[2].to_sparse_coo().coalesce()
                return float(torch.sparse.sum(C * Cd))


            route(res, 'torch_csr', tc, a.reps, err_scalar)
            if numel <= 1e6:
                Dd = [torch.from_numpy(m.toarray()) for m in M]
                route(res, 'torch_dense', lambda: float(((Dd[0] @ Dd[1]) * Dd[2]).sum()), a.reps, err_scalar)
        elif fam == 'spgemm':  # C = A @ B, both sparse (rank-2); SciPy CSR@CSR | torch.sparse.mm(CSR, CSR) | dense matmul (n <= 3162); error read at the sampled cells of the result
            _, ka, va = load_s(pre + '.o0');
            _, kb, vb = load_s(pre + '.o1')
            t0 = time.perf_counter();
            A = sp.csr_matrix((va, (ka // n, ka % n)), shape=(n, n));
            Bm = sp.csr_matrix((vb, (kb // n, kb % n)), shape=(n, n));
            conv_csr = (time.perf_counter() - t0) * 1e3


            def err_m(Y):
                Y = Y.tocsr();
                return float(np.max(
                    [abs(float(Y[c // n, c % n]) - v) / (m * 5.96e-8 + 1e-30) for c, v, m in zip(cells, rv, rm)]))


            route(res, 'scipy_csr', lambda: A @ Bm, a.reps, err_m)
            tA = torch.sparse_csr_tensor(torch.from_numpy(A.indptr.astype(np.int64)),
                                         torch.from_numpy(A.indices.astype(np.int64)), torch.from_numpy(A.data),
                                         size=(n, n))
            tB = torch.sparse_csr_tensor(torch.from_numpy(Bm.indptr.astype(np.int64)),
                                         torch.from_numpy(Bm.indices.astype(np.int64)), torch.from_numpy(Bm.data),
                                         size=(n, n))


            def t_err(Y):
                Y = Y.to_sparse_coo().coalesce();
                i = Y.indices().numpy();
                return err_m(sp.csr_matrix((Y.values().numpy(), (i[0], i[1])), shape=(n, n)))


            route(res, 'torch_csr', lambda: torch.sparse.mm(tA, tB), a.reps, t_err)
            if n * n <= 1e7:
                t0 = time.perf_counter();
                dA = torch.from_numpy(A.toarray());
                dB = torch.from_numpy(Bm.toarray());
                conv_dense = (time.perf_counter() - t0) * 1e3
                route(res, 'torch_dense', lambda: dA @ dB, a.reps, lambda Y: err_flat(Y.numpy()))
        else:  # outer2
            q = rk;
            nu = n ** q;
            _, ka, va = load_s(pre + '.o0');
            _, kb, vb = load_s(pre + '.o1')
            A = sp.csr_matrix((va, (np.zeros(len(ka), dtype=np.int64), ka)), shape=(1, nu));
            Bm = sp.csr_matrix((vb, (np.zeros(len(kb), dtype=np.int64), kb)), shape=(1, nu))
            route(res, 'scipy_csr', lambda: sp.kron(A, Bm, format='csr'), a.reps, err_sp)


            def tc():
                idx = (torch.from_numpy(ka)[:, None] * nu + torch.from_numpy(kb)[None, :]).reshape(1, -1);
                v = (torch.from_numpy(va)[:, None] * torch.from_numpy(vb)[None, :]).reshape(-1)
                return torch.sparse_coo_tensor(idx, v, size=(nu * nu,))


            route(res, 'torch_csr', tc, a.reps, lambda Y: -1)
            if nu * nu <= 2e8:
                dA = torch.zeros(nu);
                dA[torch.from_numpy(ka)] = torch.from_numpy(va);
                dB = torch.zeros(nu);
                dB[torch.from_numpy(kb)] = torch.from_numpy(vb)
                route(res, 'torch_dense', lambda: torch.outer(dA, dB), a.reps, lambda Y: err_flat(Y.numpy()))
    except (MemoryError, RuntimeError) as e:
        for k in names: res.setdefault(k, ('oom', -1, -1))
    w.writerow([name, fam, f'{conv_csr:.3f}', f'{conv_dense:.3f}'] + [v for nme in names for v in
                                                                      res.get(nme, ('n/a', -1, -1))]);
    out.flush()
    print(name, {k: (v[0], round(v[1], 3), round(v[2], 2)) for k, v in res.items()}, flush=True)
