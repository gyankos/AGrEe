#!/usr/bin/env python3
"""End-to-end Python timings for the workloads of manifest2.csv, charged like the C++ `auto` call.

The C++ `einsum_auto_dense` receives the SPARSE operands (COO keys/values) and delivers the result; so every Python
route here is timed FROM THE SAME COO keys/values, with every conversion inside the measured time:
    total = conversion(COO -> that route's format: dense scatter | scipy CSR | torch CSR/COO) + kernel.
Conversions and kernels are medians of repeated runs (adaptive repetitions: many for micro-second work, 3+ for slow work;
the first, cold run is discarded when there are repetitions).  Columns:
    dens_ms        COO -> all dense operands (zeros + scatter), the cost torch.einsum needs
    conv_scipy_ms  COO -> scipy CSR operands          conv_torch_ms  COO -> torch sparse operands (CSR/COO)
    einsum_ms      torch.einsum(eq, dense operands)   (the generic Python equivalent of `auto`; dense operands already built)
    <route>_ms     kernel only (pre-built input), <route>_tot_ms = conversion + kernel
    py_best_tot    min over the routes' totals (the best Python implementation we have, input conversion charged)
    einsum_tot     dens_ms + einsum_ms
One thread.  Usage: scale_python3.py <dir> [--csv out] [--only s] [--rlimit-gb G] [--maxdense N]"""
import os, sys, csv, time, resource, argparse
os.environ.setdefault('OMP_NUM_THREADS', '1'); os.environ.setdefault('MKL_NUM_THREADS', '1')
import numpy as np, scipy.sparse as sp, torch
torch.set_num_threads(1)
ap = argparse.ArgumentParser(); ap.add_argument('dir'); ap.add_argument('--csv', default='scale_python3.csv'); ap.add_argument('--only', default=''); ap.add_argument('--rlimit-gb', type=float, default=6.0); ap.add_argument('--maxdense', type=float, default=2e8)
a = ap.parse_args(); lim = int(a.rlimit_gb * 2**30); resource.setrlimit(resource.RLIMIT_AS, (lim, lim))

MAD = {}
def timeit(f, reps=None, tag=None):
    t0 = time.perf_counter(); r = f(); cold = (time.perf_counter() - t0) * 1e3
    n = reps if reps else (300 if cold < 0.05 else 100 if cold < 0.5 else 30 if cold < 5 else 9 if cold < 100 else 5 if cold < 500 else 3 if cold < 3000 else 0)
    ts = []
    for _ in range(n):
        t = time.perf_counter(); f(); ts.append((time.perf_counter() - t) * 1e3)
    ts.sort(); med = ts[len(ts) // 2] if ts else cold
    if tag: MAD[tag] = (sorted(abs(t - med) for t in ts)[len(ts) // 2] if len(ts) >= 3 else 0.0)   # raw MAD; the analysis scales it by 1.4826
    return med, r
def guarded(f, tag=None):
    try: return ('ok',) + timeit(f, tag=tag)
    except (MemoryError, RuntimeError, ValueError) as e:
        return ('oom' if ('alloc' in str(e).lower() or isinstance(e, MemoryError)) else 'error: ' + str(e)[:60].replace(',', ';').replace('\n', ' '), -1, None)
def load_s(p): return np.load(p + '.dims.npy'), np.load(p + '.keys.npy'), np.load(p + '.vals.npy')

rows = list(csv.DictReader(open(os.path.join(a.dir, 'manifest2.csv'))))
cols = ['dens_mad', 'conv_scipy_mad', 'conv_torch_mad', 'einsum_mad', 'torch_csr_mad', 'torch_dense_mad', 'scipy_csr_mad', 'dens_ms', 'conv_scipy_ms', 'conv_torch_ms', 'einsum_status', 'einsum_ms', 'einsum_err_u', 'torch_csr_status', 'torch_csr_ms', 'torch_dense_status', 'torch_dense_ms', 'scipy_csr_status', 'scipy_csr_ms',
        'einsum_tot', 'torch_csr_tot', 'torch_dense_tot', 'scipy_csr_tot', 'py_best_tot', 'py_best_kernel']
out = open(a.csv, 'w', newline=''); w = csv.writer(out); w.writerow(['case', 'family'] + cols)
def dims_of(r, j):
    return [int(r[f'd{k}.op{j}']) for k in range(7) if r.get(f'd{k}.op{j}', '') != '']
for r in rows:
    name, fam, eq = r['case'], r['family'], r['eq']
    if a.only and a.only not in name: continue
    n, rk, R, numel = int(r['n']), int(r['rank']), int(r['R']), int(r['numel']); roles = r['roles']
    cells = np.load(os.path.join(a.dir, name + '.ref.cells.npy')); rv = np.load(os.path.join(a.dir, name + '.ref.val.npy')); rm = np.load(os.path.join(a.dir, name + '.ref.mag.npy'))
    def err_flat(Y):
        Y = np.asarray(Y).reshape(-1); return float(np.max(np.abs(Y[cells].astype(np.float64) - rv) / (rm * 5.96e-8 + 1e-30)))
    pre = os.path.join(a.dir, name); R_ = {}
    nops = len(roles); odims = [dims_of(r, j + 1) for j in range(nops)]
    S, Dn = {}, {}
    for k, ch in enumerate(roles):
        if ch == 'S': S[k] = load_s(f'{pre}.o{k}')
        else: Dn[k] = np.load(f'{pre}.o{k}.npy')
    sp_ok = True
    # ---- dense operands: COO -> dense (charged), dense operands used as they are
    def densify():
        ops = []
        for k in range(nops):
            if k in S:
                _, keys, vals = S[k]; D = np.zeros(int(np.prod(odims[k])), dtype=np.float32); D[keys] = vals; ops.append(torch.from_numpy(D.reshape(odims[k])))
            else: ops.append(torch.from_numpy(Dn[k].reshape(odims[k])))
        return ops
    dense_cells = sum(int(np.prod(odims[k])) for k in S)
    try:
        if dense_cells > a.maxdense: raise MemoryError
        dens_ms, ops = timeit(densify, tag='dens')
    except (MemoryError, RuntimeError, ValueError):
        dens_ms, ops = -1, None
    # ---- generic einsum on the dense operands
    if ops is not None:
        st, ms, y = guarded(lambda: torch.einsum(eq, *ops), 'einsum')
        R_['einsum'] = (st, ms, (err_flat(y.numpy()) if (y is not None and y.dim() > 0) else (float(abs(float(y) - rv[0]) / (rm[0] * 5.96e-8 + 1e-30)) if y is not None else -1)))
    else: R_['einsum'] = ('skipped', -1, -1)
    conv_scipy = conv_torch = -1
    try:
        if fam == 'batched':
            _, keys, vals = S[0]; B = Dn[1]; nb = int(np.prod(odims[0][:-2])); Bf = B.reshape(nb, n, R); tB = torch.from_numpy(Bf)
            def c_t():
                b_ = keys // (n * n); ij = keys % (n * n)
                return torch.sparse_coo_tensor(torch.from_numpy(np.stack([b_, ij // n, ij % n]).astype(np.int64)), torch.from_numpy(vals), size=(nb, n, n)).coalesce()
            conv_torch, tA = timeit(c_t, tag='conv_torch')
            def c_s():
                b_ = keys // (n * n); ij = keys % (n * n)
                return sp.csr_matrix((vals, (b_ * n + (ij // n), b_ * n + (ij % n))), shape=(nb * n, nb * n))
            conv_scipy, bd = timeit(c_s, tag='conv_scipy'); Bm = Bf.reshape(nb * n, R)
            R_['torch_csr'] = guarded(lambda: torch.bmm(tA, tB), 'torch_csr')
            if ops is not None:
                tD = ops[0].reshape(nb, n, n); R_['torch_dense'] = guarded(lambda: torch.bmm(tD, tB), 'torch_dense')
            R_['scipy_csr'] = guarded(lambda: bd @ Bm, 'scipy_csr')
        elif fam == 'chain3':
            _, keys, vals = S[0]; P1, P2 = Dn[1], Dn[2]; M = numel // n
            def c_s(): return sp.csr_matrix((vals, (keys // n, keys % n)), shape=(M, n))
            conv_scipy, A = timeit(c_s, tag='conv_scipy')
            def c_t():
                A_ = c_s(); return torch.sparse_csr_tensor(torch.from_numpy(A_.indptr.astype(np.int64)), torch.from_numpy(A_.indices.astype(np.int64)), torch.from_numpy(A_.data), size=(M, n))
            conv_torch, tA = timeit(c_t, tag='conv_torch'); tP1, tP2 = torch.from_numpy(P1.reshape(n, -1)), torch.from_numpy(P2.reshape(P2.shape[0] if P2.ndim > 1 else n, -1))
            R_['scipy_csr'] = guarded(lambda: (A @ P1.reshape(n, -1)) @ P2.reshape(P1.reshape(n, -1).shape[1], -1), 'scipy_csr')
            R_['torch_csr'] = guarded(lambda: torch.sparse.mm(tA, tP1) @ tP2, 'torch_csr')
            if ops is not None:
                tD = ops[0].reshape(M, n); R_['torch_dense'] = guarded(lambda: torch.linalg.multi_dot([tD, tP1, tP2]), 'torch_dense')
        elif fam == 'star':
            ne = numel // n // n
            def c_s(): return [sp.csr_matrix((S[k][2], (S[k][1] // n, S[k][1] % n)), shape=(numel // n, n)) for k in range(3)]
            conv_scipy, X = timeit(c_s, tag='conv_scipy')
            def c_t(): return [torch.sparse_csr_tensor(torch.from_numpy(x.indptr.astype(np.int64)), torch.from_numpy(x.indices.astype(np.int64)), torch.from_numpy(x.data), size=x.shape) for x in c_s()]
            conv_torch, tX = timeit(c_t, tag='conv_torch')
            def sc():
                p = None
                for x in X: s = np.asarray(x.sum(axis=1)).reshape(-1); p = s if p is None else p * s
                return p.reshape(n, ne).sum(1)
            R_['scipy_csr'] = guarded(sc, 'scipy_csr')
            def tc():
                p = None
                for x in tX: s = torch.sparse.sum(x.to_sparse_coo(), dim=1).to_dense(); p = s if p is None else p * s
                return p.reshape(n, ne).sum(1)
            R_['torch_csr'] = guarded(tc, 'torch_csr')
            if ops is not None:
                D = [o.reshape(numel // n, n) for o in ops]
                def td():
                    p = None
                    for x in D: s = x.sum(1); p = s if p is None else p * s
                    return p.reshape(n, ne).sum(1)
                R_['torch_dense'] = guarded(td, 'torch_dense')
        elif fam == 'triangle':
            ne = n ** (rk - 2)
            def c_s():
                M = []
                for k in range(3):
                    keys, vals = S[k][1], S[k][2]; e = keys % ne; ij = keys // ne; i = ij // n; j = ij % n
                    M.append(sp.csr_matrix((vals, (e * n + (i if k < 2 else j), e * n + (j if k < 2 else i))), shape=(ne * n, ne * n)))
                return M
            conv_scipy, M = timeit(c_s, tag='conv_scipy')
            def c_t(): return [torch.sparse_csr_tensor(torch.from_numpy(m.indptr.astype(np.int64)), torch.from_numpy(m.indices.astype(np.int64)), torch.from_numpy(m.data), size=m.shape) for m in c_s()]
            conv_torch, tM = timeit(c_t, tag='conv_torch')
            R_['scipy_csr'] = guarded(lambda: float((M[0] @ M[1]).multiply(M[2]).sum()), 'scipy_csr')
            def tc():
                C = torch.sparse.mm(tM[0], tM[1]).to_sparse_coo().coalesce(); Cd = tM[2].to_sparse_coo().coalesce()
                return float(torch.sparse.sum(C * Cd))
            R_['torch_csr'] = guarded(tc, 'torch_csr')
        else:   # outer2: sparse (COO) delivery in C++; Python sparse routes build sparse results, the dense route a dense outer product
            q = rk; nu = n ** q; ka, va = S[0][1], S[0][2]; kb, vb = S[1][1], S[1][2]
            def c_s(): return sp.csr_matrix((va, (np.zeros(len(ka), dtype=np.int64), ka)), shape=(1, nu)), sp.csr_matrix((vb, (np.zeros(len(kb), dtype=np.int64), kb)), shape=(1, nu))
            conv_scipy, (A, Bm) = timeit(c_s, tag='conv_scipy'); conv_torch = 0.0
            R_['scipy_csr'] = guarded(lambda: sp.kron(A, Bm, format='csr'), 'scipy_csr')
            def tc():
                idx = (torch.from_numpy(ka)[:, None] * nu + torch.from_numpy(kb)[None, :]).reshape(1, -1); v = (torch.from_numpy(va)[:, None] * torch.from_numpy(vb)[None, :]).reshape(-1)
                return torch.sparse_coo_tensor(idx, v, size=(nu * nu,))
            R_['torch_csr'] = guarded(tc, 'torch_csr')
            if ops is not None and nu * nu <= a.maxdense:
                dA, dB = ops[0].reshape(-1), ops[1].reshape(-1); R_['torch_dense'] = guarded(lambda: torch.outer(dA, dB), 'torch_dense')
    except (MemoryError, RuntimeError) as e:
        for k in ('scipy_csr', 'torch_csr', 'torch_dense'): R_.setdefault(k, ('oom', -1, None))
    g = lambda k: R_.get(k, ('n/a', -1, None))
    def tot(kernel, conv): return kernel + conv if kernel >= 0 and conv >= 0 else -1
    e_tot = tot(g('einsum')[1], dens_ms) if g('einsum')[0] == 'ok' else -1
    t_tot = {'torch_csr': tot(g('torch_csr')[1], conv_torch) if g('torch_csr')[0] == 'ok' else -1,
             'torch_dense': tot(g('torch_dense')[1], dens_ms) if g('torch_dense')[0] == 'ok' else -1,
             'scipy_csr': tot(g('scipy_csr')[1], conv_scipy) if g('scipy_csr')[0] == 'ok' else -1}
    cand = [v for v in [e_tot] + list(t_tot.values()) if v >= 0]; kern = [g(k)[1] for k in ('einsum', 'torch_csr', 'torch_dense', 'scipy_csr') if g(k)[0] == 'ok' and g(k)[1] >= 0]
    MD = lambda k: f'{MAD.get(k, 0.0):.6f}'
    w.writerow([name, fam, MD('dens'), MD('conv_scipy'), MD('conv_torch'), MD('einsum'), MD('torch_csr'), MD('torch_dense'), MD('scipy_csr'), f'{dens_ms:.6f}', f'{conv_scipy:.6f}', f'{conv_torch:.6f}', g('einsum')[0], f'{g("einsum")[1]:.6f}', g('einsum')[2] if g('einsum')[2] is not None else -1,
                g('torch_csr')[0], f'{g("torch_csr")[1]:.6f}', g('torch_dense')[0], f'{g("torch_dense")[1]:.6f}', g('scipy_csr')[0], f'{g("scipy_csr")[1]:.6f}',
                f'{e_tot:.6f}', f'{t_tot["torch_csr"]:.6f}', f'{t_tot["torch_dense"]:.6f}', f'{t_tot["scipy_csr"]:.6f}', f'{min(cand):.6f}' if cand else -1, f'{min(kern):.6f}' if kern else -1]); out.flush()
    print(name, 'dens', round(dens_ms, 4), 'einsum', g('einsum')[0], round(g('einsum')[1], 4), 'best_tot', round(min(cand), 4) if cand else None, flush=True)
