#!/usr/bin/env python3
"""Model selection + fit for the Gustavson SpGEMM time (A2): forward selection over a library of structural terms with non-negative least squares on RELATIVE error, scored by
leave-one-n-out cross-validation (cases of one size never train their own test). Two feature tiers: `stats` (exact flops from the row-length walk, expected output size, non-empty rows)
and `header` (uniform estimate flops = nnzA*nnzB/K, rows = min(M, nnz)). Usage: fit_spgemm.py <dir with bench_workloads parts *.csv>  (columns spgemm_ms / spgemm1_ms / spgemm_strategy)."""
import csv, glob, math, sys, numpy as np
from scipy.optimize import nnls
C = {}
for fn in glob.glob(sys.argv[1].rstrip('/') + '/*.csv'):
    r = list(csv.DictReader(open(fn)))
    if r and r[0]['spgemm_status'] == 'ok': C[r[0]['case']] = r[0]
parse = lambda s: {k: float(v) for k, v in (x.split('=') for x in s.split(';'))}
rows = []
for c, r in C.items():
    d = parse(r['spgemm_strategy']); n = int(r['n']); nnz = float(r['nnz']); fh = nnz * nnz / n; N2 = n * n
    rows.append(dict(c=c, n=n, nnz=nnz, f=d['f'], eo=d['eo'], o=d['o'], r=d['r'], fh=fh, oh=N2 * (1 - math.exp(-fh / N2)), t2=float(r['spgemm_ms']) * 1e6, t1=float(r['spgemm1_ms']) * 1e6))
def feats(R, tier):
    f = R['f'] if tier == 'stats' else R['fh']; o = R['eo'] if tier == 'stats' else R['oh']; rr = R['r'] if tier == 'stats' else min(R['n'], R['nnz'])
    return {'1': 1e3, 'flops': f, 'out': o, 'rowscan': rr * R['n'] / 64, 'nnzA': R['nnz'], 'rows': rr, 'outlogs': o * math.log2(max(2, o / max(rr, 1))), 'flops_sq': f * math.log2(2 + f / max(rr, 1))}
def fit(rs, key, tier, names):
    X = np.array([[feats(R, tier)[k] for k in names] for R in rs]); y = np.array([R[key] for R in rs]); w = 1 / np.maximum(y, 1e3); return nnls(X * w[:, None], y * w)[0]
def pred(R, tier, names, c): return sum(ci * feats(R, tier)[k] for ci, k in zip(c, names))
def cv(rs, key, tier, names):
    e = []
    for n in sorted(set(R['n'] for R in rs)):
        c = fit([R for R in rs if R['n'] != n], key, tier, names)
        e += [math.log(max(R[key], 1e3) / max(pred(R, tier, names, c), 1e3)) for R in rs if R['n'] == n]
    e = np.array(e); return math.sqrt((e ** 2).mean()), math.exp(np.abs(e).max())
lib = ['1', 'flops', 'out', 'rowscan', 'nnzA', 'rows', 'outlogs', 'flops_sq']
for key in ('t2', 't1'):
    for tier in ('stats', 'header'):
        chosen = []; best = None
        while True:
            cand = [(cv(rows, key, tier, chosen + [k])[0], k) for k in lib if k not in chosen]
            if not cand: break
            e, k = min(cand)
            if best is not None and e > best * 0.97: break
            chosen.append(k); best = e
        e, w = cv(rows, key, tier, chosen)
        print(key, tier, 'terms', chosen, 'coef', np.round(fit(rows, key, tier, chosen), 4), 'LOFO rms log %.3f worst %.1fx' % (e, w))
