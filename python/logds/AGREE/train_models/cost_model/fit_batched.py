#!/usr/bin/env python3
"""fit_batched.py - time equations of the batched live-row routes (A3a MKL on compact CSR, A3b own kernel), RowSparse and dense delivery.
Terms (all structural): 1, nnz*N, live*N, live (row overhead), P4 = expected touched 4 KiB pages, H2 = expected touched 2 MiB pages, rows_total*N (full pass).
Forward selection + NNLS on relative error; leave-one-group-out CV over the rank group. Usage: fit_batched.py wl_batched.csv"""
import csv, math, sys, re
import numpy as np
from scipy.optimize import nnls
rows = list(csv.DictReader(open(sys.argv[1])))
def feats(strat):
    d = dict(kv.split('=') for kv in strat.split(';'))
    live, tot, nnz, N = (float(d[k]) for k in ('live', 'rows', 'nnz', 'N'))
    P = max(1.0, tot * N * 4 / 4096); H = max(1.0, P / 512)
    return {'1': 1.0, 'nnz*N': nnz * N * 1e-6, 'live*N': live * N * 1e-6, 'live': live * 1e-6,
            'P4': P * (1 - math.exp(-live / P)) * 1e-3, 'H2': H * (1 - math.exp(-live / H)) * 1e-3, 'tot*N': tot * N * 1e-6}
names = ['1', 'nnz*N', 'live*N', 'live', 'P4', 'H2', 'tot*N']
def fit(X, y, cols):
    A = X[:, cols] / y[:, None]; c, _ = nnls(A, np.ones(len(y))); return c
for route in ('bat_own_rs', 'bat_mkl_rs', 'bat_own_d', 'bat_mkl_d'):
    R = [r for r in rows if r[route + '_status'] == 'ok']
    X = np.array([[feats(r[route + '_strategy'])[n] for n in names] for r in R]); y = np.array([float(r[route + '_ms']) for r in R])
    grp = np.array([int(r['rank']) for r in R])
    sel = []
    best = None
    for _ in range(4):
        cand = None
        for j in range(len(names)):
            if j in sel: continue
            cols = sel + [j]; err = 0
            for g in set(grp):
                tr = grp != g; c = fit(X[tr], y[tr], cols); pred = X[~tr][:, cols] @ c; err += np.sum(np.abs(pred / y[~tr] - 1))
            err /= len(y)
            if cand is None or err < cand[0]: cand = (err, j)
        if best is not None and cand[0] > best[0] * 0.97: break
        sel.append(cand[1]); best = (cand[0], list(sel))
    c = fit(X, y, best[1]); pred = X[:, best[1]] @ c
    print(f"{route}: CV mean|rel err| {best[0]:.3f}  t_ms = " + ' + '.join(f"{ci:.4g}*{names[j]}" for ci, j in zip(c, best[1])))
