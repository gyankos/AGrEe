#!/usr/bin/env python3
"""Fits the additive + multiplicative constants of the matrix-product routes from bench_scale's forced-route timings (ttm family):
   MKL SpMM : t = a_m + b_m * nnz*R
   GEMM     : t = a_g + b_g * M*K*R + c_s * nnz + c_z * M*K          (c_s, c_z: the sparse -> dense image conversion, no mirror)
   join     : t = a_j + b_j * nnz*R + c_o * M*R                      (c_o: zero-fill + write-back of the dense output)
Weighted NNLS (weights 1/t: relative error). Calibration set = ranks in --train, held-out = the other ranks. Prints constants, the held-out geo-mean ratio predicted/measured
and rms of log ratio, and how often the fitted model picks the faster of {MKL, GEMM, join} on the held-out cases (regret when it does not).
Usage: fit_matprod.py sweep_ours.csv [--train 2,3,4]"""
import csv, sys, math, numpy as np
from scipy.optimize import nnls
rows = [r for r in csv.DictReader(open(sys.argv[1])) if r['family'] == 'ttm']
train = set(map(int, sys.argv[sys.argv.index('--train') + 1].split(','))) if '--train' in sys.argv else {2, 3, 4}
def val(r, k): return float(r[k + '_ms']) * 1e6 if r[k + '_status'] == 'ok' else None
D = []
for r in rows:
    n, rk, R = int(r['n']), int(r['rank']), int(r['R']); numel = int(r['numel']) if False else n ** rk; nnz = int(r['nnz']); M = numel // n; K = n
    D.append(dict(rank=rk, nnz=nnz, M=M, K=K, R=R, mkl=val(r, 'mkl'), gemm=val(r, 'gemm'), join=val(r, 'join'), case=r['case']))
feat = {'mkl': lambda d: [1, d['nnz'] * d['R']], 'gemm': lambda d: [1, d['M'] * d['K'] * d['R'], d['nnz'], d['M'] * d['K']], 'join': lambda d: [1, d['nnz'] * d['R'], d['M'] * d['R']]}
names = {'mkl': ['a_ns', 'per_nnzR_ns'], 'gemm': ['a_ns', 'per_MKR_ns', 'scatter_per_nnz_ns', 'zero_per_MK_ns'], 'join': ['a_ns', 'per_nnzR_ns', 'zero_per_MR_ns']}
fit = {}
for k in feat:
    tr = [d for d in D if d['rank'] in train and d[k]]
    A = np.array([feat[k](d) for d in tr], float); y = np.array([d[k] for d in tr], float); w = 1 / y
    c = nnls(A * w[:, None], y * w)[0]; fit[k] = c
    ho = [d for d in D if d['rank'] not in train and d[k]]
    pr = [float(np.dot(feat[k](d), c)) for d in ho]; ratio = [p / d[k] for p, d in zip(pr, ho)]
    lg = [math.log(x) for x in ratio if x > 0]
    print(f"{k:5s} " + ", ".join(f"{n}={v:.4g}" for n, v in zip(names[k], c)) + f"   held-out: geo-mean pred/meas {math.exp(sum(lg)/len(lg)):.2f}, rms log {math.sqrt(sum(x*x for x in lg)/len(lg)):.2f} (n={len(ho)})")
# routing quality on held-out cases
ok = 0; reg = []
for d in D:
    if d['rank'] in train or not (d['mkl'] and d['gemm'] and d['join']): continue
    pred = {k: float(np.dot(feat[k](d), fit[k])) for k in feat}; pick = min(pred, key=pred.get); best = min(('mkl', 'gemm', 'join'), key=lambda k: d[k])
    ok += pick == best; reg.append(d[pick] / d[best])
print(f"held-out routing: fitted model picks the fastest of mkl/gemm/join in {ok}/{len(reg)} cases, regret geo-mean {math.exp(sum(map(math.log, reg))/len(reg)):.3f}, worst {max(reg):.2f}")
