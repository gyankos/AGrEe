#!/usr/bin/env python3
"""Times kernels (probe_kernel_cost: one process per case, pinned to one core) and compares them with the physics baseline (cost_terms.py).
usage: python validate_costs.py <probe_kernel_cost binary> <descriptors.json> <machine.conf> <out.csv> [core]     (or  --from-csv <timings.csv> <descriptors.json> <machine.conf> <out.csv>  to re-evaluate saved timings)
Reports, per kernel: median / max relative error of T_L1 only, T_L1 + fitted stream + gather terms; and the leave-one-kernel-out error of the fitted weights."""
import csv, json, math, os, subprocess, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from scipy.optimize import nnls
from cost_terms import read_machine, terms

HERE = os.path.dirname(os.path.abspath(__file__))
if sys.argv[1] == '--from-csv': mode, timings, descf, machf, outf = 'csv', *sys.argv[2:6]; exe = None; core = '0'
else: mode, exe, descf, machf, outf = 'run', *sys.argv[1:5]; core = sys.argv[5] if len(sys.argv) > 5 else '0'
desc = json.load(open(descf)); m = read_machine(machf); roles = json.load(open(os.path.join(HERE, 'param_roles.json')))
by = {(d['file'], d['function']): d for d in desc}
WS = [32 << 10, 512 << 10, 8 << 20, 128 << 20]          # working-set targets: L1 / L2 / inside the L3 window / DRAM


def cases():
    out = []
    for n in (16, 64, 256, 1024):
        for ws in WS: out.append(('dot_rows', [20000, n, max(8, ws // (2 * n * 4))]))
    for N in (64, 256, 1024):
        for rn in (4, 32):
            for ws in WS: out.append(('csc', [2000, rn, N, max(8, ws // (N * 4))]))
    for N in (64, 256, 1024, 4096):
        for ws in (16 << 10, 256 << 10, 4 << 20): out.append(('axpy', [65536, N, max(4, ws // (2 * N * 4))]))
    return out


def predict(k, a, ws):
    if k == 'dot_rows': t = terms(by[('sddmm/sddmm_simd.cpp', 'DotRows')], roles, m, dict(nnz=a[0], contract=a[1]), ws)
    elif k == 'csc': t = terms(by[('tspmm/tspmm_simd.cpp', 'Csc')], roles, m, dict(rows=a[0], row_nnz=a[1], N=a[2]), ws)
    else:   # l1_workspace: R entries, each one Axpy of length N (Axpy is not inlined by the extractor) + 2 gathers (G row, W row) per entry (L1Workspace loop 1)
        t = terms(by[('tspmm/tspmm_simd.cpp', 'Axpy')], roles, m, dict(N=a[1]), ws)
        for key in ('l1_ns', 'stream_bytes', 't_stream_ns'): t[key] *= a[0]
        t['gathers'] = 2.0 * a[0]; t['t_gather_ns'] = t['gathers'] * terms(by[('tspmm/tspmm_simd.cpp', 'Axpy')], roles, m, dict(N=a[1]), ws)['t_gather_ns'] if False else t['gathers'] * __import__('cost_terms').interp(m['lat'], ws)
    return t


rows = []
if mode == 'run':
    for k, a in cases():
        r = subprocess.run(['taskset', '-c', core, exe, k] + [str(x) for x in a], capture_output=True, text=True)
        if r.returncode: print('FAILED', k, a, r.stderr.strip()); continue
        f = r.stdout.strip().split(','); rows.append(dict(kernel=k, params=' '.join(map(str, a)), ws_bytes=float(f[-1]), measured_ns=float(f[-3])))
else:
    rows = [dict(kernel=r['kernel'], params=r['params'], ws_bytes=float(r['ws_bytes']) if 'ws_bytes' in r else float(r['ws_kib']) * 1024, measured_ns=float(r['measured_ns'])) for r in csv.DictReader(open(timings))]
for r in rows:
    t = predict(r['kernel'], [int(x) for x in r['params'].split()], r['ws_bytes']); r.update(l1_ns=t['l1_ns'], t_stream_ns=t['t_stream_ns'], t_gather_ns=t['t_gather_ns'])
K = np.array([r['kernel'] for r in rows]); y = np.array([r['measured_ns'] for r in rows])
X = np.array([[r['l1_ns'], r['t_stream_ns'], r['t_gather_ns']] for r in rows])


def fit(idx):   # non-negative weights minimising the RELATIVE error: rows divided by the measured time
    w, _ = nnls(X[idx] / y[idx][:, None], np.ones(idx.sum())); return w


def rel(pred, mask): e = np.abs(pred[mask] / y[mask] - 1); return np.median(e), e.max()


w_all = fit(np.ones(len(y), bool)); print('fitted weights (L1, stream, gather):', np.round(w_all, 3))
print(f"{'kernel':9s} {'L1 only (w=1)':>20s} {'L1+stream+gather fitted':>26s} {'leave-this-kernel-out':>24s}")
for k in ('dot_rows', 'csc', 'axpy', 'ALL'):
    mask = np.ones(len(y), bool) if k == 'ALL' else K == k
    p1 = X[:, 0]; p2 = X @ w_all; p3 = np.zeros(len(y))
    if k != 'ALL': p3[mask] = X[mask] @ fit(~mask)
    else:
        for kk in set(K): mk = K == kk; p3[mk] = X[mk] @ fit(~mk)
    a, b, c = rel(p1, mask), rel(p2, mask), rel(p3, mask)
    print(f'{k:9s} median {100 * a[0]:5.0f}% max {100 * a[1]:5.0f}%   median {100 * b[0]:5.0f}% max {100 * b[1]:5.0f}%   median {100 * c[0]:5.0f}% max {100 * c[1]:5.0f}%')
with open(outf, 'w', newline='') as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0]) + ['pred_fit']); w.writeheader()
    for r, p in zip(rows, X @ w_all): w.writerow({**r, 'pred_fit': p})
