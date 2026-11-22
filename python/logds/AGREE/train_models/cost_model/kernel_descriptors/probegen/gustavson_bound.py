#!/usr/bin/env python3
"""Gustavson: price with the EXACT nnz_C (a computation outcome) versus the UPPER BOUND the planner can know before running, nnz_C <= min(flops, M*N) (no collisions: the cost it might be forced to pay).
usage: gustavson_bound.py <machine.conf>   - same 33 held-out / corner / controlled timings as check_gustavson.py"""
import os, re, sys
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, HERE)
import numpy as np, cost_terms as ct
m = ct.read_machine(sys.argv[1]); pts = []
for f in ('gustavson_corners_v1.txt', 'gustavson_heldout_v1.txt', 'gustavson_controlled_v1.txt'):
    for l in open(os.path.join(HERE, 'results', f)):
        g = re.match(r'M=(\d+) K=(\d+) N=(\d+) ra=(\d+) rb=(\d+) \| nnzA=(\d+) nnzB=(\d+) flops=(\d+) nnzC=(\d+) \| numeric (\d+) ns', l)
        if g: pts.append(tuple(map(int, g.groups())))
ex, ub, gap = [], [], []
for M, K, N, ra, rb, nA, nB, fl, nC, ns in pts:
    ub_c = min(fl, M * N); ex.append(ct.gustavson(m, M, K, N, nA, nB, fl, nC) / ns); ub.append(ct.gustavson(m, M, K, N, nA, nB, fl, ub_c) / ns); gap.append(ub_c / max(1, nC))
ex, ub, gap = map(np.array, (ex, ub, gap))
print(f'{len(pts)} points   nnz_C upper bound / exact: median {np.median(gap):.3f}  max {gap.max():.3f}  (1.0 = no collisions)')
print(f'exact nnz_C       median |err| {100*np.median(abs(ex-1)):.1f}%  max {100*max(abs(ex-1)):.1f}%  pred/meas {ex.min():.2f}..{ex.max():.2f}')
print(f'upper-bound nnz_C median |err| {100*np.median(abs(ub-1)):.1f}%  max {100*max(abs(ub-1)):.1f}%  pred/meas {ub.min():.2f}..{ub.max():.2f}   (never below the exact prediction: {bool((ub >= ex - 1e-12).all())})')
for (M, K, N, ra, rb, nA, nB, fl, nC, ns), g in zip(pts, gap):
    if g > 1.02: print(f'  collisions: M={M} N={N} flops={fl} nnzC={nC} -> bound/exact {g:.2f}  pred/meas exact {ct.gustavson(m, M, K, N, nA, nB, fl, nC) / ns:.2f} -> bound {ct.gustavson(m, M, K, N, nA, nB, fl, min(fl, M * N)) / ns:.2f}')
