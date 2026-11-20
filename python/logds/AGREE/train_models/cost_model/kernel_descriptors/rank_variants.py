#!/usr/bin/env python3
"""Scores model variants on saved timings: absolute error, short-row slice, pairwise ranking by measured gap, and the matched sorted-vs-random pairs (the layout decision).
usage: python rank_variants.py <timings.csv> <descriptors.json> <machine.conf>"""
import sys, itertools, os
import numpy as np
timings, descf, machf = sys.argv[1:4]
sys.argv = ['x', '--from-csv', timings, descf, machf, '/dev/null']
here = os.path.dirname(os.path.abspath(__file__))
exec(compile(open(os.path.join(here, 'validate_costs.py')).read().split("print(f'{len(rows)} timed")[0], 'v', 'exec'))
ROB = int(m.get('rob_uops', 224))      # reorder-buffer micro-ops: measured by the ROB probe (profile key rob_uops)
OFF = dict(bw_mode='total', lat_span=False, add_starts=False, rob=0)
V = {'v3 (old defaults)': OFF, 'v4 default (additive start)': {}, 'v4 + RMW floor (unaligned)': dict(rmw=True), 'v4 + RMW floor (aligned)': dict(rmw=True, aligned=True), 'maxg + share all operands': dict(share_all=True), 'v4 + shared bw': dict(bw_mode='shared'), 'shared bw + RMW + grid3 rows': dict(rows='grid3'), 'rows = max(additive, grid3)': dict(rows='max'), 'rows = max, grid only past the cache edge': dict(rows='maxg'), 'per-array bw + RMW + grid3 rows': dict(rows='grid3', bw_mode='per_array'), 'shared + RMW, additive off': dict(add_starts=False), 'v4 + shared bw + RMW': dict(bw_mode='shared', rmw=True), 'v4 + shared bw + RMW aligned': dict(bw_mode='shared', rmw=True, aligned=True), 'grid': dict(mem='grid'), 'grid + RMW': dict(mem='grid', rmw=True), 'grid, no sharing': dict(mem='grid', rmw=True, shared=False), 'grid_excess + RMW': dict(mem='grid_excess', rmw=True), 'grid_excess + RMW aligned': dict(mem='grid_excess', rmw=True, aligned=True), 'A: ROB overlap': dict(**OFF) | dict(rob=ROB), 'B: additive starts': dict(**OFF) | dict(add_starts=True, lat_span=True), 'A+B': dict(**OFF) | dict(rob=ROB, add_starts=True, lat_span=True),
}
def rowb(r):
    a = [int(x) for x in r['params'].split()]; return a[1] * 4 if r['kernel'].startswith('dot') else (a[2] * 4 if r['kernel'].startswith('csc') else 1e9)
sl = np.array([rowb(r) <= 256 for r in rows]); bins = [(1, 1.25), (1.25, 2), (2, 5), (5, 1e9)]
key = lambda r: tuple(r['params'].split()[:3] if r['kernel'].startswith('dot') else r['params'].split()[:4])
grp = {}
for i, r in enumerate(rows): grp.setdefault((BASE[r['kernel']], key(r)), {})[r['kernel']] = i
print(f"{'variant':20s} {'median':>7s} {'max over':>8s} {'min':>5s} | short-row med | pair acc all/short | by gap <1.25x 1.25-2x 2-5x | matched pairs  ratio rand/sorted (meas med 1.06)")
for name, kw in V.items():
    P = run(**kw); z = np.array([p['pred_ns'] for p in P]); e = np.abs(z / y - 1)
    def acc(idx):
        o = {b: [0, 0] for b in bins}; t = [0, 0]
        for i, j in itertools.combinations(idx, 2):
            mr = max(y[i], y[j]) / min(y[i], y[j]); ok = (z[i] < z[j]) == (y[i] < y[j]); t[0] += ok; t[1] += 1
            for b in bins:
                if b[0] <= mr < b[1]: o[b][0] += ok; o[b][1] += 1
        return o, t
    o, t = acc(np.arange(len(rows))); os_, ts = acc(np.where(sl)[0]); res = []
    for (b, k), v in grp.items():
        pr = ('dot_rows', 'dot_rows_rand') if b == 'dot_rows' else ('csc', 'csc_shuf')
        if pr[0] in v and pr[1] in v: i, j = v[pr[0]], v[pr[1]]; res.append(((z[i] < z[j]) == (y[i] < y[j]), z[j] / z[i], y[j] / y[i]))
    print(f"{name:20s} {100*np.median(e):6.0f}% {z.__truediv__(y).max():8.2f} {(z/y).min():5.2f} | {100*np.median(e[sl]):9.0f}% | {100*t[0]/t[1]:4.1f}% / {100*ts[0]/ts[1]:4.1f}% | " + ' '.join(f"{100*o[b][0]/max(1,o[b][1]):3.0f}%" for b in bins[:3]) + f" | {sum(r[0] for r in res)}/{len(res)}  pred ratio med {np.median([r[1] for r in res]):.2f}  | significant (gap >10%): {sum(r[0] for r in res if r[2] >= 1.10 or r[2] <= 1 / 1.10)}/{sum(1 for r in res if r[2] >= 1.10 or r[2] <= 1 / 1.10)}")
