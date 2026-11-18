#!/usr/bin/env python3
"""plot_1bc.py <out_dir_of_analyze_1bc> - two figures: 1b_oracles.png (speed-up of the best C++ route over the best Python implementation per family for oracles A/B/C) and
1c_regret.png (geomean time / oracle C of L1 baseline, L2 cost model, L3 ForeSum [+ student variants] per family and for ALL). Reads 1b_instances.csv and 1c_instances.csv."""
import sys, os
import numpy as np, pandas as pd, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
o = sys.argv[1]; gm = lambda s: float(np.exp(np.log(s.dropna()[s.dropna() > 0]).mean()))
b = pd.read_csv(os.path.join(o, '1b_instances.csv')); fam = ['triangle', 'chain3', 'batched', 'star', 'outer2']; fam = [f for f in fam if f in set(b.family)] + ['ALL']
fig, ax = plt.subplots(figsize=(8, 4)); w = .27
for i, (lab, col) in enumerate((('A dense, no stream', 'cpp_best_ms'), ('B dense, stream', 'cpp_B_ms'), ('C any delivery, stream', 'cpp_C_ms'))):
    v = [gm(b.py_best_ms / (b if f == 'ALL' else b[b.family == f])[col]) for f in fam]; ax.bar(np.arange(len(fam)) + (i - 1) * w, v, w, label=lab)
ax.axhline(1, color='k', lw=.8); ax.set_yscale('log'); ax.set_xticks(range(len(fam))); ax.set_xticklabels(fam); ax.set_ylabel('geomean speed-up vs best Python (x)'); ax.set_title('1b: best C++ route vs best Python'); ax.legend(fontsize=8)
fig.tight_layout(); fig.savefig(os.path.join(o, '1b_oracles.png'), dpi=150)
p = os.path.join(o, '1c_instances.csv')
if os.path.exists(p):
    c = pd.read_csv(p); V = [(n, k) for n, k in (('L1 baseline', 'baseline'), ('L2 cost model', 'cost'), ('L3 ForeSum', 'L3'), ('student', 'student'), ('student+ok', 'studentok'), ('+gateway', 'gateway')) if f'{k}_ms' in c]
    fam = [f for f in ['triangle', 'chain3', 'batched', 'star', 'outer2'] if f in set(c.family)] + ['ALL']; fig, ax = plt.subplots(figsize=(9, 4)); w = .8 / max(1, len(V))
    for i, (n, k) in enumerate(V):
        v = [gm((c if f == 'ALL' else c[c.family == f])[f'{k}_ms'] / (c if f == 'ALL' else c[c.family == f]).cpp_C_ms) for f in fam]; ax.bar(np.arange(len(fam)) + (i - (len(V) - 1) / 2) * w, v, w, label=n)
    ax.axhline(1, color='k', lw=.8); ax.set_yscale('log'); ax.set_xticks(range(len(fam))); ax.set_xticklabels(fam); ax.set_ylabel('geomean time / oracle C'); ax.set_title('1c: automatic pick (decision + kernel + delivery) vs oracle C'); ax.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(os.path.join(o, '1c_regret.png'), dpi=150)
print('written', o)
