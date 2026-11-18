#!/usr/bin/env python3
"""fit_gateway_threshold.py TABLE.csv DIR : per query class the dflops below which the gateway (instead of ForeSum) decides.
DIR holds ab_gwall_S.csv (gateway for every case) and ab_studentok_notier_S.csv (ForeSum for every case; both written by run_ablation_cpp.sh with routes.by_class=0) of the held-out cases of split S (autotime, same process settings).
Leave-one-split-out: the threshold of split S is fitted on the held-out cases of the OTHER splits (minimising the summed time), then scored on S. Prints per class the fitted thresholds and the totals."""
import sys, collections, numpy as np, pandas as pd
t = pd.read_csv(sys.argv[1], low_memory=False, usecols=['case', 'dflops']); dfl = t.groupby('case').dflops.first(); D = sys.argv[2]
def load(v, s): return pd.read_csv(f'{D}/ab_{v}_{s}.csv').groupby('case').auto_ms.median()
fam = lambda c: c.split('_')[0]
rows = {}
for s in (7, 8, 9):
    g, f = load('gwall', s), load('studentok_notier', s)
    for c in g.index.intersection(f.index):
        if g[c] > 0 and f[c] > 0 and c in dfl.index and '@' not in c and ':' not in c: rows[(s, c)] = (g[c], f[c], dfl[c], fam(c))
df = pd.DataFrame([(s, c, *v) for (s, c), v in rows.items()], columns=['split', 'case', 'gw', 'fs', 'dfl', 'fam'])
def fit(sub):
    cand = [0.0] + sorted(sub.dfl.unique()) + [float('inf')]
    return min(cand, key=lambda th: np.where(sub.dfl < th, sub.gw, sub.fs).sum())
tot = collections.defaultdict(float); thr_out = {}
for s in (7, 8, 9):
    te = df[df.split == s]; tr = df[df.split != s]; th = {f: fit(tr[tr.fam == f]) for f in df.fam.unique()}; thr_out[s] = th
    pick = np.array([th[f] for f in te.fam]); use_gw = te.dfl.values < pick
    tot['gateway everywhere'] += te.gw.sum(); tot['ForeSum everywhere'] += te.fs.sum(); tot['threshold (fitted on the other splits)'] += np.where(use_gw, te.gw, te.fs).sum(); tot['oracle of the two'] += np.minimum(te.gw, te.fs).sum()
    tot['n'] += len(te)
print('held-out cases (summed over splits): n=%d' % tot['n'])
for k in ('gateway everywhere', 'ForeSum everywhere', 'threshold (fitted on the other splits)', 'oracle of the two'): print('  %-42s %9.3f ms' % (k, tot[k]))
for s in (7, 8, 9): print('thresholds split', s, {f: ('%.3g' % v) for f, v in sorted(thr_out[s].items())})
allth = {f: fit(df[df.fam == f]) for f in df.fam.unique()}; print('deployment thresholds (all splits):', {f: '%.3g' % v for f, v in sorted(allth.items())})
print('pass them to the gateway arm:  GATEWAY_PARAMS="' + ' '.join('--param routes.thr.%s=%.3g' % (f, v) for f, v in sorted(allth.items())) + '"  (class names as the decision uses them: outer2 -> outer)')
for f in sorted(df.fam.unique()):
    x = df[df.fam == f]; print('  %-9s n=%3d  gateway %8.3f ms  ForeSum %8.3f ms  gateway faster on %3.0f%%' % (f, len(x), x.gw.sum(), x.fs.sum(), 100 * (x.gw < x.fs).mean()))
