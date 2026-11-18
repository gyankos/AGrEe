"""Offline comparison of small route-pick models on the SMALL instances, held-out (splits 7/8/9 by base case).
Labels = measured best route (dense delivery) of the train cases; inputs = macro features known before any kernel runs.
Score = table time of the picked route (kernel only) vs the best measured route vs the ForeSum pick (abl1c_B3 table_pick_ms), on the test cases."""
import csv, math, sys, collections, statistics as st
import numpy as np
from sklearn.tree import DecisionTreeClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import LinearSVC
from sklearn.preprocessing import StandardScaler

SMALL = float(sys.argv[1]) if len(sys.argv) > 1 else 1e6   # dflops threshold of "small"
TABLE = sys.argv[2] if len(sys.argv) > 2 else 'table_thin_v3.csv'
FAMS = ['batched', 'chain3', 'star', 'triangle', 'outer2']
feat = {}; times = collections.defaultdict(dict)
for r in csv.DictReader(open(TABLE)):
    c = r['case']
    if r['status'] != 'ok' or c.startswith('cover.') or ':bwd' in c: continue
    dense = r['want'] == 'dense' or (r['want'] == 'any' and r['r.native'] == '1')
    if not dense or 'stream' in r['route']: continue
    t = float(r['ms']); d = times[c]
    if r['route'] not in d or t < d[r['route']]: d[r['route']] = t
    if c not in feat:
        try: feat[c] = {k: float(r[k]) for k in ('dflops', 'anumel', 'out_cells', 'nnz', 'q.nops', 'q.ncontr', 'q.nlabels', 'q.nbatch', 'q.out_rank')}
        except ValueError: pass
def fam(c): return c.split('_')[0]
def X(c):
    f = feat[c]; fv = [1.0 if fam(c) == F else 0.0 for F in FAMS]
    dens = f['nnz'] / max(f['anumel'], 1.0)
    return fv + [math.log10(max(f['dflops'], 1)), math.log10(max(f['out_cells'], 1)), math.log10(max(dens, 1e-6)), math.log10(max(f['nnz'], 1)), f['q.nops'], f['q.ncontr'], f['q.nbatch']]
def cases(p): return list(dict.fromkeys(r["case"] for r in csv.DictReader(open(p))))
fs = {}
for s in (7, 8, 9):
    for r in csv.DictReader(open(f'abl1c_B3/ab_studentok_class_{s}.csv')):
        try: fs[(s, r['case'])] = (r['pick'], float(r['table_pick_ms']), float(r['auto_ms']))
        except ValueError: pass
models = {
    'tree d2': lambda: DecisionTreeClassifier(max_depth=2, random_state=0),
    'tree d4': lambda: DecisionTreeClassifier(max_depth=4, random_state=0),
    'tree d8': lambda: DecisionTreeClassifier(max_depth=8, random_state=0),
    'linear (logreg)': lambda: LogisticRegression(max_iter=2000, C=10),
    'linear SVM': lambda: LinearSVC(C=1.0, max_iter=20000),
    'forest 100': lambda: RandomForestClassifier(100, random_state=0),
}
res = collections.defaultdict(list)    # model -> [(pick_time/best)]
fsr = []
for S in (7, 8, 9):
    tr = [c for c in cases(f'splitsB/abl_train_{S}.csv') if c in feat and c in times and feat[c]['dflops'] <= SMALL]
    te = [c for c in cases(f'splitsB/abl_test_{S}.csv') if c in feat and c in times and feat[c]['dflops'] <= SMALL]
    if not tr or not te: continue
    Xtr = np.array([X(c) for c in tr]); ytr = [min(times[c], key=times[c].get) for c in tr]
    sc = StandardScaler().fit(Xtr); Xte = np.array([X(c) for c in te])
    for name, mk in models.items():
        if len(set(ytr)) < 2: continue
        m = mk().fit(sc.transform(Xtr), ytr)
        if hasattr(m, 'predict_proba'): P = m.predict_proba(sc.transform(Xte))
        else: P = m.decision_function(sc.transform(Xte))
        cls = list(m.classes_)
        for i, c in enumerate(te):
            avail = [(P[i][cls.index(r)] if r in cls else -1e9, r) for r in times[c]]
            pick = max(avail)[1]
            best = min(times[c].values())
            res[name].append(times[c][pick] / best)
    for c in te:
        if (S, c) in fs and fs[(S, c)][1] > 0: fsr.append(fs[(S, c)][1] / min(times[c].values()))
def rep(name, v):
    v = np.array(v); print('%-18s n=%3d  geomean pick/best %.3f | within 1.25x %.0f%% | >2x %.1f%% | worst x%.1f' % (name, len(v), math.exp(np.mean(np.log(v))), 100 * np.mean(v <= 1.25), 100 * np.mean(v > 2), v.max()))
print('small = dflops <= %g, table %s' % (SMALL, TABLE))
rep('ForeSum (B3)', fsr)
for n in models: rep(n, res[n])
