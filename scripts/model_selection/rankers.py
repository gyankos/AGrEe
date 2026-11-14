"""Rankers on the LARGE held-out cases (dflops > LO), case-level features only (what a decision-time student can see), per-route models, pick = best score among the routes measured on the case.
  forest      : per-route RandomForestRegressor on log(time)                       (reference; too slow for ~114 routes at decision time)
  ridge+hinge : per-route ridge on log(time), standardised log features + hinge basis (piecewise-linear)
  SVM (hinge) : per-route linear SVM (hinge loss, L2 = the ReHLine objective) on "within 1.25x of the case's best", same expanded features
Score = table time of the pick / best.  ForeSum (2x32 MLP student) on the same cases for reference."""
import sys, math, collections, warnings
import numpy as np, pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.svm import LinearSVC
warnings.filterwarnings('ignore')
LO = float(sys.argv[1]) if len(sys.argv) > 1 else 1e6
TRAIN_MIN = float(sys.argv[2]) if len(sys.argv) > 2 else 0.0   # train only on cases with dflops >= this
t = pd.read_csv('table_thin_v3.csv', low_memory=False)
t = t[(t.status == 'ok') & (~t.case.str.startswith('cover.')) & (~t.case.str.contains(':bwd')) & (~t.route.str.contains('stream'))]
t = t[(t.want == 'dense') | ((t.want == 'any') & (t['r.native'] == 1))]
t = t.sort_values('ms').drop_duplicates(['case', 'route']).reset_index(drop=True)
drop = {'case', 'group', 'route', 'alg.id', 'want', 'ms', 'est_ms', 'err', 'status', 'bind_ms', 'conv_ms', 'out_conv_est_ms', 'out_conv_ms', 'q.id', 'r.family', 'r.auto', 'case.ndv_dense'}
num = [c for c in t.columns if c not in drop and not c.endswith('.real') and t[c].dtype != object]
const = t.groupby('case')[num].nunique(dropna=False).max(); num = [c for c in num if const[c] <= 1 and t[c].nunique() > 1]
F = t[num].fillna(0).to_numpy(float)
LOGC = [i for i, c in enumerate(num) if F[:, i].min() >= 0 and F[:, i].max() > 50]       # magnitudes -> log10(1+x)
for i in LOGC: F[:, i] = np.log10(1 + F[:, i])
mu, sd = F.mean(0), F.std(0) + 1e-9; Z = (F - mu) / sd
KEY = [num.index(c) for c in ('dflops', 'out_cells', 'nnz', 'anumel', 'work') if c in num]
H = np.column_stack([np.maximum(0, Z[:, i] - k) for i in KEY for k in (-1.0, 0.0, 1.0)])     # hinge basis on the main magnitudes
ZH = np.column_stack([Z, H])
y = np.log(t.ms.to_numpy(float)); best = t.groupby('case').ms.transform('min').to_numpy(float); lab = (t.ms.to_numpy(float) <= 1.25 * best).astype(int)
dfl = t.groupby('case').dflops.first()
def cases(p): return set(pd.read_csv(p).case)
fs = {}
for s in (7, 8, 9):
    d = pd.read_csv(f'abl1c_B3/ab_studentok_class_{s}.csv')
    for _, r in d.iterrows(): fs[(s, r['case'])] = r['table_pick_ms']
res = collections.defaultdict(list); fsr = []; mean_lab = {}
for S in (7, 8, 9):
    tr = cases(f'splitsB/abl_train_{S}.csv'); te = cases(f'splitsB/abl_test_{S}.csv')
    mtr = (t.case.isin(tr) & (t.dflops >= TRAIN_MIN)).to_numpy()
    preds = {k: np.full(len(t), np.nan) for k in ('forest', 'ridge+hinge', 'SVM (hinge)')}
    for r, g in t.groupby('route'):
        i = g.index.to_numpy(); itr = i[mtr[i]]; ite = i[~t.case.isin(tr).to_numpy()[i]]
        if len(itr) < 8 or len(ite) == 0: continue
        preds['forest'][ite] = -RandomForestRegressor(60, min_samples_leaf=2, random_state=0, n_jobs=1).fit(F[itr], y[itr]).predict(F[ite])
        preds['ridge+hinge'][ite] = -Ridge(alpha=3.0).fit(ZH[itr], y[itr]).predict(ZH[ite])
        if lab[itr].min() == lab[itr].max(): preds['SVM (hinge)'][ite] = 10.0 * lab[itr][0] - 5
        else: preds['SVM (hinge)'][ite] = LinearSVC(C=0.1, loss='hinge', max_iter=50000).fit(ZH[itr], lab[itr]).decision_function(ZH[ite])
    for c, g in t[t.case.isin(te)].groupby('case'):
        if dfl[c] <= LO: continue
        ix = g.index.to_numpy()
        for k, p in preds.items():
            q = p[ix]
            if np.all(np.isnan(q)): continue
            res[k].append(t.ms[ix[np.nanargmax(q)]] / g.ms.min())
        if (S, c) in fs and fs[(S, c)] > 0: fsr.append(fs[(S, c)] / g.ms.min())
def rep(n, v):
    v = np.array(v); print('%-14s n=%3d  geomean pick/best %.3f | >1.5x best %4.1f%% | >2x best %4.1f%% | worst x%.1f' % (n, len(v), math.exp(np.mean(np.log(v))), 100 * np.mean(v > 1.5), 100 * np.mean(v > 2), v.max()))
print('large = dflops > %g, train on dflops >= %g, %d case-level features (+%d hinge terms)' % (LO, TRAIN_MIN, len(num), H.shape[1]))
rep('ForeSum (MLP)', fsr)
for k in ('forest', 'ridge+hinge', 'SVM (hinge)'): rep(k, res[k])
