"""Oracle test: do the TRUE sparse-work quantities (the *.real columns: measured after the run) shrink the pick tail of a per-route time model on the LARGE held-out cases?
Per route a forest regresses log(time) on the row features; pick = argmin over the routes measured on the case.  Features: EST = decision-time columns (the plain ones), REAL = the same columns with .real substituted."""
import sys, math, collections
import numpy as np, pandas as pd
from sklearn.ensemble import RandomForestRegressor
LO = float(sys.argv[1]) if len(sys.argv) > 1 else 1e6
t = pd.read_csv('table_thin_v3.csv', low_memory=False)
t = t[(t.status == 'ok') & (~t.case.str.startswith('cover.')) & (~t.case.str.contains(':bwd')) & (~t.route.str.contains('stream'))]
t = t[(t.want == 'dense') | ((t.want == 'any') & (t['r.native'] == 1))]
t = t.sort_values('ms').drop_duplicates(['case', 'route'])
drop = {'case', 'group', 'route', 'alg.id', 'want', 'ms', 'est_ms', 'err', 'status', 'bind_ms', 'conv_ms', 'out_conv_est_ms', 'out_conv_ms', 'q.id', 'r.family', 'r.auto', 'case.ndv_dense'}
num = [c for c in t.columns if c not in drop and not c.endswith('.real') and t[c].dtype != object]
real = {c: (c + '.real' if (c + '.real') in t.columns else c) for c in num}
Xe = t[num].fillna(-1).to_numpy(float); Xr = np.column_stack([t[real[c]].fillna(-1).to_numpy(float) for c in num])
t = t.reset_index(drop=True); y = np.log(t.ms.to_numpy(float))
def cases(p): return set(pd.read_csv(p).case)
dfl = t.groupby('case').dflops.first()
nreal = sum(real[c] != c for c in num)
print('features: %d plain, %d with a .real twin; large = dflops > %g' % (len(num), nreal, LO))
for name, X in (('EST (decision-time)', Xe), ('REAL (oracle)', Xr)):
    ratios = []
    for S in (7, 8, 9):
        tr = cases(f'splitsB/abl_train_{S}.csv'); te = cases(f'splitsB/abl_test_{S}.csv')
        mtr = t.case.isin(tr).to_numpy(); pred = np.full(len(t), np.nan)
        for r, g in t.groupby('route'):
            i = g.index.to_numpy(); itr = i[mtr[i]]
            if len(itr) < 8: continue
            m = RandomForestRegressor(60, min_samples_leaf=2, random_state=0, n_jobs=1).fit(X[itr], y[itr]); ite = i[~mtr[i]]
            if len(ite): pred[ite] = m.predict(X[ite])
        for c, g in t[t.case.isin(te)].groupby('case'):
            if dfl[c] <= LO: continue
            p = pred[g.index.to_numpy()]
            if np.all(np.isnan(p)): continue
            k = g.index.to_numpy()[np.nanargmin(p)]
            ratios.append(t.ms[k] / g.ms.min())
    v = np.array(ratios)
    print('%-22s n=%3d  geomean pick/best %.3f | >1.5x best %4.1f%% | >2x best %4.1f%% | worst x%.1f' % (name, len(v), math.exp(np.mean(np.log(v))), 100 * np.mean(v > 1.5), 100 * np.mean(v > 2), v.max()))
