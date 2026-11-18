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
import sys; from logds.AGREE.models.expert_stack.rankers.ReHLine import rlpy; import scipy.sparse as sp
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

routes = sorted(t.route.unique()); ridx = {r: i for i, r in enumerate(routes)}; D = ZH.shape[1] + 1
Phi = np.column_stack([ZH, np.ones(len(t))])
case_rows = t.groupby('case').indices
def pick_metric(scorefn, cs):
    v = []
    for c in cs:
        ix = case_rows[c]; sc = scorefn(ix)
        if sc is None or np.all(np.isnan(sc)): continue
        v.append(t.ms[ix[np.nanargmax(sc)]] / t.ms[ix].min())
    return np.array(v)
MONO = [i for i in KEY] + [Z.shape[1] + j for j in range(H.shape[1])]   # size features and their hinge terms: time must not decrease with them
def fit_huber(trc, hp):
    C, kappa, mono = hp; B = {}
    msk = t.case.isin(trc).to_numpy()
    if mono:
        A = np.zeros((len(MONO), D)); A[np.arange(len(MONO)), MONO] = 1.0; bb = np.zeros(len(MONO))   # beta_k >= 0
    else: A = bb = None
    for r, g in t.groupby('route'):
        i = g.index.to_numpy(); i = i[msk[i]]
        if len(i) < 8: continue
        B[r] = rlpy.huber(Phi[i], y[i], C=C, kappa=kappa, A=A, b=bb, maxit=2000, tol=1e-3)[0]
    return lambda ix: np.array([-(Phi[j] @ B[t.route[j]]) if t.route[j] in B else np.nan for j in ix])
def fit_pair(trc, C, margin=1.1):
    rows, cols, vals, w = [], [], [], []; n = 0
    for c in trc:
        if c not in case_rows: continue
        ix = case_rows[c]; tm = t.ms.to_numpy()[ix]; b = ix[np.argmin(tm)]
        for j, tj in zip(ix, tm):
            if j == b or tj <= margin * t.ms[b]: continue
            for k in range(D):
                rows += [n, n]; cols += [ridx[t.route[b]] * D + k, ridx[t.route[j]] * D + k]; vals += [Phi[b][k], -Phi[b][k]]   # x_b - x_j, same case features
            w.append(min(math.log(tj / t.ms[b]), 3.0)); n += 1
    X = sp.coo_matrix((vals, (rows, cols)), shape=(n, len(routes) * D)); w = np.array(w)
    beta, it = rlpy.fit(X, (-C * w)[None, :], (C * w)[None, :], np.zeros((0, n)), np.zeros((0, n)), np.zeros((0, n)), maxit=300, tol=1e-3)
    Bm = beta.reshape(len(routes), D)
    return lambda ix: np.array([Phi[j] @ Bm[ridx[t.route[j]]] for j in ix])
def choose_C(fitfn, trc, Cs):
    rng = np.random.default_rng(1); trc = sorted(trc); val = set(rng.choice(trc, size=max(5, len(trc) // 5), replace=False)); sub = [c for c in trc if c not in val]
    best = None
    for C in Cs:
        v = pick_metric(fitfn(sub, C), val); g = math.exp(np.mean(np.log(v))) if len(v) else 9
        if best is None or g < best[0]: best = (g, C)
    return best[1]
out = collections.defaultdict(list); fsr = []; chosen = collections.defaultdict(list)
for S in (7, 8, 9):
    tr = cases(f'splitsB/abl_train_{S}.csv'); te = [c for c in cases(f'splitsB/abl_test_{S}.csv') if c in case_rows and dfl[c] > LO]
    trc = [c for c in tr if c in case_rows]
    for name, fn, Cs in (('ReHLine Huber tuned (C, kappa, monotone)', fit_huber, [(C, k, m) for C in (0.1, 1.0, 10.0) for k in (0.2, 1.0, 3.0) for m in (0, 1)]),):
        C = choose_C(fn, trc, Cs); chosen[name].append(C)
        v = pick_metric(fn(trc, C), te); out[name] += list(v)
    for c in te:
        if (S, c) in fs and fs[(S, c)] > 0: fsr.append(fs[(S, c)] / t.ms[case_rows[c]].min())
def rep(n, v):
    v = np.array(v); print('%-26s n=%3d  geomean pick/best %.3f | >1.5x best %4.1f%% | >2x best %4.1f%% | worst x%.1f' % (n, len(v), math.exp(np.mean(np.log(v))), 100 * np.mean(v > 1.5), 100 * np.mean(v > 2), v.max()))
print('large = dflops > %g; %d routes, %d features; C chosen on an inner validation split: %s' % (LO, len(routes), D, dict(chosen)))
rep('ForeSum (MLP)', fsr)
for k, v in out.items(): rep(k, v)
