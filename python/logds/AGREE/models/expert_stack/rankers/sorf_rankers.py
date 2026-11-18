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

DPAD = 32
Zc = np.clip(Z[:, :min(Z.shape[1], DPAD)], -4, 4); Zp = np.zeros((len(t), DPAD)); Zp[:, :Zc.shape[1]] = Zc
def fwht(a):   # orthonormal Walsh-Hadamard along the last axis (length 2^k)
    n = a.shape[-1]; h = 1; a = a.copy()
    while h < n:
        a = a.reshape(a.shape[:-1] + (n // (2 * h), 2, h)); x, y = a[..., 0, :].copy(), a[..., 1, :].copy(); a[..., 0, :] = x + y; a[..., 1, :] = x - y; a = a.reshape(a.shape[:-3] + (n,)); h *= 2
    return a / math.sqrt(n)
def sorf_features(X, sigma, D, seed):
    rng = np.random.default_rng(seed); d = X.shape[1]; nb = D // d; out = []
    for b in range(nb):
        d1, d2, d3 = (rng.choice([-1.0, 1.0], size=d) for _ in range(3)); bias = rng.uniform(0, 2 * math.pi, size=d)
        p = fwht(fwht(fwht(X * d1) * d2) * d3) * math.sqrt(d) / sigma           # sqrt(d) H D3 H D2 H D1 x / sigma
        out.append(np.cos(p + bias))
    return np.hstack(out) * math.sqrt(2.0 / D)
def make_phi(sigma, D, seed, linear):
    R = sorf_features(Zp, sigma, D, seed); cols = [R, np.ones((len(t), 1))]
    if linear: cols.insert(1, ZH)
    return np.hstack(cols)
def run_split(Phi_, trc, te, C, kappa=1.0):
    B = {}; msk = t.case.isin(trc).to_numpy()
    for r, g in t.groupby('route'):
        i = g.index.to_numpy(); i = i[msk[i]]
        if len(i) < 8: continue
        B[r] = rlpy.huber(Phi_[i], y[i], C=C, kappa=kappa, maxit=1500, tol=1e-3)[0]
    v = []
    for c in te:
        ix = case_rows[c]; sc = np.array([-(Phi_[j] @ B[t.route[j]]) if t.route[j] in B else np.nan for j in ix])
        if np.all(np.isnan(sc)): continue
        v.append(t.ms[ix[np.nanargmax(sc)]] / t.ms[ix].min())
    return v
case_rows = t.groupby('case').indices
splits = []
for S in (7, 8, 9):
    tr = [c for c in cases(f'splitsB/abl_train_{S}.csv') if c in case_rows]; te = [c for c in cases(f'splitsB/abl_test_{S}.csv') if c in case_rows and dfl[c] > LO]; splits.append((S, tr, te))
def rep(n, v):
    v = np.array(v); print('%-44s n=%3d  geomean %.3f | >1.5x %4.1f%% | >2x %4.1f%% | worst x%.1f' % (n, len(v), math.exp(np.mean(np.log(v))), 100 * np.mean(v > 1.5), 100 * np.mean(v > 2), v.max()), flush=True)
fsr = []
for S, tr, te in splits:
    for c in te:
        if (S, c) in fs and fs[(S, c)] > 0: fsr.append(fs[(S, c)] / t.ms[case_rows[c]].min())
rep('ForeSum (MLP)', fsr)
Phi0 = np.column_stack([ZH, np.ones(len(t))]); rep('ReHLine Huber, linear+hinge basis (C=1)', sum((run_split(Phi0, tr, te, 1.0) for S, tr, te in splits), []))
for sigma in (3.0, 6.0, 12.0):
    for D, linear in ((128, False), (128, True)):
        vs = []
        for seed in (0, 1, 2):   # three random draws of the structured projection
            Phi_ = make_phi(sigma, D, seed, linear); vs.append(sum((run_split(Phi_, tr, te, 10.0) for S, tr, te in splits), []))
        allv = np.array(vs); g = [math.exp(np.mean(np.log(v))) for v in vs]
        print('SORF sigma=%-4g D=%d %-12s over 3 draws: geomean %.3f (min %.3f max %.3f) | >1.5x %4.1f%% | >2x %4.1f%% | worst x%.1f' % (sigma, D, 'RFF+linear' if linear else 'RFF only', np.mean(g), min(g), max(g), 100 * np.mean(allv > 1.5), 100 * np.mean(allv > 2), allv.max()), flush=True)
