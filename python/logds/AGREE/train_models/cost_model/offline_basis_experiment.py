#!/usr/bin/env python3
"""usage: LOGDS_TABLES=<dir> python run.py <outdir> [A,B,C]   (A shipped split, B size extrapolation, C leave-one-family-out)
Offline experiment: does a hardware-grounded basis (T_base) + orientation features + a residual model predict route times better, especially on unseen structures?

Labels are MEASURED times (ms, median over repetitions); inputs are STRUCTURAL features only (the label-derived columns flops / est_ms / err / conv_ms / bind_ms are never used).
Variants (all pick the route with the lowest predicted time per query):
  V0   HistGBM on log(ms), the shipped student's feature list (+ route descriptors)              <- reference ("current information")
  V0s  V0 + the per-operand layout features q.s/z/nc/cl/ct/in/ord (in the table, not in the shipped feature lists)
  V1   V0s + hardware features (latency curve at the working set, llc spill/utilisation) + log basis terms
  V1m  V1 with monotone constraints on the work/size features
  V3   V1 + log(T_hat) as feature, target log(ms / T_hat): T_hat = per-route NNLS fit of ms on the basis (compute, gathers x latency(W), stream bytes, fixed)
  V4   linear-leaf model tree on the V3 residual (regime = tree leaf, inside a leaf a ridge over smooth basis terms)
Splits: A shipped held-out base cases | B size extrapolation (train small, test large) | C leave-one-structure-family-out.
"""
import json, sys, time
import numpy as np, pandas as pd
from scipy.optimize import nnls
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.tree import DecisionTreeRegressor
from sklearn.linear_model import Ridge

import os
S = os.environ.get('LOGDS_TABLES', 'tables') .rstrip('/') + '/'                      # directory with full_9.csv, abl_train_9.csv, abl_test_9.csv (the measured route tables)
CONF = os.environ.get('LOGDS_MACHINE', os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', '..', '..', '..', 'config', 'machine.conf'))   # machine.conf with lat_ns_<k>, llc_eff_cells, l3_knee/sat
OUT = (sys.argv[1] if len(sys.argv) > 1 else 'offline_out').rstrip('/') + '/'; os.makedirs(OUT, exist_ok=True)

STUDENT = ('nnz nA nB cA cB out_cells out_far dflops anumel bwd nsp nde opat q.nops q.nlabels q.ncontr q.out_rank q.nbatch q.nrep k.real nsh.real tcells.real red.real ws_cells.real '
           'pat_nnz pat_work.real live.real liveN.real rowsNZ.real P4.real H2.real dense_out').split()
ROUTE_DESC = ['r.family', 'r.native', 'r.parallel', 'r.pattern', 'r.phase', 'r.auto']
OPERAND = [f'q.{n}{k}' for k in range(3) for n in ('s', 'z', 'nc', 'cl', 'ct', 'in', 'ord')] + ['q.c2', 'q.big']


def machine():
    p = {}
    for l in open(CONF):
        t = l.split('#')[0].split()
        if len(t) == 3 and t[0] == 'param': p[t[1]] = float(t[2])
    ks = [k for k in range(12, 27) if f'lat_ns_{k}' in p]
    return p, np.array(ks, float), np.log(np.array([p[f'lat_ns_{k}'] for k in ks]))


HW, LK, LL = machine()
LANES = HW.get('simd_f32_lanes', 16.0)
def lat(bytes_): return np.exp(np.interp(np.log2(np.maximum(bytes_, 1.0)), LK, LL))
def spill(bytes_):
    k, s = HW['l3_knee_bytes'], HW['l3_sat_bytes']
    return np.clip((np.log2(np.maximum(bytes_, 1.0)) - np.log2(k)) / (np.log2(s) - np.log2(k)), 0, 1)


def load():
    hdr = pd.read_csv(S + 'full_9.csv', nrows=0).columns
    need = ['case', 'group', 'route', 'ms', 'dflops', 'nnzN', 'anumel', 'out_cells', 'nA', 'nB', 'pat_work.real', 'liveN.real', 'rowsNZ.real'] + STUDENT + ROUTE_DESC + OPERAND
    cols = list(dict.fromkeys(c for c in need if c in hdr)); miss = [c for c in need if c not in hdr]
    if miss: print('missing columns (dropped):', miss)
    d = pd.read_csv(S + 'full_9.csv', usecols=cols, low_memory=False)
    d = d.groupby(['case', 'route'], sort=False).median(numeric_only=True).reset_index().merge(d.groupby('case', sort=False)['group'].first().reset_index(), on='case')   # one row per (case, route): median time
    d['fam'] = d.case.str.split('_').str[0]
    d['base'] = d.case.str.split(':').str[0].str.split('@').str[0]
    return d, [c for c in STUDENT if c in d.columns], [c for c in ROUTE_DESC if c in d.columns], [c for c in OPERAND if c in d.columns]


def basis(d):
    """Hardware-grounded terms (all >= 0, units: flops-per-lane, gathers x ns, bytes). W = working-set bytes of the sparse / dense representation."""
    g = lambda c: d[c].to_numpy(float) if c in d.columns else np.zeros(len(d))
    Wsp = 4.0 * (g('nA') + g('nB') + g('out_cells')); Wd = 4.0 * (g('anumel') + g('out_cells'))
    Ls, Ld = lat(Wsp), lat(Wd)
    B = {'dense_flops_lane': g('dflops') / LANES, 'nnzN': g('nnzN'), 'pat_work': g('pat_work.real'), 'liveN': g('liveN.real'), 'rowsNZ': g('rowsNZ.real'),
         'gath_nnzN': g('nnzN') * Ls, 'gath_liveN': g('liveN.real') * Ls, 'gath_pat': g('pat_work.real') * Ls, 'dense_stream_lat': g('dflops') / LANES * 0 + (g('anumel') / 16.0) * Ld,
         'bytes_a': 4 * g('anumel'), 'bytes_out': 4 * g('out_cells'), 'bytes_sp': 4 * (g('nA') + g('nB')), 'one': np.ones(len(d))}
    return B, dict(Wsp=Wsp, Wd=Wd, Ls=Ls, Ld=Ld)


class RouteBasisFit:
    """T_hat = per-route non-negative least-squares fit of ms on the basis, weighted by 1/ms (relative error); routes with few rows share their structural family's fit."""
    def fit(self, d, B):
        names = list(B); self.names = names; Phi = np.column_stack([B[n] for n in names]); self.scale = np.maximum(np.percentile(np.abs(Phi), 90, axis=0), 1e-9)
        Phi = Phi / self.scale; ms = d.ms.to_numpy(float); self.w = {}; fam = d['r.family'].to_numpy() if 'r.family' in d.columns else np.zeros(len(d)); r = d.route.to_numpy()
        for route in np.unique(r):
            m = r == route
            if m.sum() < 25: m = fam == fam[r == route][0]
            A = Phi[m] / ms[m, None]; w, _ = nnls(A, np.ones(m.sum()), maxiter=5000); self.w[route] = w
        self.w_default = np.median(np.vstack(list(self.w.values())), axis=0); return self
    def predict(self, d, B):
        Phi = np.column_stack([B[n] for n in self.names]) / self.scale; W = np.vstack([self.w.get(x, self.w_default) for x in d.route.to_numpy()])
        return np.maximum((Phi * W).sum(1), 1e-4)


class RouteLogFit:
    """T_hat as a per-route POWER LAW: log ms = b0 + sum_j b_j log(1 + phi_j) (ridge); a straight line in log-log space extrapolates smoothly beyond the training sizes. Few-row routes share their family's fit."""
    def __init__(self, alpha=1.0): self.alpha = alpha
    def _Z(self, B): return np.log1p(np.column_stack([B[n] for n in self.names if n != 'one']))
    def fit(self, d, B):
        self.names = list(B); Z = self._Z(B); self.mu, self.sd = Z.mean(0), Z.std(0) + 1e-9; Z = (Z - self.mu) / self.sd; y = np.log(d.ms.to_numpy(float)); r = d.route.to_numpy()
        fam = d['r.family'].to_numpy() if 'r.family' in d.columns else np.zeros(len(d)); self.m = {}
        self.glob = Ridge(alpha=self.alpha).fit(Z, y)
        for route in np.unique(r):
            k = r == route
            if k.sum() < 40: k = fam == fam[r == route][0]
            self.m[route] = Ridge(alpha=self.alpha).fit(Z[k], y[k]) if k.sum() >= 40 else self.glob
        return self
    def predict(self, d, B):
        Z = (self._Z(B) - self.mu) / self.sd; out = np.empty(len(d)); r = d.route.to_numpy()
        for route in np.unique(r):
            k = r == route; out[k] = self.m.get(route, self.glob).predict(Z[k])
        return np.exp(out)


def monotone(cols, up):
    return [1 if c in up else 0 for c in cols]


def feature_matrix(d, kind, stud, desc, opr, B=None, H=None, that=None):
    X = {}
    for c in stud + desc: X[c] = np.log1p(np.maximum(d[c].to_numpy(float), 0)) if c in stud else d[c].to_numpy(float)
    if kind in ('V0s', 'V1', 'V1m', 'V3', 'V3L', 'V4', 'V5'):
        for c in opr: X[c] = np.log1p(np.maximum(d[c].to_numpy(float), 0)) if (c.startswith(('q.z', 'q.in')) or c == 'q.c2') else d[c].to_numpy(float)   # sizes in log, counts / flags raw
        for k in range(3):   # orientation: is the operand's innermost axis a contracted one, and how long is that contiguous contracted run
            ct, inn = d[f'q.ct{k}'].to_numpy(float), d[f'q.in{k}'].to_numpy(float)
            X[f'inner_contracted{k}'] = (ct > 0).astype(float); X[f'inner_run{k}'] = np.log1p(np.where(ct > 0, inn, 0))
    if kind in ('V1', 'V1m', 'V3', 'V3L', 'V4', 'V5'):
        for n, v in B.items(): X['b.' + n] = np.log1p(v)
        X['hw.lat_sp'] = np.log(H['Ls']); X['hw.lat_d'] = np.log(H['Ld']); X['hw.spill_sp'] = spill(H['Wsp']); X['hw.spill_d'] = spill(H['Wd'])
        X['hw.util_sp'] = np.log(H['Wsp'] / (4.0 * HW['llc_eff_cells'])); X['hw.util_d'] = np.log(H['Wd'] / (4.0 * HW['llc_eff_cells']))
    if kind in ('V3', 'V3L', 'V4', 'V5'): X['log_that'] = np.log(that)
    X['route_code'] = d['route_code'].to_numpy(float)
    X = pd.DataFrame(X)
    if kind == 'V5':   # bounded / relative features only: no absolute size reaches the residual model, so far outside the training sizes it can only return a bounded correction of the power-law base
        keep = [c for c in X.columns if c.startswith(('hw.spill', 'inner_', 'q.s', 'q.ord', 'q.cl', 'q.ct', 'q.nc', 'q.nops', 'q.nlabels', 'q.ncontr', 'q.out_rank', 'q.nbatch', 'q.nrep', 'r.')) or c in ('route_code', 'bwd', 'nsp', 'nde', 'opat', 'dense_out', 'k.real')]
        X = X[keep].assign(dens_nnz=np.log1p(d['nnz'].to_numpy(float)) - np.log1p(d['anumel'].to_numpy(float)), dens_out=np.log1p(d['out_cells'].to_numpy(float)) - np.log1p(d['anumel'].to_numpy(float)))
    return X


def hgb(cols, mono=None, seed=0):
    cat = [c == 'route_code' for c in cols]
    return HistGradientBoostingRegressor(max_iter=300, learning_rate=0.08, max_leaf_nodes=48, min_samples_leaf=20, l2_regularization=1.0, categorical_features=cat, monotonic_cst=mono, random_state=seed)


class LeafLinear:
    """Linear model tree: the tree on the structural features picks the regime (leaf); inside a leaf a ridge over a few smooth basis terms."""
    def __init__(self, lin_cols, leaves=48, min_leaf=60, alpha=3.0): self.lin, self.leaves, self.min_leaf, self.alpha = lin_cols, leaves, min_leaf, alpha
    def fit(self, X, y):
        self.tree = DecisionTreeRegressor(max_leaf_nodes=self.leaves, min_samples_leaf=self.min_leaf, random_state=0).fit(X.drop(columns=self.lin, errors='ignore'), y)
        lid = self.tree.apply(X.drop(columns=self.lin, errors='ignore')); L = X[self.lin].to_numpy(float); self.mu, self.sd = L.mean(0), L.std(0) + 1e-9; Z = (L - self.mu) / self.sd; self.m = {}
        for l in np.unique(lid):
            k = lid == l; self.m[l] = Ridge(alpha=self.alpha).fit(Z[k], y[k]) if k.sum() >= 3 * len(self.lin) else None; self.m[l] = self.m[l] or float(y[k].mean())
        return self
    def predict(self, X):
        lid = self.tree.apply(X.drop(columns=self.lin, errors='ignore')); Z = (X[self.lin].to_numpy(float) - self.mu) / self.sd; out = np.empty(len(X))
        for l in np.unique(lid):
            k = lid == l; m = self.m[l]; out[k] = m if isinstance(m, float) else m.predict(Z[k])
        return out


def run_variant(kind, tr, te, stud, desc, opr):
    t0 = time.time(); Btr, Htr = basis(tr); Bte, Hte = basis(te); that_tr = that_te = None
    if kind in ('V3',):
        rb = RouteBasisFit().fit(tr, Btr); that_tr, that_te = rb.predict(tr, Btr), rb.predict(te, Bte)
    if kind in ('V3L', 'V4', 'V5', 'V6'):
        rb = RouteLogFit().fit(tr, Btr); that_tr, that_te = rb.predict(tr, Btr), rb.predict(te, Bte)
    if kind == 'V6': return np.log(that_te), time.time() - t0   # the power-law base alone (no residual model)
    Xtr = feature_matrix(tr, kind, stud, desc, opr, Btr, Htr, that_tr); Xte = feature_matrix(te, kind, stud, desc, opr, Bte, Hte, that_te)
    ytr = np.log(tr.ms.to_numpy(float)) - (np.log(that_tr) if that_tr is not None else 0)
    if kind == 'V4':
        lin = ['log_that', 'hw.lat_sp', 'hw.spill_sp', 'hw.util_sp', 'b.dense_flops_lane', 'b.nnzN', 'b.bytes_a']
        m = LeafLinear(lin, leaves=200, min_leaf=40, alpha=30.0).fit(Xtr, ytr); p = np.clip(m.predict(Xte), ytr.min() - 0.5, ytr.max() + 0.5)
    else:
        mono = None
        if kind == 'V1m': up = {'b.dense_flops_lane', 'b.nnzN', 'b.pat_work', 'b.liveN', 'b.rowsNZ', 'b.bytes_a', 'b.bytes_out', 'b.bytes_sp', 'dflops', 'nnz', 'anumel', 'out_cells', 'pat_work.real', 'liveN.real'}; mono = monotone(list(Xtr.columns), up)
        m = hgb(list(Xtr.columns), mono).fit(Xtr, ytr); p = m.predict(Xte)
    pred = p + (np.log(that_te) if that_te is not None else 0)
    return pred, time.time() - t0


def score(te, pred):
    te = te.assign(pred=pred); rows = []; err = np.abs(te.pred - np.log(te.ms)).mean(); det = []
    for c, g in te.groupby('case', sort=False):
        pick = g.loc[g.pred.idxmin()]; bi = g.ms.idxmin(); best = g.ms.min(); rows.append((pick.ms / best, pick.ms, best)); det.append((c, g['base'].iloc[0], pick.route, g.loc[bi, 'route'], pick.ms / best, pick.ms, best, g.dflops.iloc[0]))
    r = np.array(rows); score.detail = pd.DataFrame(det, columns=['case', 'base', 'picked', 'best_route', 'ratio', 'picked_ms', 'best_ms', 'dflops']); return dict(queries=len(r), median=float(np.median(r[:, 0])), geomean=float(np.exp(np.log(r[:, 0]).mean())), ratio=float(np.mean(r[:, 0])), best=float(np.mean(r[:, 0] <= 1.0001)), within5=float(np.mean(r[:, 0] <= 1.05)), within2x=float(np.mean(r[:, 0] <= 2.0)),
                                    worst=float(r[:, 0].max()), ran=float(r[:, 1].sum()), oracle=float(r[:, 2].sum()), mae_log=float(err))


def main():
    d, stud, desc, opr = load(); d['route_code'] = pd.Categorical(d.route).codes
    tr_cases = set(pd.read_csv(S + 'abl_train_9.csv', usecols=['case']).case); te_cases = set(pd.read_csv(S + 'abl_test_9.csv', usecols=['case']).case)
    print(f'{len(d)} (case, route) rows, {d.case.nunique()} cases, {d.route.nunique()} routes; train {len(tr_cases)} / test {len(te_cases)} cases (shipped split); machine: lanes {LANES:.0f}, L3 window {HW["l3_knee_bytes"]/1e6:.1f}-{HW["l3_sat_bytes"]/1e6:.1f} MB', flush=True)
    kinds = ['V0', 'V0s', 'V1', 'V1m', 'V3', 'V6', 'V3L', 'V4', 'V5']; res = []
    splits = {'A_shipped': (d[d.case.isin(tr_cases)], d[d.case.isin(te_cases)])}
    cs = d.groupby('case').dflops.first(); q = cs.quantile(0.6); small = set(cs[cs <= q].index)
    splits['B_extrap'] = (d[d.case.isin(small)], d[~d.case.isin(small)])
    for fam, g in d.groupby('fam'):
        if g.case.nunique() >= 25 and g.case.nunique() <= 0.5 * d.case.nunique(): splits[f'C_out_{fam}'] = (d[d.fam != fam], g)
    only = sys.argv[2].split(',') if len(sys.argv) > 2 else None
    for name, (tr, te) in splits.items():
        if only and not any(name.startswith(o) for o in only): continue
        for kind in kinds:
            try: pred, sec = run_variant(kind, tr, te, stud, desc, opr)
            except Exception as e: print(name, kind, 'FAILED', repr(e)[:200]); continue
            s = score(te, pred); score.detail.to_csv(OUT + f'picks_{name}_{kind}.csv', index=False); s.update(split=name, variant=kind, train_rows=len(tr), sec=round(sec, 1)); res.append(s)
            print(f"{name:16s} {kind:4s} q={s['queries']:4d} ratio x{s['ratio']:.3f} med x{s['median']:.3f} geo x{s['geomean']:.3f} best {100*s['best']:5.1f}% within5 {100*s['within5']:5.1f}% <2x {100*s['within2x']:5.1f}% worst x{s['worst']:.1f} ran {s['ran']:.0f}/{s['oracle']:.0f} maelog {s['mae_log']:.3f} ({sec:.0f}s)", flush=True)
    pd.DataFrame(res).to_csv(OUT + 'results.csv', index=False)


if __name__ == '__main__': main()
