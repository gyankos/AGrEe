"""Ablation LADDER on identical splits: every rung must beat the previous one on held-out tail-aware metrics to be kept (P50, P95, P99, CVaR95, within-5%, failing picks).
Rungs: F (per-route forests + validity classifier = the CART experts) | N0..N5 (single network, then censoring, ranking, ensemble, cliff gate, OOF calibration) | AVG (mean of F and the best network in log space) | STUDENT (stacking over F and N with
per-action shrinkage w = n / (n + kappa) and the disagreement |ln F - ln N| as an epistemic signal gated by a MINED threshold).
Usage (repo root): python -m logds.AGREE.experiments.exp1bc.reports.ladder --mock [--seeds 2] [--groups 300]"""
import argparse, json, os, sys
from dataclasses import replace
import numpy as np
from logds.AGREE.models.expert_stack.teacher import meta as M
from logds.AGREE.models.expert_stack.teacher.meta import OK, FAIL, TIMEOUT
from logds.AGREE.models.expert_stack.teacher.defaults import load_defaults


def forest_fp(obs, Xte, est_te):
    from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
    n, K = len(Xte), obs.K; X = np.full((n, K), np.nan); p = np.ones((n, K)); ok = obs.status == OK
    for k in range(K):
        s = ok & (obs.a == k)
        if s.sum() >= 5: X[:, k] = np.exp(RandomForestRegressor(n_estimators=30, min_samples_leaf=3, max_features=0.6, n_jobs=1, random_state=0).fit(obs.Xg[obs.g[s]], np.log(obs.t[s])).predict(Xte))
        a = obs.a == k; v = (obs.status[a] != FAIL)
        if a.sum() >= 10 and 0 < v.mean() < 1: p[:, k] = RandomForestClassifier(n_estimators=30, min_samples_leaf=5, class_weight='balanced', n_jobs=1, random_state=0).fit(obs.Xg[obs.g[a]], v).predict_proba(Xte)[:, list(RandomForestClassifier(n_estimators=1).fit(np.zeros((2, 1)), [0, 1]).classes_).index(1) if False else -1]
    X = np.where(np.isfinite(X), X, 1e12); return X, p, {}


def net_fp(cfg):
    def fp(obs, Xte, est_te):
        m = M.MetaTeacher(cfg).fit(obs); r = m.predict_all(Xte, est_te); return r['X'], r['p'], r
    return fp


def oof(fp, obs, folds=5, seed=0):
    """out-of-fold (G,K) predictions: each query is predicted by a model that never saw it"""
    G = obs.Xg.shape[0]; perm = np.random.default_rng(seed).permutation(G); X = np.zeros((G, obs.K)); P = np.zeros((G, obs.K)); E = {}
    for te in np.array_split(perm, folds):
        tr = np.setdiff1d(perm, te); sub = obs.subset(tr); x, p, ex = fp(sub, obs.Xg[te], obs.est_filled()[te]); X[te] = x; P[te] = p
        for k, v in ex.items():
            if isinstance(v, np.ndarray) and v.ndim == 2 and v.shape[0] == len(te): E.setdefault(k, np.zeros((G, obs.K)))[te] = v
    return X, P, E


def as_res(X, p, extra=None, tail=None):
    G, K = X.shape; z = np.zeros((G, K)); r = {'p': p, 'X': X, 'sig_ale': z, 'sig_epi': z, 's_ood': np.zeros(G), 'Q25': X, 'Q75': X, 'Q_hi': X, 'tail_ratio': np.ones((G, K)) if tail is None else tail}
    if extra is not None and 'p_cliff' in extra: r['p_cliff'] = extra['p_cliff']
    return r


class Student:
    """stacking learner over base predictions with per-action shrinkage toward the global stacker; trained OFFLINE on the OOF predictions of the base models"""
    def __init__(self, kappa=50.0, ridge=1.0): self.kappa, self.ridge = kappa, ridge

    @staticmethod
    def feats(XF, XN, est, pF, pN): lf, ln = np.log(XF), np.log(XN); return np.stack([lf, ln, np.log(est), np.abs(lf - ln), np.log(np.clip(pF, 1e-6, 1 - 1e-6) / (1 - np.clip(pF, 1e-6, 1 - 1e-6))), np.log(np.clip(pN, 1e-6, 1 - 1e-6) / (1 - np.clip(pN, 1e-6, 1 - 1e-6)))], -1)

    def fit(self, obs, XF, XN, pF, pN):
        from sklearn.linear_model import Ridge
        ok = obs.status == OK; est = obs.est_filled(); F = self.feats(XF, XN, est, pF, pN); A = F[obs.g[ok], obs.a[ok]]; y = np.log(obs.t[ok]); self.lin = Ridge(alpha=self.ridge).fit(A, y); res = y - self.lin.predict(A); aa = obs.a[ok]
        self.off = np.zeros(obs.K)
        for k in range(obs.K): m = aa == k; w = m.sum() / (m.sum() + self.kappa); self.off[k] = w * (res[m].mean() if m.any() else 0.0)
        return self

    def predict(self, XF, XN, est, pF, pN):
        F = self.feats(XF, XN, est, pF, pN); G, K, d = F.shape; return np.exp(self.lin.predict(F.reshape(-1, d)).reshape(G, K) + self.off[None]), (pF + pN) / 2, np.exp(F[..., 3])


RUNGS = {'N0': dict(M=1, beta=0.0, gamma=0.0, censored=False, w_cliff=0.0, bootstrap=False, cqr_folds=0), 'N1': dict(M=1, beta=0.0, gamma=0.0, censored=True, w_cliff=0.0, bootstrap=False, cqr_folds=0),
         'N2': dict(M=1, beta=1.0, gamma=0.05, censored=True, w_cliff=0.0, bootstrap=False, cqr_folds=0), 'N3': dict(M=4, beta=1.0, gamma=0.05, censored=True, w_cliff=0.0, bootstrap=True, cqr_folds=0),
         'N4': dict(M=4, beta=1.0, gamma=0.05, censored=True, w_cliff=1.0, bootstrap=True, cqr_folds=0), 'N5': dict(M=4, beta=1.0, gamma=0.05, censored=True, w_cliff=1.0, bootstrap=True, cqr_folds=5)}


def run(tr, te, cfg, pol, seed=0, log=print):
    out = {}; ev = lambda name, res, pl=pol: out.__setitem__(name, M.evaluate_meta(res, te, pl)[0])
    nogate = replace(pol, cliff_max=float('inf'), tail_max=float('inf'), p_min=0.85, eta_max=float('inf')); est_te = te.est_filled(); fpF = forest_fp
    XF, pF, _ = fpF(tr, te.Xg, est_te); ev('F', as_res(XF, pF), nogate); nets = {}
    for name, kw in RUNGS.items():
        c = replace(cfg, seed=seed, **kw); X, p, r = net_fp(c)(tr, te.Xg, est_te); nets[name] = (X, p, r); ev(name, r, nogate)
        if name in ('N4', 'N5'): ev(name + '+cliffgate', r, replace(nogate, cliff_max=0.10))
    best = min(RUNGS, key=lambda k: out[k]['regret_mean_pct_of_ran']); XN, pN, rN = nets['N3']; ev('AVG(F,N3)', as_res(np.exp((np.log(XF) + np.log(XN)) / 2), np.minimum(pF, pN)), nogate)
    # student: OOF base predictions on the TRAINING queries, stack, then apply to the test queries with the full-data base models
    cN = replace(cfg, seed=seed, **RUNGS['N3']); XFo, pFo, _ = oof(fpF, tr, 5, seed); XNo, pNo, _ = oof(net_fp(cN), tr, 5, seed); st = Student().fit(tr, XFo, XNo, pFo, pNo)
    Xs_tr, ps_tr, dis_tr = st.predict(XFo, XNo, tr.est_filled(), pFo, pNo); res_tr = as_res(Xs_tr, ps_tr, tail=dis_tr); pol_s, rep = M.mine_policy(res_tr, tr, replace(nogate, p_min=0.5), n_grid=9)
    Xs, ps, dis = st.predict(XF, XN, est_te, pF, pN); res_te = as_res(Xs, ps, tail=dis); ev('STUDENT', res_te, nogate); ev('STUDENT+mined', res_te, pol_s); out['_mined'] = {k: float(getattr(pol_s, k)) for k in ('p_min', 'eta_max', 'tail_max', 'cliff_max')}
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(); ap.add_argument('--mock', action='store_true'); ap.add_argument('--seeds', type=int, default=2); ap.add_argument('--groups', type=int, default=300); ap.add_argument('--out', default=None); a = ap.parse_args(argv)
    import torch; torch.set_num_threads(1); import pandas as pd
    from logds.AGREE.models.expert_stack.teacher.meta_mock import make_meta_mock, load_profile
    cfg, pol, _ = load_defaults(); P = load_profile(); rows = []
    for sd in range(a.seeds):
        tr, it = make_meta_mock(G=a.groups, seed=300 + sd, profile=P, limit_q=0.999, sessions=(0, 1)); te, _ = make_meta_mock(G=a.groups * 2 // 3, seed=400 + sd, profile=P, sessions=(7,), limit=it['limit'])
        o = run(tr, te, cfg, pol, seed=sd); [rows.append(dict(seed=sd, rung=k, **{m: v[m] for m in ('pick_failed_pct', 'regret_mean_pct_of_ran', 'ratio_p50', 'ratio_p95', 'ratio_p99', 'ratio_cvar95', 'within5_pct')})) for k, v in o.items() if not k.startswith('_')]
        print('seed', sd, 'mined student policy', o['_mined'], flush=True)
    d = pd.DataFrame(rows); order = list(dict.fromkeys(d.rung)); t = d.groupby('rung').mean(numeric_only=True).drop(columns='seed').loc[order].round(2); print(t.to_string())
    if a.out: d.to_csv(a.out, index=False)


if __name__ == '__main__': main()
