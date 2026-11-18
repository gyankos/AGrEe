"""REAL data for the teacher / student: the table of the project, prepared and scored EXACTLY like python/logds/AGREE/experiments/commons/ablation.py (same samples = case x delivered format, same candidates route@threads, same held-out base cases,
same metric: ratio (ms+0.02)/(best+0.02) capped at 10, a failing pick costs 10x the slowest route that ran + 1 ms), so every number is comparable with the L0 / L3 rows of abl_*.md (L3 expert stack: x1.102, 54.9% best, 94.1% within 5%).
Nothing is simulated. Status: ok -> OK; every other status of a candidate row (failed / killed / oom / skipped_mem) -> FAIL (ablation counts them as failures); the table has no timeouts, so TIMEOUT never occurs here.
Cost-model estimates: test rows use test_est (models fitted on the TRAINING cases only); training rows use `train_est` (the full-fit estimates, in-sample) or NaN -> per-action median when absent."""
import os, sys
import numpy as np, pandas as pd
from logds.AGREE.models.expert_stack.teacher.meta import Obs, OK, FAIL, decide_meta, Policy

ABLATION = __import__('importlib.util').util.find_spec('logds.AGREE.experiments.commons.ablation').origin   # the ablation's data preparation (executed up to its L1 section)


class RealSet:
    def __init__(self, ns, obs, names, cands, train_g, test_g):
        self.ns, self.obs, self.names, self.cands = ns, obs, names, cands; self.train = obs.subset(train_g); self.test = obs.subset(test_g)
        self.train_names = [names[g] for g in sorted(train_g)]; self.test_names = [names[g] for g in sorted(test_g)]

    def picks(self, res, which='test', pol: Policy | None = None):
        """sample -> chosen candidate for every query of `which`, from a prediction dict (p, X, sig_ale, sig_epi, s_ood [, p_cliff, tail_ratio]) over THAT split's queries"""
        obs, names = (self.test, self.test_names) if which == 'test' else (self.train, self.train_names); pol = pol or Policy(p_min=0.0, eta_max=float('inf')); out = {}; c = obs.cells()
        for g, idx in obs.cells_by_group().items():
            avail = np.zeros(obs.K, bool); avail[c['a'][idx]] = True
            ex = {k: res[k][g] for k in ('p_cliff', 'tail_ratio') if k in res}
            pick = decide_meta(res['p'][g], res['X'][g], res['sig_ale'][g], res['sig_epi'][g], res['s_ood'][g], pol, avail=avail, p_cliff=ex.get('p_cliff'), tail=ex.get('tail_ratio'))[0]
            if pick >= 0: out[names[g] if False else names_of(self, which)[g]] = self.cands[pick]
        return out

    def score(self, name, picks):
        """the metric of ablation.py (its own evaluate()), as a dict: n, mean_ratio, best_pct, within5, failed, regret, ran_ms / ran_orc"""
        import contextlib, io
        with contextlib.redirect_stderr(io.StringIO()): return self.ns['evaluate'](name, picks)


def names_of(rs, which): return rs.test_names if which == 'test' else rs.train_names


def load_real(table, test_csv, test_est, train_est=None, phase='all'):
    tmp_table = None
    if isinstance(table, (list, tuple)):      # ablation.py reads ONE table: abl_train_*.csv + abl_test_*.csv = the table of the abl_*.md results
        import tempfile; tmp = tempfile.NamedTemporaryFile('w', suffix='.csv', delete=False); tmp.close(); pd.concat([pd.read_csv(p, low_memory=False) for p in table], ignore_index=True).to_csv(tmp.name, index=False); table = tmp_table = tmp.name   # removed below once read (it was leaked: ~50 MB per call)
    src = open(ABLATION).read(); prefix = src[:src.index('# ---- L1: CART decides')]; ns = {'__name__': 'ablation_prefix', '__file__': ABLATION}; old = sys.argv
    sys.argv = ['ablation.py', table, test_csv, test_est, '--phase', phase]
    try:
        import contextlib, io
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()): exec(compile(prefix, 'ablation.py(prefix)', 'exec'), ns)
    finally:
        sys.argv = old
        if tmp_table:
            try: os.unlink(tmp_table)
            except OSError: pass
    R = ns['R'].copy(); F2 = ns['F2']
    if train_est:
        te = pd.read_csv(train_est, usecols=['case', 'route', 'want', 'thr', 'est_ms'], low_memory=False).drop_duplicates(['case', 'route', 'want', 'thr']).rename(columns={'est_ms': 'est_tr'})
        R = R.merge(te, how='left', on=['case', 'route', 'want', 'thr']); R['est_ms'] = np.where(R.test, R.est_ms, R.est_tr)
    names = list(R['sample'].drop_duplicates()); gi = {s: i for i, s in enumerate(names)}; cands = sorted(R.cand.unique()); ai = {c: i for i, c in enumerate(cands)}
    feats = F2 + ['dense_out']; first = R.drop_duplicates('sample').set_index('sample').loc[names]; Xg = first[feats].astype(float).fillna(0.0).values
    g = R['sample'].map(gi).values; a = R.cand.map(ai).values; ok = (R.ok == 1).values; t = np.where(ok, R.ms.values, np.nan)
    comps = np.stack([np.maximum(R.algo_ms.values, 1e-6), np.maximum(R.out_conv_ms.fillna(0).values, 1e-6), np.maximum(R.bind_ms.fillna(0).values, 1e-6)], 1); comps = np.where(ok[:, None], comps, np.nan)
    est = np.full((len(names), len(cands)), np.nan); m = R.est_ms.notna().values & (R.est_ms.values > 0); est[g[m], a[m]] = R.est_ms.values[m]
    obs = Obs(Xg, g, a, np.where(ok, OK, FAIL).astype(np.int8), t, est, comps=comps, action_names=cands, feature_names=feats)
    is_test = R.groupby('sample').test.first().loc[names].values; test_g = [i for i, f in enumerate(is_test) if f]; train_g = [i for i, f in enumerate(is_test) if not f]
    return RealSet(ns, obs, names, cands, train_g, test_g)
