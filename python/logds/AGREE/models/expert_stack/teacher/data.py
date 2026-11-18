"""Datasets for the dual-head expert: Dataset (query features, action ids, repeated time rows, per-cell medians/MADs), the loader of the project's route tables (CSV, several files = repeats) and a mock generator with KNOWN medians and scales."""
from __future__ import annotations
import numpy as np
__all__ = ['Dataset', 'make_mock', 'load_table', 'split_groups']


class Dataset:
    """Xg (G,d) features of each query; rows: g (query of the row), a (action id), t (time, ms, > 0); action_names[a]. A cell = (query, action): its rows are the repeats."""
    def __init__(self, Xg, g, a, t, action_names, feature_names=None, group_names=None):
        self.Xg = np.asarray(Xg, float); self.g = np.asarray(g, np.int64); self.a = np.asarray(a, np.int64); self.t = np.asarray(t, float)
        self.action_names = list(action_names); self.n_actions = len(self.action_names); self.feature_names = feature_names; self.group_names = group_names; self._cells = None

    def cells(self):
        if self._cells is None:
            key = self.g * self.n_actions + self.a; order = np.argsort(key, kind='stable'); ks = key[order]; ts = self.t[order]
            first = np.r_[0, np.flatnonzero(np.diff(ks)) + 1]; last = np.r_[first[1:], len(ks)]
            med = np.empty(len(first)); mad = np.empty(len(first)); madlog = np.empty(len(first)); cnt = (last - first)
            for i, (f, l) in enumerate(zip(first, last)):
                v = ts[f:l]; med[i] = np.median(v); mad[i] = np.median(np.abs(v - med[i])); lv = np.log(np.maximum(v, 1e-9)); madlog[i] = np.median(np.abs(lv - np.median(lv)))
            kk = ks[first]; self._cells = {'g': kk // self.n_actions, 'a': kk % self.n_actions, 'med': med, 'mad': mad, 'madlog': madlog, 'cnt': cnt}
        return self._cells

    def cells_by_group(self):
        g = self.cells()['g']; order = np.argsort(g, kind='stable'); gs = g[order]; cut = np.r_[0, np.flatnonzero(np.diff(gs)) + 1, len(gs)]
        return {int(gs[cut[i]]): order[cut[i]:cut[i + 1]] for i in range(len(cut) - 1)}

    def subset(self, groups):
        groups = np.asarray(sorted(set(int(x) for x in groups))); remap = -np.ones(self.Xg.shape[0], np.int64); remap[groups] = np.arange(len(groups)); keep = remap[self.g] >= 0
        return Dataset(self.Xg[groups], remap[self.g[keep]], self.a[keep], self.t[keep], self.action_names, self.feature_names, None if self.group_names is None else [self.group_names[i] for i in groups])


def split_groups(ds, test_frac=0.25, seed=0):
    rng = np.random.default_rng(seed); p = rng.permutation(ds.Xg.shape[0]); nt = max(1, int(round(test_frac * len(p)))); return ds.subset(p[nt:]), ds.subset(p[:nt])


def make_mock(G=400, K=5, d=6, reps=3, seed=0, near_ties=True, t_scale=1.0):
    """Synthetic world: log-median m*(x,a) smooth in x, Laplace scale b*(x,a) heteroscedastic; actions 1 and 2 are near-ties (same median up to ~2 %) with different scales when near_ties.
    Returns (Dataset, truth dict with m_star (G,K), b_star (G,K))."""
    rng = np.random.default_rng(seed); Xg = rng.uniform(-1, 1, (G, d)); W = rng.normal(0, .6, (K, d)); U = rng.normal(0, .6, (K, d)); c = np.linspace(0, 1.4, K) + rng.normal(0, .05, K)
    m = c[None, :] + Xg @ W.T + 0.3 * np.sin(Xg @ U.T * 2.0)
    if near_ties and K >= 3: m[:, 2] = m[:, 1] + rng.normal(0, 0.02, G)
    gam = rng.normal(0, .3, (K, d)); beta = np.log(np.linspace(0.02, 0.15, K)); b = np.exp(beta[None, :] + 0.5 * np.tanh(Xg @ gam.T))
    if near_ties and K >= 3: b[:, 2] = b[:, 1] * 4.0
    m = m + np.log(t_scale)
    g = np.repeat(np.arange(G), K * reps); a = np.tile(np.repeat(np.arange(K), reps), G); mm = m[g, a]; bb = b[g, a]
    y = mm + rng.laplace(0.0, 1.0, len(g)) * bb
    return Dataset(Xg, g, a, np.exp(y), [f'alg{i}' for i in range(K)]), {'m_star': m, 'b_star': b}


def load_table(paths, features=None, algo_col='algo', min_rows=1, status_ok=('ok',), exclude_features=('ms', 'est_ms')):
    """Project route tables (tune_routes CSV; one or several files: identical (case, route) rows of different files are REPEATS).
    Query = `case`; action = `route|bwd` (the expert key); x = the case-level columns (numeric columns identical across all rows of a case) unless `features` is given.
    Failed / killed / timed-out rows are NOT candidates (the dispatcher's mask excludes them) and are not loaded: report them separately."""
    import pandas as pd
    if isinstance(paths, str): paths = [paths]
    df = pd.concat([pd.read_csv(p, low_memory=False) for p in paths], ignore_index=True)
    if 'status' in df: df = df[df.status.isin(status_ok)]
    df = df[(df.ms > 0) & np.isfinite(df.ms)].copy(); acol = algo_col if algo_col in df else 'route'
    df['_act'] = df[acol].astype(str) + '|' + (df['bwd'].fillna(0).astype(int).astype(str) if 'bwd' in df else '0')
    if features is None:
        num = [c for c in df.columns if df[c].dtype.kind in 'fiub' and c not in exclude_features and c != 'bwd']
        const = df.groupby('case')[num].nunique(dropna=False).max(); features = [c for c in num if const[c] <= 1]
    cases = df['case'].astype(str).unique(); gid = {c: i for i, c in enumerate(cases)}; acts = sorted(df['_act'].unique()); aid = {a: i for i, a in enumerate(acts)}
    first = df.drop_duplicates('case'); Xg = np.zeros((len(cases), len(features)))
    Xg[[gid[str(c)] for c in first['case']]] = first[features].astype(float).fillna(0).values
    cnt = df.groupby('_act').case.nunique(); keep = df._act.map(cnt) >= min_rows; df = df[keep]
    return Dataset(Xg, df['case'].astype(str).map(gid).values, df['_act'].map(aid).values, df.ms.values, acts, features, list(cases))
