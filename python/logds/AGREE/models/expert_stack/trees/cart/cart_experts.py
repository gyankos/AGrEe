"""cart_experts.py - the CART forest experts (L3) as a MODEL: inputs, per-expert forests, scoring rule, the text format C++ loads (experts::load).

Nothing here reads a table or parses a command line; the fitting driver is train_models/expert_stack/trees/cart/fit_expert_stack.py.
  * inputs: the case features (F2: the 31 names of tree_feature_names()) + thr, pin, legacy, dense_out, native_row, rep
  * one forest on log1p(1000 * ms) of the delivered row and one on ok (class_weight balanced), per expert = (algorithm, forward/backward)
  * score of a candidate = expm1(mean + lambda * sd of the trees) / 1000 ms; candidates with p(ok) < 0.5 are excluded
Export: binary (a path ending in .bin; experts_io.py documents the layout and converts old text files: experts_io pack in.txt out.bin) or text (below).
Text export: "experts 1", "features <names>", then per expert "expert <algo|bwd> <rows>", "time <ntrees>", per tree "tree <n>" and n lines "f thr left right value" (f = -1: leaf), "ok <ntrees>" ...
"""
import os
import numpy as np, pandas as pd
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier

EXTRA_FEATS = ['thr', 'pin', 'legacy', 'dense_out', 'native_row', 'rep']
def feature_names(F2): return list(F2) + EXTRA_FEATS
def log_ms(v): return np.log1p(np.maximum(v, 0) * 1e3)
def add_key(df): df['key'] = df.algo + '|' + df.bwd.astype(int).astype(str); return df
def tree_arrays(t):
    tr = t.tree_
    return tr.feature.astype(int), tr.threshold.astype(float), tr.children_left.astype(int), tr.children_right.astype(int)

def fit_experts(train, test, feats, trees=30, leaf=3, max_leaf_nodes=64, seed=0):
    """fits every expert on `train` (key column present) and scores `test` in place (columns mean, sd, pok); returns {key: entry}"""
    X_of = lambda df: df[feats].astype(np.float32).values
    experts = {}
    mean_s = pd.Series(np.nan, index=test.index); sd_s = pd.Series(np.nan, index=test.index); pok_s = pd.Series(1.0, index=test.index)
    for key, g in train.groupby('key'):
        ok = (g.ok == 1).values; X = X_of(g)
        ent = {'rows': len(g), 'time': None, 'ok': None, 'okconst': None}
        idx = test.index[test.key == key]
        if ok.sum() >= 1:
            y = log_ms(g.ms.values)
            if ok.sum() >= 2:
                m = RandomForestRegressor(n_estimators=trees, min_samples_leaf=leaf, max_leaf_nodes=max_leaf_nodes, max_features=0.6, n_jobs=1, random_state=seed).fit(X[ok], y[ok])
                ent['time'] = [(tree_arrays(t), t.tree_.value[:, 0, 0].astype(float)) for t in m.estimators_]
                if len(idx):
                    P = np.array([t.predict(X_of(test.loc[idx])) for t in m.estimators_]); mean_s.loc[idx] = P.mean(0); sd_s.loc[idx] = P.std(0)
            else:
                ent['const_time'] = float(y[ok][0])
                if len(idx): mean_s.loc[idx] = float(y[ok][0]); sd_s.loc[idx] = 0.0
        if len(set(ok)) == 2:
            c = RandomForestClassifier(n_estimators=trees, min_samples_leaf=leaf, max_leaf_nodes=max_leaf_nodes, class_weight='balanced', max_features=0.6, n_jobs=1, random_state=seed).fit(X, ok)
            ent['ok'] = [(tree_arrays(t), (t.tree_.value[:, 0, 1] / t.tree_.value[:, 0, :].sum(1)).astype(float)) for t in c.estimators_]
            if len(idx): pok_s.loc[idx] = c.predict_proba(X_of(test.loc[idx]))[:, 1]
        else:
            ent['okconst'] = 1.0 if ok.all() else 0.0
            if len(idx): pok_s.loc[idx] = ent['okconst']
        experts[key] = ent
    test['mean'] = mean_s; test['sd'] = sd_s; test['pok'] = pok_s
    return experts

def score_frame(test, lam=1.0):
    """the candidates the experts can score, with score = expm1(mean + lam sd) / 1000 (NaN where p(ok) < 0.5)"""
    t3 = test[test['mean'].notna()].copy()
    t3['score'] = (np.expm1(t3['mean'] + lam * t3['sd']) * 1e-3).where(t3.pok >= 0.5)
    return t3

def pick_by_score(test, t3, argmin_by):
    """argmin of the score per sample; a sample without a passing candidate takes the most probably-ok one"""
    picks = argmin_by(t3, 'score')
    for s_, g in test.groupby('sample'):
        if s_ not in picks and g['mean'].notna().any(): picks[s_] = g.loc[g.pok.idxmax()].cand
    return picks

def tree_stats(experts):
    nodes = sum(len(t[0][0]) for e in experts.values() for k in ('time', 'ok') if e.get(k) for t in e[k])
    return nodes, sum(len(e[k]) for e in experts.values() for k in ('time', 'ok') if e.get(k))

def export_experts(path, experts, feats):
    """Write the experts where C++ loads them from. A path ending in .bin is the binary format (experts_io.py: fixed-width arrays, ~45x faster to load, same model as the text one: thresholds and leaf values carry the
    text format's 9 significant digits); any other path is the text format (write_experts, the original, human-readable). Returns the file size."""
    if str(path).endswith('.bin'):
        from . import experts_io
        return experts_io.write_binary(str(path), experts_io.Experts.from_training(experts, feats, quantize=True))
    return write_experts(path, experts, feats)

def write_experts(path, experts, feats):
    with open(path, 'w') as f:
        f.write('experts 1\nfeatures ' + ' '.join(feats) + '\n')
        for key, e in sorted(experts.items()):
            f.write(f"expert {key} {e['rows']}\n")
            for kind in ('time', 'ok'):
                fo = e.get(kind)
                if fo is None:
                    if kind == 'time' and 'const_time' in e: f.write(f"consttime {e['const_time']:.9g}\n")
                    elif kind == 'time': f.write('notime\n')
                    else: f.write(f"okconst {e['okconst']:.0f}\n")
                    continue
                f.write(f'{kind} {len(fo)}\n')
                for (fe, th, lc, rc), val in fo:
                    f.write(f'tree {len(fe)}\n')
                    for i in range(len(fe)): f.write(f'{fe[i]} {th[i]:.9g} {lc[i]} {rc[i]} {val[i]:.9g}\n' if fe[i] >= 0 else f'-1 0 -1 -1 {val[i]:.9g}\n')
    return os.path.getsize(path)
