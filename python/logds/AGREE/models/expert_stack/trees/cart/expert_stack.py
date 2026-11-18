#!/usr/bin/env python3
"""expert_stack.py - the expert stack (L3) in the form that C++ can run: train, evaluate against the held-out cases, export.

    expert_stack.py <table.csv> <test.csv> <test_est.csv> [--trees 30] [--leaf 3] [--max-leaf-nodes 64] [--lambda 1] [--export model.experts] [--seed 0] [--dump preds.csv] [--all]

Same data preparation and the same evaluation as ablation.py (it is executed from there: samples = (case, delivered format), candidates = the routes measured on the sample, pick = argmin).
Differences from ablation.py's L3, so that the C++ side can reproduce it exactly from case_features():
  * inputs are the case features (31 names of tree_feature_names()) + thr, pin, legacy, dense_out (the delivery asked for: any 0, dense 1, coo 2), native_row, rep (the route's own representation: dense 0, else 1); no nnzN
    (the table holds the route probe's own value of it), no intermediate-output stage
  * one forest on log1p(1000 * ms) of the delivered row (kernel + conversion) and one on ok (probability, class_weight balanced), per expert = (algorithm, forward/backward)
  * the score of a candidate = expm1(mean + lambda * sd of the trees) / 1000 ms, candidates with p(ok) < 0.5 are excluded (the least risky one when none is left)
--all trains on every case (the model to ship); the evaluation then runs on the training cases and means nothing.
Export (text): "experts 1", "features <names>", then per expert "expert <algo|bwd> <rows>", "time <ntrees>", per tree "tree <n>" and n lines "f thr left right value" (f = -1: leaf), "ok <ntrees>" ... the same.
"""
import argparse, os, sys
import numpy as np, pandas as pd
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier

ap = argparse.ArgumentParser()
ap.add_argument('table'); ap.add_argument('test'); ap.add_argument('test_est')
ap.add_argument('--trees', type=int, default=30); ap.add_argument('--leaf', type=int, default=3); ap.add_argument('--max-leaf-nodes', type=int, default=64)
ap.add_argument('--lambda', dest='lam', type=float, default=1.0); ap.add_argument('--export', default=None); ap.add_argument('--seed', type=int, default=0)
ap.add_argument('--dump', default=None); ap.add_argument('--all', action='store_true'); ap.add_argument('--phase', choices=['all', 'fwd', 'bwd'], default='all')
b = ap.parse_args()
src = open(__import__('importlib.util').util.find_spec('logds.AGREE.experiments.commons.ablation').origin).read()   # the ablation's data preparation, executed below
sys.argv = ['ablation.py', b.table, b.test, b.test_est, '--seed', str(b.seed), '--phase', b.phase]
exec(compile(src[:src.index('# ---- L1: CART decides')], 'ablation.py(prefix)', 'exec'))   # R, train, test, evaluate, argmin_by, F2, ... (data preparation of the ablation)
if b.all: train = R.copy()
import gc   # memory: the table grew (232k candidate rows) and the training copies of R exceeded the 5.3 GB cgroup limit; float32 columns halve them (the features are cast to float32 below anyway)
for _df in (R, train, test):
    _f = _df.select_dtypes('float64').columns; _df[_f] = _df[_f].astype(np.float32)
gc.collect()

FEATS = F2 + ['thr', 'pin', 'legacy', 'dense_out', 'native_row', 'rep']
def X_of(df): return df[FEATS].astype(np.float32).values
def lg(v): return np.log1p(np.maximum(v, 0) * 1e3)
train = train.copy(); test = test.copy()
train['key'] = train.algo + '|' + train.bwd.astype(int).astype(str); test['key'] = test.algo + '|' + test.bwd.astype(int).astype(str)

def tree_arrays(t):
    tr = t.tree_
    return tr.feature.astype(int), tr.threshold.astype(float), tr.children_left.astype(int), tr.children_right.astype(int)
experts = {}; out = test[['sample', 'cand', 'key']].copy(); out['mean'] = np.nan; out['sd'] = np.nan; out['pok'] = 1.0
mean_s = pd.Series(np.nan, index=test.index); sd_s = pd.Series(np.nan, index=test.index); pok_s = pd.Series(1.0, index=test.index)
for key, g in train.groupby('key'):
    ok = (g.ok == 1).values; X = X_of(g)
    ent = {'rows': len(g), 'time': None, 'ok': None, 'okconst': None}
    idx = test.index[test.key == key]
    if ok.sum() >= 1:
        y = lg(g.ms.values)
        if ok.sum() >= 2:
            m = RandomForestRegressor(n_estimators=b.trees, min_samples_leaf=b.leaf, max_leaf_nodes=b.max_leaf_nodes, max_features=0.6, n_jobs=1, random_state=b.seed).fit(X[ok], y[ok])
            ent['time'] = [(tree_arrays(t), t.tree_.value[:, 0, 0].astype(float)) for t in m.estimators_]
            if len(idx):
                P = np.array([t.predict(X_of(test.loc[idx])) for t in m.estimators_]); mean_s.loc[idx] = P.mean(0); sd_s.loc[idx] = P.std(0)
        else:
            ent['const_time'] = float(y[ok][0])
            if len(idx): mean_s.loc[idx] = float(y[ok][0]); sd_s.loc[idx] = 0.0
    if len(set(ok)) == 2:
        c = RandomForestClassifier(n_estimators=b.trees, min_samples_leaf=b.leaf, max_leaf_nodes=b.max_leaf_nodes, class_weight='balanced', max_features=0.6, n_jobs=1, random_state=b.seed).fit(X, ok)
        ent['ok'] = [(tree_arrays(t), (t.tree_.value[:, 0, 1] / t.tree_.value[:, 0, :].sum(1)).astype(float)) for t in c.estimators_]
        if len(idx): pok_s.loc[idx] = c.predict_proba(X_of(test.loc[idx]))[:, 1]
    else:
        ent['okconst'] = 1.0 if ok.all() else 0.0
        if len(idx): pok_s.loc[idx] = ent['okconst']
    experts[key] = ent
test['mean'] = mean_s; test['sd'] = sd_s; test['pok'] = pok_s
t3 = test[test['mean'].notna()].copy()
t3['score'] = (np.expm1(t3['mean'] + b.lam * t3['sd']) * 1e-3).where(t3.pok >= 0.5)
picks = argmin_by(t3, 'score')
for s_, g in test.groupby('sample'):
    if s_ not in picks and g['mean'].notna().any(): picks[s_] = g.loc[g.pok.idxmax()].cand
res = evaluate(f'L3c experts ({len(experts)}; trees {b.trees}, leaf {b.leaf}, max-leaf-nodes {b.max_leaf_nodes}, lambda {b.lam:g})', picks)
print(f"{res['level']}\n  n {res['n']}  picked {res['picked_ms']:.1f} ms / oracle {res['oracle_ms']:.1f}  mean ratio x{res['mean_ratio']:.3f}  best {res['best_pct']:.1f}%  within5 {res['within5']:.1f}%  failing picks {res['failed']}  picks that ran: {res['ran_ms']:.1f} / {res['ran_orc']:.1f}")
nodes = sum(len(t[0][0]) for e in experts.values() for k in ('time', 'ok') if e.get(k) for t in e[k])
print(f'  {nodes} tree nodes in {sum(len(e[k]) for e in experts.values() for k in ("time", "ok") if e.get(k))} trees')
if b.dump:
    test[['sample', 'cand', 'key', 'mean', 'sd', 'pok', 'ms', 'ok']].to_csv(b.dump, index=False)
if b.export:
    with open(b.export, 'w') as f:
        f.write('experts 1\nfeatures ' + ' '.join(FEATS) + '\n')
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
    print('exported ->', b.export, f'({os.path.getsize(b.export) / 1e6:.1f} MB)')
