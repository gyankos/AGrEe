"""gbm_verifier.py - the boosted censored-quantile experts (gbm_censored.fit_quantiles) as a drop-in for the CART forest experts of expert_stack.py.
ONE LightGBM model over every candidate row of ablation.py's frames: inputs = expert_stack's FEATS (F2 + thr, pin, legacy, dense_out, native_row, rep) + the ROUTE as a
categorical feature (integer code, declared categorical_feature); target y = ln(ms) of the delivered row; quantiles fitted with the smooth right-censored pinball objective
(a row is censored only on status 'timeout': the ablation tables hold none).  pok = LightGBM binary classifier on ok (constant when the training split has a single class).
Output frame: sample, cand, q<tau>..., pok, score = exp(q_score_tau) where pok >= 0.5 (NaN otherwise) - the columns cascade_real's verifier reads."""
from __future__ import annotations
import os, time
import numpy as np, pandas as pd
from logds.AGREE.models.expert_stack.trees.gbm import gbm_censored as G

EXTRA_FEATS = ['thr', 'pin', 'legacy', 'dense_out', 'native_row', 'rep']
DEFAULTS = dict(rounds=300, lr=0.05, num_leaves=15, min_data_in_leaf=20, delta=0.1, feature_fraction=0.8, bagging_fraction=0.8, lambda_l2=0.0)


def fit_predict(train: pd.DataFrame, test: pd.DataFrame, F2, taus=G.TAUS, score_tau=0.5, seed=0, export=None, **hp):
    """export: path of a gbm_experts JSON for the C++ side (export_gbm.py): the fitted quantile boosters, the ok classifier, the feature and route tables"""
    import lightgbm as lgb
    p = {**DEFAULTS, **hp}; feats = list(F2) + EXTRA_FEATS
    routes = sorted(set(train.route) | set(test.route)); rc = {r: i for i, r in enumerate(routes)}
    X_of = lambda d: np.column_stack([d[feats].astype(float).fillna(0.0).values, d.route.map(rc).values.astype(float)]); cat = [len(feats)]
    Xtr, Xte = X_of(train), X_of(test); ok = (train.ok == 1).values
    cens = (train.status == 'timeout').values if 'status' in train else np.zeros(len(train), bool); use = ok | cens
    y = np.log(np.maximum(train.ms.values.astype(float), 1e-6))   # a timeout row's ms is the limit: a lower bound
    t0 = time.time()
    mdl = G.fit_quantiles(Xtr[use], y[use], cens=cens[use] if cens.any() else None, taus=taus, delta=p['delta'], rounds=int(p['rounds']), lr=p['lr'], num_leaves=int(p['num_leaves']),
                          min_data_in_leaf=int(p['min_data_in_leaf']), feature_fraction=p['feature_fraction'], bagging_fraction=p['bagging_fraction'], cat=cat, seed=seed,
                          extra=dict(lambda_l2=p['lambda_l2']))
    Q = G.predict_quantiles(mdl, Xte); out = test[['sample', 'cand']].copy()
    for j, t in enumerate(taus): out[f'q{int(round(100 * t))}'] = Q[:, j]
    if len(set(ok)) == 2:
        c = lgb.train(dict(objective='binary', learning_rate=p['lr'], num_leaves=int(p['num_leaves']), min_data_in_leaf=int(p['min_data_in_leaf']), is_unbalance=True, verbose=-1, seed=seed, num_threads=1),
                      lgb.Dataset(Xtr, label=ok.astype(float), categorical_feature=cat), num_boost_round=int(p['rounds']))
        out['pok'] = c.predict(Xte)
    else: out['pok'] = 1.0 if ok.all() else 0.0
    if export:
        from logds.AGREE.models.expert_stack.trees.gbm import export_gbm as E
        E.export_gbm(mdl, export, feats, routes, ok_model=c if len(set(ok)) == 2 else None, ok_const=1.0 if ok.all() else 0.0)
        okm = c if len(set(ok)) == 2 else None; sub = slice(None, None, max(1, len(Xte) // 2000)); Q, pr = E.python_predict(mdl, okm, Xte[sub], ok_const=1.0 if ok.all() else 0.0)
        E.write_parity(os.path.splitext(export)[0] + '_parity.csv', Xte[sub], Q, pr)   # held-out rows + the Python predictions: `gbm_parity <export> <parity.csv>` (C++) must reproduce them
    out['score'] = np.exp(out[f'q{int(round(100 * score_tau))}']).where(out.pok >= 0.5)
    if {'q25', 'q50', 'q75'} <= set(out.columns): out['lo'], out['mid'], out['hi'] = out.q25, out.q50, out.q75   # the veto's columns (ln ms)
    info = dict(train_rows=int(use.sum()), censored=int(cens.sum()), failed_rows=int((~ok).sum()), routes=len(routes), unseen_test_routes=len(set(test.route) - set(train.route)), fit_s=round(time.time() - t0, 1))
    return out, info


def expert_key(route, bwd):
    """the expert of a route and a direction, as the C++ side keys its experts (experts.cpp expert_key): legacy.X.Y -> X, plan.A.B.C -> A.B, else the full name; then |bwd"""
    p = route.split('.'); algo = p[1] if route.startswith('legacy.') and len(p) == 3 else '.'.join(p[1:3]) if route.startswith('plan.') and len(p) == 4 else route
    return f'{algo}|{int(bwd)}'


def fit_predict_grouped(train, test, F2, min_rows=60, seed=0, taus=G.TAUS, **hp):
    """ONE booster set per expert (algorithm family x direction), as the CART experts are keyed; an expert with fewer than `min_rows` training rows (or one the test split has and train lacks) uses the POOLED model.
    Same output frame as fit_predict; info adds experts / pooled_rows."""
    kt = np.array([expert_key(r, b) for r, b in zip(train.route, train.bwd)]); ke = np.array([expert_key(r, b) for r, b in zip(test.route, test.bwd)])
    pooled, info = fit_predict(train, test, F2, taus=taus, seed=seed, **hp); parts, n_exp, n_pooled = [], 0, 0
    for k in sorted(set(ke)):
        te = test[ke == k]; tr = train[kt == k]
        if len(tr) >= min_rows and (tr.ok == 1).sum() >= min_rows // 2:
            try: o, _ = fit_predict(tr, te, F2, taus=taus, seed=seed, **hp); parts.append(o); n_exp += 1
            except Exception:   # e.g. LightGBM: no usable feature when min_data_in_leaf exceeds what a thin expert can split -> the pooled model answers
                parts.append(pooled.merge(te[['sample', 'cand']], on=['sample', 'cand'])); n_pooled += len(te)
        else:
            m = pooled.merge(te[['sample', 'cand']], on=['sample', 'cand']); parts.append(m); n_pooled += len(te)
    out = pd.concat(parts, ignore_index=True); info = dict(info, experts=n_exp, rows_on_pooled=n_pooled); return out, info


def picks_all(frame):
    """argmin of the score over every candidate of each sample (pok-gated); the least-bad candidate when the gate empties a sample, so no sample is dropped"""
    out = {}
    for s, g in frame.groupby('sample'):
        out[s] = g.loc[g.score.idxmin()].cand if g.score.notna().any() else g.loc[g.pok.idxmax()].cand
    return out
