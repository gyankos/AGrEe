#!/usr/bin/env python3
"""Train / evaluate the dual-head runtime expert (NOT distilled: f itself picks) on a route table or on mock data.

  train_eval.py train --table T.csv [T2.csv ...] --out DIR [--model torch|forest|gbdt] [--beta 1.0] [--epochs 60] [--test-frac 0.25] [--seed 0] [--at 0.002 --rt 0.05 --es 2.0 --k 0.0]
  train_eval.py eval  --table T.csv [...] --model-dir DIR [--out DIR] [--test-all]
  train_eval.py mock  --out DIR            end-to-end run on mock data (smoke test of the whole path)

Table rows of several files = repeats of the same (case, route). `train` splits by query (a case never straddles), writes DIR/model.{pt|pkl}, DIR/meta.json (features, actions, hyper-parameters, split case names),
DIR/eval_test.json + DIR/eval_test_queries.csv. `f` can be anything with fit/predict (metaexpert.FunctionModel, TwoStageModel with any sklearn regressor, TorchDualHead with net_factory=...)."""
import argparse, json, os, pickle, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
import numpy as np
from metaexpert import (TorchDualHead, TwoStageModel, evaluate, load_table, make_mock, split_groups, Dataset)


def build(kind, a):
    if kind == 'torch': return TorchDualHead(beta=a.beta, rank=a.rank, epochs=a.epochs, seed=a.seed, at=a.at, rt=a.rt, es=a.es, hidden=tuple(int(h) for h in a.hidden.split(',')))
    if kind == 'forest': return TwoStageModel(seed=a.seed)
    if kind == 'gbdt':
        import functools; from sklearn.ensemble import HistGradientBoostingRegressor
        return TwoStageModel(make=functools.partial(HistGradientBoostingRegressor, max_iter=200, learning_rate=0.08, random_state=a.seed), seed=a.seed)
    raise SystemExit(f'unknown model {kind}')


def save(model, ds, out, kind, hp):
    os.makedirs(out, exist_ok=True)
    if kind == 'torch':
        import torch; torch.save({'state': model.state(), 'hp': hp}, os.path.join(out, 'model.pt'))
    else:
        with open(os.path.join(out, 'model.pkl'), 'wb') as f: pickle.dump(model, f)
    json.dump({'kind': kind, 'features': ds.feature_names, 'actions': ds.action_names, 'd': int(ds.Xg.shape[1]), 'K': ds.n_actions, 'hp': hp}, open(os.path.join(out, 'meta.json'), 'w'), indent=1)


def load(out):
    meta = json.load(open(os.path.join(out, 'meta.json')))
    if meta['kind'] == 'torch':
        import torch; ck = torch.load(os.path.join(out, 'model.pt'), weights_only=False); hp = ck['hp']
        m = TorchDualHead(**{k: (tuple(v) if k == 'hidden' else v) for k, v in hp.items()}); m.load_state(ck['state'], meta['d'], meta['K']); return m, meta
    return pickle.load(open(os.path.join(out, 'model.pkl'), 'rb')), meta


def align(ds, meta):
    """Re-index a dataset to the feature / action order of a trained model (unknown actions are dropped, missing features -> 0)."""
    cols = {n: i for i, n in enumerate(ds.feature_names)}; X = np.zeros((ds.Xg.shape[0], len(meta['features'])))
    for j, n in enumerate(meta['features']):
        if n in cols: X[:, j] = ds.Xg[:, cols[n]]
    amap = {n: i for i, n in enumerate(meta['actions'])}; new = np.array([amap.get(n, -1) for n in ds.action_names]); keep = new[ds.a] >= 0
    return Dataset(X, ds.g[keep], new[ds.a[keep]], ds.t[keep], meta['actions'], meta['features'], ds.group_names)


def main(argv=None):
    ap = argparse.ArgumentParser(); ap.add_argument('cmd', choices=['train', 'eval', 'mock']); ap.add_argument('--table', nargs='+'); ap.add_argument('--out', default='metaexpert_out'); ap.add_argument('--model-dir')
    ap.add_argument('--model', default='torch'); ap.add_argument('--beta', type=float, default=1.0); ap.add_argument('--epochs', type=int, default=60); ap.add_argument('--hidden', default='128,128')
    ap.add_argument('--test-frac', type=float, default=0.25); ap.add_argument('--seed', type=int, default=0); ap.add_argument('--at', type=float, default=0.002); ap.add_argument('--rt', type=float, default=0.05)
    ap.add_argument('--es', type=float, default=2.0); ap.add_argument('--k', type=float, default=0.0); ap.add_argument('--policy', default='speed'); ap.add_argument('--eta-max', type=float, default=0.5); ap.add_argument('--rank', default='median'); ap.add_argument('--tie', default='pair'); ap.add_argument('--inconclusive', default='a2'); ap.add_argument('--test-all', action='store_true')
    a = ap.parse_args(argv); os.makedirs(a.out, exist_ok=True); kw = dict(at=a.at, rt=a.rt, es=a.es, k=a.k, policy=a.policy, eta_max=a.eta_max, tie=a.tie, inconclusive=a.inconclusive)
    if a.cmd == 'mock': ds, _ = make_mock(G=600, K=6, d=6, reps=3, seed=a.seed)
    elif a.cmd == 'train' or not a.model_dir: ds = load_table(a.table)
    if a.cmd in ('train', 'mock'):
        tr, te = split_groups(ds, a.test_frac, a.seed); kind = 'torch' if a.cmd == 'mock' else a.model; m = build(kind, a)
        print(f'{kind}: train {tr.Xg.shape[0]} queries / {len(tr.t)} rows, test {te.Xg.shape[0]} queries, {ds.n_actions} actions, {ds.Xg.shape[1]} features', flush=True); m.fit(tr)
        hp = {k: v for k, v in vars(m).items() if k in ('hidden', 'emb', 'beta', 'rank', 'epochs', 'batch', 'pair_batch', 'lr', 'wd', 'at', 'rt', 'es', 'seed', 'x_log')} if kind == 'torch' else {}
        save(m, ds, a.out, kind, hp)
        S, df = evaluate(m, te, **kw); json.dump(S, open(os.path.join(a.out, 'eval_test.json'), 'w'), indent=1); df.to_csv(os.path.join(a.out, 'eval_test_queries.csv'), index=False)
        print(json.dumps(S, indent=1))
    else:
        m, meta = load(a.model_dir); S, df = evaluate(m, align(ds, meta), **kw); json.dump(S, open(os.path.join(a.out, 'eval.json'), 'w'), indent=1); df.to_csv(os.path.join(a.out, 'eval_queries.csv'), index=False); print(json.dumps(S, indent=1))


if __name__ == '__main__': main()
