#!/usr/bin/env python3
"""fit_mlp_stack.py - one more level of the ablation: the pooled periodic-embedding residual MLP (models.others.mlp_net), ensemble of seeds.
    python -m logds.AGREE.train_models.others.fit_mlp_stack <table.csv> <test.csv> <test_est.csv> [--seed 7] [--members 5] [--epochs 150] [--lambda 1]
Same data preparation / evaluation as fit_expert_stack (the ablation's prefix)."""
import argparse, sys
import numpy as np, pandas as pd, torch
from logds.AGREE.models.others import mlp_net as N
from logds.AGREE.models.expert_stack.trees.cart import cart_experts as C
from logds.AGREE.train_models.expert_stack.trees.cart.fit_expert_stack import load_ablation_prefix

def parse(argv):
    ap = argparse.ArgumentParser(prog='fit_mlp_stack'); ap.add_argument('table'); ap.add_argument('test'); ap.add_argument('test_est')
    ap.add_argument('--seed', type=int, default=7); ap.add_argument('--members', type=int, default=5); ap.add_argument('--epochs', type=int, default=150)
    ap.add_argument('--lambda', dest='lam', type=float, default=1.0); ap.add_argument('--freq', type=int, default=24); ap.add_argument('--hidden', type=int, default=96)
    ap.add_argument('--sigma', type=float, default=0.5); ap.add_argument('--dump', default=None)
    return ap.parse_args(argv)

def run(argv):
    b = parse(argv)
    ns = load_ablation_prefix(b.table, b.test, b.test_est, b.seed, 'all')
    train, test, F2, evaluate, argmin_by = (ns[k] for k in ('train', 'test', 'F2', 'evaluate', 'argmin_by'))
    torch.set_num_threads(1)
    feats = C.feature_names(F2); train = C.add_key(train.copy()); test = C.add_key(test.copy())
    keys = sorted(train.key.unique()); kid = {k: i for i, k in enumerate(keys)}
    X_of = lambda d: N.signed_log(d[feats].astype(np.float64).values)
    Xtr = X_of(train); mu = Xtr.mean(0); sdv = Xtr.std(0) + 1e-6
    prep = lambda d: torch.tensor(((X_of(d) - mu) / sdv), dtype=torch.float32)
    Xt, Xe = prep(train), prep(test)
    Kt = torch.tensor(train.key.map(kid).values); Ke = torch.tensor(test.key.map(lambda k: kid.get(k, -1)).values)
    yt = torch.tensor(C.log_ms(train.ms.values), dtype=torch.float32); okt = torch.tensor((train.ok == 1).values, dtype=torch.float32)
    mean_m = []; pok_m = []
    for m in range(b.members):
        net = N.fit_member(Xt, Kt, yt, okt, len(keys), b.seed * 100 + m, b.freq, b.hidden, b.sigma, b.epochs)
        with torch.no_grad(): t, o = net(Xe, Ke.clamp(min=0)); mean_m.append(t.numpy()); pok_m.append(torch.sigmoid(o).numpy())
    mm = np.array(mean_m); test['mean'] = mm.mean(0); test['sd'] = mm.std(0); test['pok'] = np.mean(pok_m, 0)
    test.loc[Ke.numpy() < 0, 'mean'] = np.nan
    t3 = C.score_frame(test, b.lam); picks = C.pick_by_score(test, t3, argmin_by)
    res = evaluate(f'MLP periodic-resnet pooled ({b.members} members, lambda {b.lam:g})', picks)
    print(f"{res['level']}\n  n {res['n']}  picked {res['picked_ms']:.1f} ms / oracle {res['oracle_ms']:.1f}  mean ratio x{res['mean_ratio']:.3f}  best {res['best_pct']:.1f}%  within5 {res['within5']:.1f}%  failing picks {res['failed']}  picks that ran: {res['ran_ms']:.1f} / {res['ran_orc']:.1f}")
    if b.dump: test[['sample', 'cand', 'key', 'mean', 'sd', 'pok', 'ms', 'ok']].to_csv(b.dump, index=False)
    ns.update(dict(test=test, picks=picks)); return ns

if __name__ == '__main__': run(sys.argv[1:])
