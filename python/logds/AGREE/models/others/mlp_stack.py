#!/usr/bin/env python3
"""mlp_stack.py - one more level of the ablation: a pooled periodic-embedding residual MLP (one expert embedding, time head + ok head), an ensemble of seeds gives the sd.
    mlp_stack.py <table.csv> <test.csv> <test_est.csv> [--seed 7] [--members 5] [--epochs 150] [--lambda 1]
Same data preparation / evaluation as expert_stack.py (executes ablation.py's prefix)."""
import argparse, os, sys
import numpy as np, pandas as pd, torch, torch.nn as nn
ap = argparse.ArgumentParser(); ap.add_argument('table'); ap.add_argument('test'); ap.add_argument('test_est')
ap.add_argument('--seed', type=int, default=7); ap.add_argument('--members', type=int, default=5); ap.add_argument('--epochs', type=int, default=150)
ap.add_argument('--lambda', dest='lam', type=float, default=1.0); ap.add_argument('--freq', type=int, default=24); ap.add_argument('--hidden', type=int, default=96)
ap.add_argument('--sigma', type=float, default=0.5); ap.add_argument('--dump', default=None)
b = ap.parse_args()
src = open(__import__('importlib.util').util.find_spec('logds.AGREE.experiments.commons.ablation').origin).read()
sys.argv = ['ablation.py', b.table, b.test, b.test_est, '--seed', str(b.seed)]
exec(compile(src[:src.index('# ---- L1: CART decides')], 'ablation.py(prefix)', 'exec'))
torch.set_num_threads(1)
FEATS = F2 + ['thr', 'pin', 'legacy', 'dense_out', 'native_row', 'rep']
train = train.copy(); test = test.copy()
for d in (train, test): d['key'] = d.algo + '|' + d.bwd.astype(int).astype(str)
keys = sorted(train.key.unique()); kid = {k: i for i, k in enumerate(keys)}
def X_of(d): 
    x = d[FEATS].astype(np.float64).values; return np.sign(x) * np.log1p(np.abs(x))
Xtr = X_of(train); mu = Xtr.mean(0); sdv = Xtr.std(0) + 1e-6
def prep(d): return torch.tensor(((X_of(d) - mu) / sdv), dtype=torch.float32)
Xt, Xe = prep(train), prep(test)
Kt = torch.tensor(train.key.map(kid).values); Ke = torch.tensor(test.key.map(lambda k: kid.get(k, -1)).values)
yt = torch.tensor(np.log1p(np.maximum(train.ms.values, 0) * 1e3), dtype=torch.float32); okt = torch.tensor((train.ok == 1).values, dtype=torch.float32)
class Net(nn.Module):
    def __init__(s, nin, nk, f, h, sigma):
        super().__init__(); s.W = nn.Parameter(torch.randn(nin, f) * sigma); s.E = nn.Embedding(nk, 16); d = 2 * f + 16 + nin
        s.inp = nn.Linear(d, h); s.b1 = nn.Sequential(nn.Linear(h, h), nn.SiLU(), nn.Linear(h, h)); s.b2 = nn.Sequential(nn.Linear(h, h), nn.SiLU(), nn.Linear(h, h)); s.out = nn.Linear(h, 2)
    def forward(s, x, k):
        p = 6.2831853 * x @ s.W; z = torch.cat([torch.sin(p), torch.cos(p), s.E(k), x], 1)
        h = torch.nn.functional.silu(s.inp(z)); h = h + s.b1(h); h = h + s.b2(h); o = s.out(h); return o[:, 0], o[:, 1]
mean_m = []; pok_m = []
for m in range(b.members):
    torch.manual_seed(b.seed * 100 + m); net = Net(Xt.shape[1], len(keys), b.freq, b.hidden, b.sigma)
    opt = torch.optim.AdamW(net.parameters(), 2e-3, weight_decay=1e-4); n = len(Xt); sched = torch.optim.lr_scheduler.OneCycleLR(opt, 4e-3, total_steps=b.epochs * ((n + 255) // 256))
    for ep in range(b.epochs):
        perm = torch.randperm(n)
        for i in range(0, n, 256):
            j = perm[i:i + 256]; t, o = net(Xt[j], Kt[j]); msk = okt[j]
            loss = (((t - yt[j]) ** 2) * msk).sum() / msk.sum().clamp(min=1) + 0.5 * nn.functional.binary_cross_entropy_with_logits(o, okt[j])
            opt.zero_grad(); loss.backward(); opt.step(); sched.step()
    net.eval()
    with torch.no_grad():
        k = Ke.clamp(min=0); t, o = net(Xe, k); mean_m.append(t.numpy()); pok_m.append(torch.sigmoid(o).numpy())
mm = np.array(mean_m); test['mean'] = mm.mean(0); test['sd'] = mm.std(0); test['pok'] = np.mean(pok_m, 0)
test.loc[Ke.numpy() < 0, 'mean'] = np.nan
t3 = test[test['mean'].notna()].copy(); t3['score'] = (np.expm1(t3['mean'] + b.lam * t3['sd']) * 1e-3).where(t3.pok >= 0.5)
picks = argmin_by(t3, 'score')
for s_, g in test.groupby('sample'):
    if s_ not in picks and g['mean'].notna().any(): picks[s_] = g.loc[g.pok.idxmax()].cand
res = evaluate(f'MLP periodic-resnet pooled ({b.members} members, lambda {b.lam:g})', picks)
print(f"{res['level']}\n  n {res['n']}  picked {res['picked_ms']:.1f} ms / oracle {res['oracle_ms']:.1f}  mean ratio x{res['mean_ratio']:.3f}  best {res['best_pct']:.1f}%  within5 {res['within5']:.1f}%  failing picks {res['failed']}  picks that ran: {res['ran_ms']:.1f} / {res['ran_orc']:.1f}")
if b.dump: test[['sample', 'cand', 'key', 'mean', 'sd', 'pok', 'ms', 'ok']].to_csv(b.dump, index=False)
