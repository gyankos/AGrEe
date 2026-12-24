#!/usr/bin/env python3
"""student_stack.py - distillation test: a tiny student MLP x -> scores over all candidates (ListNet loss against the measured times), top-K verified by the forest experts.
    student_stack.py <table.csv> <test.csv> <test_est.csv> --seed 7 [--topk 3] [--hidden 32]"""
import argparse
import contextlib
import io
import numpy as np
import os
import pandas as pd
import sys
import torch
import torch.nn as nn

ap = argparse.ArgumentParser();
ap.add_argument('table');
ap.add_argument('test');
ap.add_argument('test_est')
ap.add_argument('--seed', type=int, default=7);
ap.add_argument('--hidden', type=int, default=32);
ap.add_argument('--tau', type=float, default=0.3);
ap.add_argument('--epochs', type=int, default=300);
ap.add_argument('--topk', type=int, default=3);
ap.add_argument('--export-student', default=None);
ap.add_argument('--picks', default=None);
ap.add_argument('--all', action='store_true');
ap.add_argument('--phase', choices=['all', 'fwd', 'bwd'], default='all',
                help='one direction only: its rows, its student')
sb = ap.parse_args();
b = sb;
here = os.path.dirname(os.path.abspath(__file__))
sys.argv = ['expert_stack.py', sb.table, sb.test, sb.test_est, '--seed', str(sb.seed), '--phase', sb.phase] + (
    ['--all'] if sb.all else [])
with contextlib.redirect_stdout(io.StringIO()): exec(
    compile(open(os.path.join(here, 'expert_stack.py')).read(), 'expert_stack.py', 'exec'))
torch.set_num_threads(1);
torch.manual_seed(sb.seed)
CASEF = F2 + ['dense_out']
cands = sorted(train.cand.unique());
cid = {c: i for i, c in enumerate(cands)};
R_ = len(cands)


def sample_table(d):
    g = d.groupby('sample');
    X = g[CASEF].first().astype(np.float64);
    return X


Xtr_df = sample_table(train);
xv = np.sign(Xtr_df.values) * np.log1p(np.abs(Xtr_df.values));
mu, sd_ = xv.mean(0), xv.std(0) + 1e-6


def X_of(df): x = df.values.astype(np.float64); return torch.tensor((np.sign(x) * np.log1p(np.abs(x)) - mu) / sd_,
                                                                    dtype=torch.float32)


def label(d, idx):
    T = np.full((len(idx), R_), np.nan);
    pos = {s: i for i, s in enumerate(idx)}
    for s, c, ms, ok in zip(d['sample'], d.cand, d.ms, d.ok):
        if c in cid and ok == 1: T[pos[s], cid[c]] = np.log(max(ms, 1e-6))
    return T


Ttr = label(train, Xtr_df.index);
M = ~np.isnan(Ttr);
keep = M.any(1)
Xt = X_of(Xtr_df)[keep];
Tt = torch.tensor(np.where(M, Ttr, 0), dtype=torch.float32)[keep];
Mt = torch.tensor(M)[keep]
net = nn.Sequential(nn.Linear(Xt.shape[1], sb.hidden), nn.SiLU(), nn.Linear(sb.hidden, sb.hidden), nn.SiLU(),
                    nn.Linear(sb.hidden, R_))
opt = torch.optim.AdamW(net.parameters(), 3e-3, weight_decay=1e-4)
tgt = torch.softmax(torch.where(Mt, -Tt / sb.tau, torch.tensor(-1e9)), 1)
for ep in range(sb.epochs):
    perm = torch.randperm(len(Xt))
    for i in range(0, len(Xt), 128):
        j = perm[i:i + 128];
        lp = torch.log_softmax(net(Xt[j]).masked_fill(~Mt[j], -1e9), 1)
        loss = -(tgt[j] * lp).sum(1).mean();
        opt.zero_grad();
        loss.backward();
        opt.step()
Xte_df = sample_table(test);
Xe = X_of(Xte_df)
with torch.no_grad(): S = net(Xe).numpy()
srow = {s: i for i, s in enumerate(Xte_df.index)}
t3 = test[test['mean'].notna()].copy();
t3['score'] = (np.expm1(t3['mean'] + 1.0 * t3['sd']) * 1e-3).where(t3.pok >= 0.5)


def run(K, name):
    picks = {}
    for s, g in t3.groupby('sample'):
        g = g[g.cand.isin(cid)]
        if g.empty: continue
        st = S[srow[s], [cid[c] for c in g.cand]];
        order = np.argsort(-st)
        top = g.iloc[order[:K]] if K else g
        v = top.score.dropna()
        picks[s] = top.cand.iloc[0] if (K == 1 and not v.empty) else (
            top.loc[v.idxmin()].cand if not v.empty else g.loc[g.score.idxmin()].cand if g.score.notna().any() else
            g.cand.iloc[0])
    r = evaluate(name, picks)
    print(
        f"{name:32s} ratio x{r['mean_ratio']:.3f} best {r['best_pct']:.1f}% within5 {r['within5']:.1f}% failing {r['failed']} ran {r['ran_ms']:.1f}/{r['ran_orc']:.1f}")


def cascade(K):
    picks = {}
    for s, g in t3.groupby('sample'):
        h = g[g.cand.isin(cid)]
        if h.empty: continue
        order = np.argsort(-S[srow[s], [cid[c] for c in h.cand]], kind='stable');
        top = h.iloc[order[:K]];
        okr = top[top.pok >= 0.5]
        picks[s] = okr.cand.iloc[0] if len(okr) else (
            g.loc[g.score.idxmin()].cand if g.score.notna().any() else h.cand.iloc[0])
    return picks


pk = cascade(sb.topk);
r = evaluate(f'cascade top-{sb.topk} + forest ok', pk)
print(
    f"{'cascade top-%d, forest ok check' % sb.topk:32s} ratio x{r['mean_ratio']:.3f} best {r['best_pct']:.1f}% within5 {r['within5']:.1f}% failing {r['failed']} ran {r['ran_ms']:.1f}/{r['ran_orc']:.1f}")
if sb.picks: pd.Series(pk, name='pick').rename_axis('sample').reset_index().to_csv(sb.picks, index=False)
if sb.export_student:
    P = [p.detach().numpy() for p in net.parameters()]
    with open(sb.export_student, 'w') as f:
        f.write('student 1\nfeatures ' + ' '.join(CASEF) + '\n');
        f.write('mu ' + ' '.join('%.9g' % v for v in mu) + '\n');
        f.write('sd ' + ' '.join('%.9g' % v for v in sd_) + '\n')
        f.write(f'tau {sb.tau:.9g}\nroutes {R_}\n');
        [f.write(c + '\n') for c in cands]
        for k in range(0, 6, 2):
            W, bb = P[k], P[k + 1];
            f.write(f'layer {W.shape[1]} {W.shape[0]}\n')
            for row in W: f.write(' '.join('%.9g' % v for v in row) + '\n')
            f.write(' '.join('%.9g' % v for v in bb) + '\n')
    print('exported student ->', sb.export_student)
run(0, 'teacher (forest, all candidates)');
run(1, 'student top-1, no verification');
run(3, 'student top-3, forest verifies');
run(5, 'student top-5, forest verifies')
print('student MACs ~', Xt.shape[1] * sb.hidden + sb.hidden * sb.hidden + sb.hidden * R_, ' routes', R_)
