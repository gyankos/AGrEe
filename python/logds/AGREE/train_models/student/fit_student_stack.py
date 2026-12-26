#!/usr/bin/env python3
"""fit_student_stack.py - distillation test: fit the student (models.student.student_net) on the measured times, top-K verified by the CART forest experts.

    python -m logds.AGREE.train_models.student.fit_student_stack <table.csv> <test.csv> <test_est.csv> --seed 7 [--topk 3] [--hidden 32] [--tau 0.3] [--epochs 300] [--phase all|fwd|bwd] [--all] [--export-student F] [--picks F]
The experts are fitted first (train_models.expert_stack.trees.cart.fit_expert_stack, same arguments, output suppressed); the student reuses their train / test frames.
"""
import argparse, sys
import numpy as np, pandas as pd, torch
from logds.AGREE.models.student import student_net as S
from logds.AGREE.train_models.expert_stack.trees.cart import fit_expert_stack as FX

def parse(argv):
    ap = argparse.ArgumentParser(prog='fit_student_stack'); ap.add_argument('table'); ap.add_argument('test'); ap.add_argument('test_est')
    ap.add_argument('--seed', type=int, default=7); ap.add_argument('--hidden', type=int, default=32); ap.add_argument('--tau', type=float, default=0.3); ap.add_argument('--epochs', type=int, default=300); ap.add_argument('--topk', type=int, default=3)
    ap.add_argument('--export-student', default=None); ap.add_argument('--picks', default=None); ap.add_argument('--all', action='store_true')
    ap.add_argument('--phase', choices=['all', 'fwd', 'bwd'], default='all', help='one direction only: its rows, its student')
    ap.add_argument('--metrics', default=None, help='the held-out scores as JSON, the baselines of the ablation first')
    return ap.parse_args(argv)

def run(argv):
    sb = parse(argv)
    ns = FX.run([sb.table, sb.test, sb.test_est, '--seed', str(sb.seed), '--phase', sb.phase] + (['--all'] if sb.all else []), quiet=True)
    train, test, F2, evaluate = ns['train'], ns['test'], ns['F2'], ns['evaluate']
    torch.set_num_threads(1); torch.manual_seed(sb.seed)
    scores = list(ns.get('results', []))      # the baselines on the same cases: best single route, fitted cost models
    casef = S.case_features(F2); cands, cid = S.candidate_index(train); R_ = len(cands)
    Xtr_df = S.sample_table(train, casef); mu, sd_ = S.fit_scaler(Xtr_df)
    Ttr = S.label_matrix(train, Xtr_df.index, cid); M = ~np.isnan(Ttr); keep = M.any(1)
    Xt = S.to_tensor(Xtr_df, mu, sd_)[keep]; Tt = torch.tensor(np.where(M, Ttr, 0), dtype=torch.float32)[keep]; Mt = torch.tensor(M)[keep]
    net = S.fit_listnet(Xt, Tt, Mt, sb.hidden, sb.tau, sb.epochs)
    Xte_df = S.sample_table(test, casef)
    with torch.no_grad(): Sc = net(S.to_tensor(Xte_df, mu, sd_)).numpy()
    srow = {s: i for i, s in enumerate(Xte_df.index)}
    t3 = test[test['mean'].notna()].copy(); t3['score'] = (np.expm1(t3['mean'] + 1.0 * t3['sd']) * 1e-3).where(t3.pok >= 0.5)
    def run_k(K, name):
        picks = {}
        for s, g in t3.groupby('sample'):
            g = g[g.cand.isin(cid)]
            if g.empty: continue
            st = Sc[srow[s], [cid[c] for c in g.cand]]; order = np.argsort(-st)
            top = g.iloc[order[:K]] if K else g
            v = top.score.dropna()
            picks[s] = top.cand.iloc[0] if (K == 1 and not v.empty) else (top.loc[v.idxmin()].cand if not v.empty else g.loc[g.score.idxmin()].cand if g.score.notna().any() else g.cand.iloc[0])
        r = evaluate(name, picks); scores.append(r)
        print(f"{name:32s} ratio x{r['mean_ratio']:.3f} best {r['best_pct']:.1f}% within5 {r['within5']:.1f}% failing {r['failed']} ran {r['ran_ms']:.1f}/{r['ran_orc']:.1f}")
    def cascade(K):
        picks = {}
        for s, g in t3.groupby('sample'):
            h = g[g.cand.isin(cid)]
            if h.empty: continue
            order = np.argsort(-Sc[srow[s], [cid[c] for c in h.cand]], kind='stable'); top = h.iloc[order[:K]]; okr = top[top.pok >= 0.5]
            picks[s] = okr.cand.iloc[0] if len(okr) else (g.loc[g.score.idxmin()].cand if g.score.notna().any() else h.cand.iloc[0])
        return picks
    pk = cascade(sb.topk); r = evaluate(f'cascade top-{sb.topk} + forest ok', pk); scores.append(r)
    print(f"{'cascade top-%d, forest ok check' % sb.topk:32s} ratio x{r['mean_ratio']:.3f} best {r['best_pct']:.1f}% within5 {r['within5']:.1f}% failing {r['failed']} ran {r['ran_ms']:.1f}/{r['ran_orc']:.1f}")
    if sb.picks: pd.Series(pk, name='pick').rename_axis('sample').reset_index().to_csv(sb.picks, index=False)
    if sb.export_student: S.write_student(sb.export_student, net, casef, mu, sd_, sb.tau, cands); print('exported student ->', sb.export_student)
    run_k(0, 'teacher (forest, all candidates)'); run_k(1, 'student top-1, no verification'); run_k(3, 'student top-3, forest verifies'); run_k(5, 'student top-5, forest verifies')
    if sb.metrics:
        import json
        json.dump([{k: (v if isinstance(v, str) else float(v)) for k, v in x.items()} for x in scores], open(sb.metrics, 'w'), indent=1)
    print('student MACs ~', S.macs(Xt.shape[1], sb.hidden, R_), ' routes', R_)
    ns.update(dict(net=net, mu=mu, sd=sd_, cands=cands, scores=Sc)); return ns

if __name__ == '__main__': run(sys.argv[1:])
