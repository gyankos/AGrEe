"""The ablation LADDER on the REAL table, scored with ablation.py's own protocol (ratio (ms+0.02)/(best+0.02) capped at 10; a failing pick costs 10x the slowest route + 1 ms).
Rows: L0 argmin est (reproduces abl_*.md) | F per-candidate forests on the same features | N0 one network (no cost-model baseline) | N0e + cost-model baseline | N3 4-member ensemble | N5 full default config (+ gates).
Reference from abl_9.md: L3 expert stack x1.102 / 54.9% best / 94.1% within 5%.
usage (repo root, core 1): python -m logds.AGREE.experiments.exp1bc.reports.ladder_real --exp /home/claude/exp --suffix 9 [--rungs L0,F,N0,N0e,N3,N5] [--out FILE.csv]"""
import argparse, json, os, sys, time
from dataclasses import replace
import numpy as np
from logds.AGREE.models.expert_stack.teacher import meta as M
from logds.AGREE.models.expert_stack.teacher.real_data import load_real
from logds.AGREE.models.expert_stack.teacher.defaults import load_defaults
from logds.AGREE.experiments.exp1bc.reports import ladder as Ld


def row(rs, name, picks):
    s = rs.score(name, picks); per = rs.ns['PER']; d = per[list(per)[-1]]; r = np.array([min(10.0, (v[0] + 0.02) / (v[1] + 0.02)) for v in d.values()])
    return dict(rung=name, n=s['n'], mean_ratio=s['mean_ratio'], best_pct=s['best_pct'], within5=s['within5'], failed=s['failed'], p50=float(np.quantile(r, .5)), p90=float(np.quantile(r, .9)), p99=float(np.quantile(r, .99)), regret_pct=s['regret'], ran_ms=s['ran_ms'], ran_orc=s['ran_orc'])


def res_of(X, p, shape, extra=None):
    G, K = X.shape; r = Ld.as_res(X, p, extra); return r


def main(argv=None):
    ap = argparse.ArgumentParser(); ap.add_argument('--exp', default='/home/claude/exp'); ap.add_argument('--suffix', default='9'); ap.add_argument('--rungs', default='L0,F,N0,N0e,N3,N5'); ap.add_argument('--out'); ap.add_argument('--phase', default='all'); ap.add_argument('--seed', type=int, default=0); a = ap.parse_args(argv)
    import torch; torch.set_num_threads(1); import pandas as pd
    E, sf = a.exp, a.suffix; rs = load_real([f'{E}/abl_train_{sf}.csv', f'{E}/abl_test_{sf}.csv'], f'{E}/abl_test_{sf}.csv', f'{E}/abl_test_est_{sf}.csv', train_est=f'{E}/modelsAll{sf}/est.csv', phase=a.phase)
    tr, te = rs.train, rs.test; print(f'train {tr.Xg.shape[0]} queries / {len(tr.g)} rows, test {te.Xg.shape[0]} queries, K={tr.K}, features {tr.Xg.shape[1]}', flush=True)
    cfg, pol, _ = load_defaults(); cfg = replace(cfg, seed=a.seed); nog = replace(pol, cliff_max=float('inf'), tail_max=float('inf'), p_min=0.0, eta_max=float('inf')); out = []; want = a.rungs.split(','); fill = np.where(np.isfinite(te.est) & (te.est > 0), te.est, np.nan)
    def log(r): out.append(r); print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items()}, flush=True)
    if 'L0' in want: X = np.where(np.isfinite(fill), fill, 1e12); log(row(rs, 'L0 argmin est', rs.picks(Ld.as_res(X, np.ones_like(X)), pol=nog)))
    if 'F' in want:
        t0 = time.time(); X, p, _ = Ld.forest_fp(tr, te.Xg, te.est_filled()); log(row(rs, 'forests', rs.picks(Ld.as_res(X, p), pol=replace(nog, p_min=0.0)))); print('  F s', round(time.time() - t0), flush=True)
    for name, kw in (('N0', dict(Ld.RUNGS['N0'], use_est=False)), ('N0e', dict(Ld.RUNGS['N0'], use_est=True)), ('N3', dict(Ld.RUNGS['N3'], use_est=True)), ('N5', dict(Ld.RUNGS['N5'], use_est=True)), ('N3n', dict(Ld.RUNGS['N3'], use_est=False)), ('N5n', dict(Ld.RUNGS['N5'], use_est=False))):
        if name not in want: continue
        t0 = time.time(); m = M.MetaTeacher(replace(cfg, **kw)).fit(tr); r = m.predict_all(te.Xg, te.est); print(f'  {name} s', round(time.time() - t0), flush=True)
        log(row(rs, name, rs.picks(r, pol=nog)))
        if name in ('N5', 'N5n'): log(row(rs, name + ' + default gates', rs.picks(r, pol=pol))); log(row(rs, name + ' + cliff gate .10', rs.picks(r, pol=replace(nog, cliff_max=0.10))))
    if a.out: pd.DataFrame(out).to_csv(a.out, index=False)


if __name__ == '__main__': main()
