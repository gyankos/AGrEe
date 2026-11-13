"""ForeSum cascade on the REAL table with the experts REPLACED: same student (tiny MLP over all candidates, ListNet, as scripts/student_stack.py), same top-K shortlist, same split and metric (ablation.py).
Verification stage (what the experts do in L3): the shortlist is ranked by
   experts   the project's forest experts: score = expm1(mean + 1.0 sd), candidate must have pok >= 0.5   (scripts/expert_stack.py, executed unmodified -> the reference)
   teacher   the new teacher's median X, candidate must have p >= p_min
Student targets: measured times (as in student_stack) or the TEACHER's predicted times (offline distillation, measured-candidate mask kept).
usage (repo root, core 1): python -m scripts.metaexpert.cascade_real [--topk 1,3,5] [--teacher N0|N5n] [--out FILE.csv]"""
import argparse, contextlib, io, os, sys
from dataclasses import replace
import numpy as np, pandas as pd
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from metaexpert import meta as M, ladder as Ld
from metaexpert.real_data import load_real
from metaexpert.defaults import load_defaults
from metaexpert.ladder_real import row as score_row


def train_student(Xtr, Ttr, hidden=32, tau=0.3, epochs=300, seed=7):
    import torch, torch.nn as nn
    torch.manual_seed(seed); xv = np.sign(Xtr) * np.log1p(np.abs(Xtr)); mu, sd = xv.mean(0), xv.std(0) + 1e-6; Mk = ~np.isnan(Ttr); keep = Mk.any(1)
    f = lambda x: torch.tensor((np.sign(x) * np.log1p(np.abs(x)) - mu) / sd, dtype=torch.float32)
    Xt = f(Xtr)[keep]; Tt = torch.tensor(np.where(Mk, Ttr, 0), dtype=torch.float32)[keep]; Mt = torch.tensor(Mk)[keep]; K = Ttr.shape[1]
    net = nn.Sequential(nn.Linear(Xt.shape[1], hidden), nn.SiLU(), nn.Linear(hidden, hidden), nn.SiLU(), nn.Linear(hidden, K)); opt = torch.optim.AdamW(net.parameters(), 3e-3, weight_decay=1e-4)
    tgt = torch.softmax(torch.where(Mt, -Tt / tau, torch.tensor(-1e9)), 1)
    for ep in range(epochs):
        perm = torch.randperm(len(Xt))
        for i in range(0, len(Xt), 128):
            j = perm[i:i + 128]; lp = torch.log_softmax(net(Xt[j]).masked_fill(~Mt[j], -1e9), 1); loss = -(tgt[j] * lp).sum(1).mean(); opt.zero_grad(); loss.backward(); opt.step()
    return lambda x: net(f(x)).detach().numpy()


def measured_logT(obs):
    T = np.full((obs.Xg.shape[0], obs.K), np.nan); ok = obs.status == M.OK; T[obs.g[ok], obs.a[ok]] = np.log(np.maximum(obs.t[ok], 1e-6)); return T


def main(argv=None):
    ap = argparse.ArgumentParser(); ap.add_argument('--exp', default='/home/claude/exp'); ap.add_argument('--suffix', default='9'); ap.add_argument('--topk', default='1,3,5'); ap.add_argument('--teacher', default='N0'); ap.add_argument('--seed', type=int, default=7); ap.add_argument('--out'); ap.add_argument('--p-min', type=float, default=0.5); a = ap.parse_args(argv)
    import torch; torch.set_num_threads(1)
    E, sf = a.exp, a.suffix; trc, tec, tes = f'{E}/abl_train_{sf}.csv', f'{E}/abl_test_{sf}.csv', f'{E}/abl_test_est_{sf}.csv'
    rs = load_real([trc, tec], tec, tes, train_est=f'{E}/modelsAll{sf}/est.csv'); tr, te = rs.train, rs.test; cands = rs.cands
    # reference experts: expert_stack.py executed unmodified on the same table (its own `test` frame carries mean / sd / pok per (sample, cand))
    tbl = pd.concat([pd.read_csv(p, low_memory=False) for p in (trc, tec)], ignore_index=True); tmp = '/tmp/_cascade_table.csv'; tbl.to_csv(tmp, index=False); here = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')
    old = sys.argv; sys.argv = ['expert_stack.py', tmp, tec, tes, '--seed', str(a.seed), '--phase', 'all']; ns = {'__name__': 'expert_stack_exec', '__file__': os.path.join(here, 'expert_stack.py')}
    with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()): exec(compile(open(os.path.join(here, 'expert_stack.py')).read(), 'expert_stack.py', 'exec'), ns)
    sys.argv = old; t3 = ns['test']; t3 = t3[t3['mean'].notna()].copy(); t3['score'] = (np.expm1(t3['mean'] + 1.0 * t3['sd']) * 1e-3).where(t3.pok >= 0.5); print('experts: pick over ALL candidates', flush=True)
    # new teacher (trained on the training split only)
    cfg, pol, _ = load_defaults(); kw = dict(Ld.RUNGS['N0'] if a.teacher == 'N0' else Ld.RUNGS['N5'], use_est=False); m = M.MetaTeacher(replace(cfg, seed=0, **kw)).fit(tr)
    rt = m.predict_all(te.Xg, te.est); rtr = m.predict_all(tr.Xg, tr.est); name = {n: i for i, n in enumerate(rs.test_names)}; cid = {c: i for i, c in enumerate(cands)}
    out = []; log = lambda r: (out.append(r), print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items() if k in ('rung', 'mean_ratio', 'best_pct', 'within5', 'p90', 'p99', 'regret_pct', 'failed')}, flush=True))
    # students: measured targets vs teacher-distilled targets (teacher's predicted time on the MEASURED candidates of each training query)
    Tm = measured_logT(tr); Td = np.where(np.isfinite(Tm), np.log(rtr['X']), np.nan); students = {'S(measured)': train_student(tr.Xg, Tm, seed=a.seed), 'S(distilled)': train_student(tr.Xg, Td, seed=a.seed)}
    gs = {s: i for i, s in enumerate(rs.test_names)}
    for sname, S in students.items():
        sc = S(te.Xg)
        for K in [int(k) for k in a.topk.split(',')]:
            for vname in ('experts', 'teacher'):
                picks = {}
                for s, g in t3.groupby('sample'):
                    h = g[g.cand.isin(cid)]
                    if h.empty or s not in gs: continue
                    ci = [cid[c] for c in h.cand]; order = np.argsort(-sc[gs[s], ci], kind='stable'); top = h.iloc[order[:K]]
                    if vname == 'experts': ok = top[top.pok >= 0.5]; picks[s] = ok.cand.iloc[0] if (K == 1 and len(ok)) else (top.loc[ok.score.idxmin()].cand if len(ok) else (g.loc[g.score.idxmin()].cand if g.score.notna().any() else h.cand.iloc[0]))
                    else:
                        x = rt['X'][gs[s], [cid[c] for c in top.cand]]; p = rt['p'][gs[s], [cid[c] for c in top.cand]]; ok = p >= a.p_min; idx = np.flatnonzero(ok) if ok.any() else np.arange(len(top)); picks[s] = top.cand.iloc[idx[np.argmin(x[idx])]]
                r = score_row(rs, f'{sname} top{K} + {vname}', picks); log(r)
    # references without the student
    picks = rs.picks(rt, pol=replace(pol, cliff_max=float('inf'), tail_max=float('inf'), p_min=0.0, eta_max=float('inf'))); log(score_row(rs, f'teacher over ALL candidates ({a.teacher})', picks))
    pk = {s: g.loc[g.score.idxmin()].cand for s, g in t3.groupby('sample') if g.score.notna().any()}; log(score_row(rs, 'experts over ALL candidates (L3)', pk))
    if a.out: pd.DataFrame(out).to_csv(a.out, index=False)


if __name__ == '__main__': main()
