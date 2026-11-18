"""ForeSum cascade on the REAL table with the experts REPLACED: same student (tiny MLP over all candidates, ListNet, as python/logds/AGREE/models/student/student_stack.py), same top-K shortlist, same split and metric (ablation.py).
Verification stage (what the experts do in L3): the shortlist is ranked by
   experts   the project's forest experts: score = expm1(mean + 1.0 sd), candidate must have pok >= 0.5   (python/logds/AGREE/models/expert_stack/trees/cart/expert_stack.py, executed unmodified -> the reference)
   teacher   the new teacher's median X, candidate must have p >= p_min
   gbm       boosted censored-quantile experts (gbm_verifier.py: ONE LightGBM over all candidate rows, route as a categorical feature): score = exp(q_tau), default the
             median, candidate must have pok >= 0.5; the same rule as `experts` (only the model changes).  Hyperparameters from tune_gbm_cv.py (--gbm-params best.json),
             tuned by grouped CV inside the training split only.
Student targets: measured times (as in student_stack) or the TEACHER's predicted times (offline distillation, measured-candidate mask kept).
usage (repo root, core 1): python -m logds.AGREE.experiments.exp1bc.reports.cascade_real [--topk 1,3,5] [--teacher N0|N5n] [--gbm-params best.json] [--gbm-tau 0.5] [--no-gbm] [--out FILE.csv]"""
import argparse, contextlib, io, os, sys
from dataclasses import replace
import numpy as np, pandas as pd
from logds.AGREE.models.expert_stack.teacher import meta as M
from logds.AGREE.experiments.exp1bc.reports import ladder as Ld
from logds.AGREE.models.expert_stack.trees.gbm import gbm_censored as G, gbm_verifier as V
from logds.AGREE.models.expert_stack.teacher.real_data import load_real
from logds.AGREE.models.expert_stack.teacher.defaults import load_defaults
from logds.AGREE.experiments.exp1bc.reports.ladder_real import row as score_row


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


def cart_frame(tables, test_csv, test_est, seed):
    """expert_stack.py (the CART forest experts) executed unmodified on concat(tables), evaluated on test_csv -> its test frame with mean / sd / pok and score = expm1(mean + 1.0 sd) / 1000 where pok >= 0.5"""
    tbl = pd.concat([pd.read_csv(p, low_memory=False) for p in tables], ignore_index=True); tmp = f'/tmp/_cascade_table_{os.getpid()}.csv'; tbl.to_csv(tmp, index=False); here = os.path.dirname(__import__('importlib.util').util.find_spec('logds.AGREE.models.expert_stack.trees.cart.expert_stack').origin)
    old = sys.argv; sys.argv = ['expert_stack.py', tmp, test_csv, test_est, '--seed', str(seed), '--phase', 'all']; ns = {'__name__': 'expert_stack_exec', '__file__': os.path.join(here, 'expert_stack.py')}
    try:
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()): exec(compile(open(os.path.join(here, 'expert_stack.py')).read(), 'expert_stack.py', 'exec'), ns)
    finally: sys.argv = old; os.unlink(tmp)
    t3 = ns['test']; t3 = t3[t3['mean'].notna()].copy(); t3['score'] = (np.expm1(t3['mean'] + 1.0 * t3['sd']) * 1e-3).where(t3.pok >= 0.5); return t3


def verify(frame, sc, gs, cid, K):
    """the experts' verification rule on a frame with sample, cand, pok, score (score NaN where pok < 0.5): top-1 if it passes the gate, else the best-scored gated candidate of the
    shortlist, else the best-scored candidate of the sample, else the student's first"""
    picks = {}
    for s, g in frame.groupby('sample'):
        h = g[g.cand.isin(cid)]
        if h.empty or s not in gs: continue
        ci = [cid[c] for c in h.cand]; order = np.argsort(-sc[gs[s], ci], kind='stable'); top = h.iloc[order[:K]]
        ok = top[top.pok >= 0.5]; picks[s] = ok.cand.iloc[0] if (K == 1 and len(ok)) else (top.loc[ok.score.idxmin()].cand if len(ok) else (g.loc[g.score.idxmin()].cand if g.score.notna().any() else h.cand.iloc[0]))
    return picks


def veto(frame, sc, gs, cid, K, m):
    """the deployed role (experts.topk = 1) with a veto: keep the student's top-1 unless a route of its top-K (pok >= 0.5) has hi_alt < lo_top1 - m, then take the qualifying route with
    the lowest mid.  frame: sample, cand, pok, score, lo, mid, hi (log-time quantiles, e.g. Q25 / Q50 / Q75).  The top-1 failing its ok check -> verify(K=1)'s fallback.
    Returns (picks, overridden samples)."""
    picks, over = {}, set()
    for s, g in frame.groupby('sample'):
        h = g[g.cand.isin(cid)]
        if h.empty or s not in gs: continue
        top = h.iloc[np.argsort(-sc[gs[s], [cid[c] for c in h.cand]], kind='stable')[:K]]; t1 = top.iloc[0]
        if t1.pok < 0.5: picks[s] = g.loc[g.score.idxmin()].cand if g.score.notna().any() else t1.cand; continue
        alt = top.iloc[1:]; alt = alt[(alt.pok >= 0.5) & (alt.hi < t1.lo - m)]
        if len(alt): picks[s] = alt.loc[alt.mid.idxmin()].cand; over.add(s)
        else: picks[s] = t1.cand
    return picks, over


def cart_quantiles(t3, z=0.674):
    """CART has no noise quantiles: Q25 / Q75 ~ mean -/+ z * sd of its trees (log1p(1000 ms)), i.e. tree disagreement, not run-to-run spread"""
    return t3.assign(lo=t3['mean'] - z * t3['sd'], mid=t3['mean'], hi=t3['mean'] + z * t3['sd'])


def main(argv=None):
    ap = argparse.ArgumentParser(); ap.add_argument('--exp', default='/home/claude/exp'); ap.add_argument('--suffix', default='9'); ap.add_argument('--topk', default='1,3,5'); ap.add_argument('--teacher', default='N0'); ap.add_argument('--seed', type=int, default=7); ap.add_argument('--out'); ap.add_argument('--p-min', type=float, default=0.5)
    ap.add_argument('--gbm-params', help='tune_gbm_cv.py output (its "params"); module defaults when absent'); ap.add_argument('--gbm-tau', type=float, default=0.5); ap.add_argument('--no-gbm', action='store_true')
    ap.add_argument('--cart-veto', default='5,-0.1', help='K,m of the CART veto (tune_gbm_cv.py eval: best pooled of its grid)'); a = ap.parse_args(argv)
    import torch; torch.set_num_threads(1)
    E, sf = a.exp, a.suffix; trc, tec, tes = f'{E}/abl_train_{sf}.csv', f'{E}/abl_test_{sf}.csv', f'{E}/abl_test_est_{sf}.csv'
    tre = f'{E}/modelsAll{sf}/est.csv'; rs = load_real([trc, tec], tec, tes, train_est=tre if os.path.exists(tre) else None); tr, te = rs.train, rs.test; cands = rs.cands   # train est: only a teacher with use_est would read it (this one does not)
    # reference experts: expert_stack.py executed unmodified on the same table (its own `test` frame carries mean / sd / pok per (sample, cand))
    t3 = cart_frame([trc, tec], tec, tes, a.seed); print('experts: pick over ALL candidates', flush=True)
    # boosted verifier (trained on the training split only)
    gb = None
    if not a.no_gbm:
        import json; hp = dict(json.load(open(a.gbm_params))['params']) if a.gbm_params else {}; gkm = (int(hp.pop('K', 3)), float(hp.pop('m', 0.0)))
        gb, info = V.fit_predict(rs.ns['train'], rs.ns['test'], rs.ns['F2'], taus=(0.25, 0.5, 0.75), score_tau=a.gbm_tau, seed=a.seed, **hp); print('gbm verifier', {**info, **hp, 'veto K, m': gkm}, flush=True)
    # new teacher (trained on the training split only)
    cfg, pol, _ = load_defaults(); kw = dict(Ld.RUNGS['N0'] if a.teacher == 'N0' else Ld.RUNGS['N5'], use_est=False); m = M.MetaTeacher(replace(cfg, seed=0, **kw)).fit(tr)
    rt = m.predict_all(te.Xg, te.est); rtr = m.predict_all(tr.Xg, tr.est); name = {n: i for i, n in enumerate(rs.test_names)}; cid = {c: i for i, c in enumerate(cands)}
    out = []; log = lambda r: (out.append(r), print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items() if k in ('rung', 'mean_ratio', 'best_pct', 'within5', 'p90', 'p99', 'regret_pct', 'failed')}, flush=True))
    # students: measured targets vs teacher-distilled targets (teacher's predicted time on the MEASURED candidates of each training query)
    ovs = {}; Tm = measured_logT(tr); Td = np.where(np.isfinite(Tm), np.log(rtr['X']), np.nan); students = {'S(measured)': train_student(tr.Xg, Tm, seed=a.seed), 'S(distilled)': train_student(tr.Xg, Td, seed=a.seed)}
    gs = {s: i for i, s in enumerate(rs.test_names)}
    for sname, S in students.items():
        sc = S(te.Xg)
        if sname == 'S(measured)':   # the deployed role (experts.topk = 1) and the vetoes; K, m chosen by tune_gbm_cv.py on the training split's folds
            log(score_row(rs, f'{sname} top1 + CART ok (deployed)', verify(t3, sc, gs, cid, 1)))
            ck, cm = (int(v) if i == 0 else float(v) for i, v in enumerate(a.cart_veto.split(','))); pk, ov = veto(cart_quantiles(t3), sc, gs, cid, ck, cm); r = score_row(rs, f'{sname} CART veto (K{ck} m{cm:+.3f})', pk); r['overrides'] = len(ov); log(r); ovs[r['rung']] = ov
            if gb is not None: pk, ov = veto(gb, sc, gs, cid, *gkm); r = score_row(rs, f'{sname} GBM veto (K{gkm[0]} m{gkm[1]:+.3f})', pk); r['overrides'] = len(ov); log(r); ovs[r['rung']] = ov
        for K in [int(k) for k in a.topk.split(',')]:
            for vname in ('experts', 'teacher') + (('gbm',) if gb is not None else ()):
                if vname in ('experts', 'gbm'): picks = verify(t3 if vname == 'experts' else gb, sc, gs, cid, K)
                else:
                    picks = {}
                    for s, g in t3.groupby('sample'):
                        h = g[g.cand.isin(cid)]
                        if h.empty or s not in gs: continue
                        ci = [cid[c] for c in h.cand]; order = np.argsort(-sc[gs[s], ci], kind='stable'); top = h.iloc[order[:K]]
                        x = rt['X'][gs[s], [cid[c] for c in top.cand]]; p = rt['p'][gs[s], [cid[c] for c in top.cand]]; ok = p >= a.p_min; idx = np.flatnonzero(ok) if ok.any() else np.arange(len(top)); picks[s] = top.cand.iloc[idx[np.argmin(x[idx])]]
                r = score_row(rs, f'{sname} top{K} + {vname}', picks); log(r)
    # references without the student
    picks = rs.picks(rt, pol=replace(pol, cliff_max=float('inf'), tail_max=float('inf'), p_min=0.0, eta_max=float('inf'))); log(score_row(rs, f'teacher over ALL candidates ({a.teacher})', picks))
    pk = {s: g.loc[g.score.idxmin()].cand for s, g in t3.groupby('sample') if g.score.notna().any()}; log(score_row(rs, 'experts over ALL candidates (L3)', pk))
    if gb is not None: log(score_row(rs, f'gbm over ALL candidates (q{int(round(100 * a.gbm_tau))})', V.picks_all(gb)))
    # overrides of each veto vs the student's top-1, helped / hurt by the per-sample protocol ratio
    per = rs.ns['PER']; base = per.get('S(measured) top1 + CART ok')
    for name, ov in ovs.items():
        d = per[name.split(' (')[0].split(':')[0][:40] + ('' if 'F' not in name else name[name.index('(') + 1:name.index('(') + 3])]; rt_ = lambda v: min(10.0, (v[0] + 0.02) / (v[1] + 0.02))
        x = np.array([rt_(d[s]) - rt_(base[s]) for s in ov]) if ov else np.zeros(0); print(f'{name}: overrides {len(ov)}, helped {int((x < -1e-12).sum())}, hurt {int((x > 1e-12).sum())}, net mean-ratio change {x.sum() / len(base):+.4f}', flush=True)
    if a.out: pd.DataFrame(out).to_csv(a.out, index=False)


if __name__ == '__main__': main()
