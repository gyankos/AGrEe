"""tune_gbm_cv.py - grouped, stratified 5-fold CV INSIDE abl_train_<S> (HANDOFF.md: abl_test_<S> is never read) for the GBM in the DEPLOYED role of the experts, with the CART
experts on the SAME folds as the reference, and an Optuna (TPE) search of the GBM's hyperparameters.

Deployed role (routes.cpp experts.topk = 1; DISCREPANCIES.md "topk default 3 -> 1"): the student picks, the experts only check that its top-1 runs.  On a table without
failures that IS the student's top-1, so the experts can only add value through a VETO (cascade_real.veto): keep the student's top-1 unless a route of its top-K has
Q75_alt < Q25_top1 - m (and pok >= 0.5); then take the qualifying route with the lowest median.
   GBM   Q25 / Q50 / Q75 of ln ms (gbm_verifier.fit_predict, route categorical; its quantiles carry the training noise)
   CART  fit_expert_stack unmodified (cascade_real.cart_frame); no noise quantiles, so Q25/Q75 ~ mean -/+ 0.674 sd of the trees (cascade_real.cart_quantiles): tree disagreement
Folds: StratifiedGroupKFold on the base case (all variants of a base case in one fold), stratified by tensor family; folds.csv reports family / route shares.
Per fold, everything is trained on the fold's training part only (student = cascade_real.train_student = fit_student_stack's ListNet MLP, seed 7) and scored on its validation
part with ablation.py's metric (RealSet.score: failing picks counted separately; picks are always among the sample's measured candidates).
Fold est_ms = the table's own est_ms (fitted on all cases): it only fills the ablation prefix; no row that reads it (L0/L1) is reported, and neither model uses it.
Rows: student top1 (the bar) | CART top1+ok (deployed) | CART veto (K, m: best of a grid on the same folds) | GBM veto | GBM top3 | CART top3 | GBM all | CART all;
vetoes also report overrides and how many helped / hurt vs the student's top-1 (per-sample protocol ratio).
Optuna objective: ONE protocol metric - the mean ratio of 'GBM veto' pooled over the 5 folds; K in {3, 5} and m in [-0.3, 0.5] are searched (m < 0: overrides allowed
when the intervals overlap, towards median verification; the m >= 0 grid's best sat at its edge m = 0) with the GBM's hyperparameters.
usage: python tune_gbm_cv.py prepare --exp DIR [--suffix 9]
       python tune_gbm_cv.py eval --exp DIR [--params best.json] [--out rows.csv]
       python tune_gbm_cv.py tune --exp DIR --trials 30 [--storage J --seed W] --out best.json"""
import argparse, json, os, pickle, sys, time
import numpy as np, pandas as pd
from logds.AGREE.models.expert_stack.teacher.real_data import load_real
from logds.AGREE.models.expert_stack.trees.gbm import gbm_verifier as V
from logds.AGREE.experiments.exp1bc.reports.cascade_real import train_student, measured_logT, cart_frame, cart_quantiles, verify, veto

OBJ = 'GBM veto'; TAUS = (0.25, 0.5, 0.75); VETO_GRID = [(K, m) for K in (3, 5) for m in (-0.2, -0.1, -0.05, 0.0, 0.05, 0.1, 0.15, 0.2, 0.3, 0.5)]
VETO_KEYS = ('K', 'm')


def base_case(c): return c.split(':')[0].split('@')[0]
def family(b): return '.'.join(b.split('.')[:2]) if b.startswith('cover.') else b.split('_')[0]


def make_folds(train_csv, fd, k=5, seed=9):
    from sklearn.model_selection import StratifiedGroupKFold
    t = pd.read_csv(train_csv, low_memory=False); base = t.case.map(base_case); fam = base.map(family); os.makedirs(fd, exist_ok=True); rep = []
    ub = base.drop_duplicates(); uf = ub.map(family); rb = t.assign(base=base).drop_duplicates(['base', 'route'])
    for f, (itr, ite) in enumerate(StratifiedGroupKFold(n_splits=k, shuffle=True, random_state=seed).split(t, fam, groups=base)):
        a, b = t.iloc[itr], t.iloc[ite]; vb = set(base.iloc[ite]); assert not (set(base.iloc[itr]) & vb)
        a.to_csv(f'{fd}/tr_{f}.csv', index=False); b.to_csv(f'{fd}/va_{f}.csv', index=False); b[['case', 'route', 'want', 'thr', 'est_ms']].to_csv(f'{fd}/va_est_{f}.csv', index=False)
        inv = uf[ub.isin(vb)].value_counts().reindex(uf.unique()).fillna(0) / uf.value_counts(); rs = rb[rb.base.isin(vb)].route.value_counts().reindex(rb.route.unique()).fillna(0) / rb.route.value_counts()
        rep.append(dict(fold=f, val_base_cases=len(vb), val_base_share=round(len(vb) / len(ub), 3), val_rows=len(b), family_share_min=round(inv.min(), 3), family_share_max=round(inv.max(), 3),
                        route_share_min=round(rs.min(), 3), route_share_max=round(rs.max(), 3), routes_only_in_val=int((rs >= 1).sum()), routes_absent_from_val=int((rs <= 0).sum())))
    rep = pd.DataFrame(rep); rep.to_csv(f'{fd}/folds.csv', index=False); print(rep.to_string(index=False), flush=True)


def fold_rs(fd, f): return load_real([f'{fd}/tr_{f}.csv', f'{fd}/va_{f}.csv'], f'{fd}/va_{f}.csv', f'{fd}/va_est_{f}.csv')


def prepare(fd, k, seed=7):
    import torch; torch.set_num_threads(1)
    for f in range(k):
        t0 = time.time(); rs = fold_rs(fd, f); cid = {c: i for i, c in enumerate(rs.cands)}; gs = {s: i for i, s in enumerate(rs.test_names)}
        sc = train_student(rs.train.Xg, measured_logT(rs.train), seed=seed)(rs.test.Xg)
        t3 = cart_quantiles(cart_frame([f'{fd}/tr_{f}.csv', f'{fd}/va_{f}.csv'], f'{fd}/va_{f}.csv', f'{fd}/va_est_{f}.csv', seed))[['sample', 'cand', 'pok', 'score', 'lo', 'mid', 'hi']]
        pickle.dump(dict(sc=sc, gs=gs, cid=cid, cart=t3), open(f'{fd}/prep_{f}.pkl', 'wb')); print(f'fold {f} prepared in {time.time() - t0:.0f}s', flush=True)


def load(fd, k): return [(fold_rs(fd, f), pickle.load(open(f'{fd}/prep_{f}.pkl', 'rb'))) for f in range(k)]


def ratios(rs, name):
    return {s: min(10.0, (v[0] + 0.02) / (v[1] + 0.02)) for s, v in rs.ns['PER'][name].items()}


PS = []   # per-sample ratios of every scored row: (fold, row, K, m, sample, ratio)


def score(rs, f, name, picks, over=None, base=None, km=(None, None)):
    """one row: protocol metrics + (for a veto) overrides helped / hurt vs the student's top-1, per sample"""
    s = rs.score(name, picks); PS.extend((f, name, km[0], km[1], x, v) for x, v in ratios(rs, name).items()); r = dict(fold=f, row=name, n=s['n'], mean_ratio=s['mean_ratio'], best_pct=s['best_pct'], within5=s['within5'], failed=s['failed'])
    if over is not None:
        a, b = ratios(rs, name), base; d = np.array([a[x] - b[x] for x in over]) if over else np.zeros(0)
        r.update(overrides=len(over), helped=int((d < -1e-12).sum()), hurt=int((d > 1e-12).sum()), override_gain=float(-d.sum() / s['n']))
    return r


def student_rows(rs, f, P):
    stu = verify(P['cart'], P['sc'], P['gs'], P['cid'], 1); rs.score('student top1', stu); base = ratios(rs, 'student top1')
    rows = [score(rs, f, 'student top1', stu), score(rs, f, 'CART top1+ok', verify(P['cart'], P['sc'], P['gs'], P['cid'], 1)), score(rs, f, 'CART top3', verify(P['cart'], P['sc'], P['gs'], P['cid'], 3)),
            score(rs, f, 'CART all', V.picks_all(P['cart']))]
    return rows, base


def veto_rows(rs, f, P, frame, label, base, grid):
    out = []
    for K, m in grid:
        pk, ov = veto(frame, P['sc'], P['gs'], P['cid'], K, m); r = score(rs, f, f'{label} veto', pk, ov, base, (K, m)); r.update(K=K, m=m); out.append(r)
    return out


def gbm_frame(rs, seed=7, **hp):
    """GBM_GROUP=expert: one booster set per expert (family x direction, as the CART experts are keyed) instead of one pooled model"""
    fn = V.fit_predict_grouped if os.environ.get('GBM_GROUP') == 'expert' else V.fit_predict
    return fn(rs.ns['train'], rs.ns['test'], rs.ns['F2'], taus=TAUS, seed=seed, **hp)[0]


def pooled(df):
    rows = {}
    for r, d in df.groupby('row'):
        w = d.n / d.n.sum(); rows[r] = dict(mean_ratio=(d.mean_ratio * w).sum(), best_pct=(d.best_pct * w).sum(), within5=(d.within5 * w).sum(), failed=int(d.failed.sum()), n=int(d.n.sum()))
        if 'overrides' in d and d.overrides.notna().any(): rows[r].update(overrides=int(d.overrides.sum()), helped=int(d.helped.sum()), hurt=int(d.hurt.sum()))
    return pd.DataFrame(rows).T


def table(df):
    pf = df.pivot_table(index='row', columns='fold', values='mean_ratio'); pf.columns = [f'fold{c}' for c in pf.columns]; out = pf.join(pooled(df)); out['fold_sd'] = pf.std(1); return out


def pick_grid(df, label):
    """the (K, m) of `label veto` with the best POOLED mean ratio over the folds (one setting for all folds); also each fold's own best, as a stability check only"""
    d = df[df.row == f'{label} veto']; p = d.assign(w=d.mean_ratio * d.n).groupby(['K', 'm']).apply(lambda x: x.w.sum() / x.n.sum(), include_groups=False); K, m = p.idxmin()
    per = d.loc[d.groupby('fold').mean_ratio.idxmin(), ['fold', 'K', 'm', 'mean_ratio']]
    return (int(K), float(m)), d[(d.K == K) & (d.m == m)], per


def evaluate_all(folds, hp, gbm_km=None):
    rows, vc, vg = [], [], []
    for f, (rs, P) in enumerate(folds):
        r, base = student_rows(rs, f, P); rows += r; fr = gbm_frame(rs, **hp)
        rows += [score(rs, f, 'GBM top3', verify(fr, P['sc'], P['gs'], P['cid'], 3)), score(rs, f, 'GBM all', V.picks_all(fr))]
        vc += veto_rows(rs, f, P, P['cart'], 'CART', base, VETO_GRID); vg += veto_rows(rs, f, P, fr, 'GBM', base, [gbm_km] if gbm_km else VETO_GRID)
    vc, vg = pd.DataFrame(vc), pd.DataFrame(vg); (kc, mc), cbest, cper = pick_grid(vc, 'CART'); (kg, mg), gbest, gper = pick_grid(vg, 'GBM')
    return pd.concat([pd.DataFrame(rows), cbest, gbest], ignore_index=True), dict(CART=(kc, mc), GBM=(kg, mg)), cper, gper


def paired(ps, a, b, reps=2000, seed=0):
    """mean-ratio difference a - b on the same samples; 95% CI by a bootstrap over BASE cases (samples of one base case are correlated)"""
    w = pd.concat([ps[a].rename('a'), ps[b].rename('b')], axis=1).dropna(); w['base'] = [base_case(x.split('|')[0]) for x in w.index]
    d = (w.a - w.b).groupby(w.base).agg(['sum', 'size']); rng = np.random.default_rng(seed); i = rng.integers(0, len(d), (reps, len(d))); bs = d['sum'].values[i].sum(1) / d['size'].values[i].sum(1)
    return dict(diff=float(d['sum'].sum() / d['size'].sum()), lo=float(np.quantile(bs, .025)), hi=float(np.quantile(bs, .975)), n=len(w), better=int((w.a < w.b - 1e-12).sum()), worse=int((w.a > w.b + 1e-12).sum()))


def report_paired(km):
    P_ = pd.DataFrame(PS, columns=['fold', 'row', 'K', 'm', 'sample', 'ratio']); sel = {}
    for r, g in P_.groupby('row'):
        if r.endswith('veto'): K, m = km[r.split()[0]]; g = g[(g.K == K) & (np.isclose(g.m.astype(float), m))]
        sel[r] = g.set_index('sample').ratio
    print('\npaired mean-ratio differences (negative = first better), 95% CI by base-case bootstrap, samples better/worse:')
    for x, y in (('GBM veto', 'student top1'), ('CART veto', 'student top1'), ('GBM veto', 'CART veto'), ('GBM top3', 'student top1'), ('GBM top3', 'CART top3'), ('GBM top3', 'GBM veto'), ('GBM all', 'CART all')):
        r = paired(sel, x, y); print(f'  {x:12s} - {y:12s}  {r["diff"]:+.4f}  [{r["lo"]:+.4f}, {r["hi"]:+.4f}]  {r["better"]}/{r["worse"]} of {r["n"]}')


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('cmd', choices=['prepare', 'eval', 'tune']); ap.add_argument('--exp', required=True); ap.add_argument('--suffix', default='9'); ap.add_argument('--folds', type=int, default=5)
    ap.add_argument('--trials', type=int, default=30); ap.add_argument('--seed', type=int, default=0); ap.add_argument('--storage'); ap.add_argument('--study', default='gbm_veto_cv'); ap.add_argument('--params'); ap.add_argument('--out'); a = ap.parse_args()
    fd = f'{a.exp}/cv_{a.suffix}'; pd.set_option('display.width', 250); pd.set_option('display.precision', 4)
    if a.cmd == 'prepare': make_folds(f'{a.exp}/abl_train_{a.suffix}.csv', fd, a.folds); prepare(fd, a.folds); return
    folds = load(fd, a.folds)
    if a.cmd == 'eval':
        hp = dict(json.load(open(a.params))['params']) if a.params else {}; km = (int(hp.pop('K')), float(hp.pop('m'))) if 'K' in hp else None
        df, km_used, cper, gper = evaluate_all(folds, hp, km); print('GBM params', hp or 'module defaults', '| veto (K, m):', km_used, '(GBM: from --params)' if km else '(both: best pooled of the grid)')
        print(table(df).to_string()); report_paired(km_used); print('\nper-fold best (K, m), stability check only:\nCART\n' + cper.to_string(index=False) + '\nGBM\n' + gper.to_string(index=False))
        if a.out: df.to_csv(a.out, index=False)
        return
    import optuna
    optuna.logging.set_verbosity(optuna.logging.WARNING); storage = optuna.storages.JournalStorage(optuna.storages.journal.JournalFileBackend(a.storage)) if a.storage else None
    st = optuna.create_study(study_name=a.study, storage=storage, load_if_exists=True, direction='minimize', sampler=optuna.samplers.TPESampler(seed=a.seed, n_startup_trials=10),
                             pruner=optuna.pruners.MedianPruner(n_startup_trials=8, n_warmup_steps=1))
    if len(st.trials) == 0: st.enqueue_trial(dict(V.DEFAULTS, rounds=1500, lr=0.1, num_leaves=31, lambda_l2=1e-3, K=3, m=0.1))
    bases = [student_rows(rs, f, P)[1] for f, (rs, P) in enumerate(folds)]

    def objective(tr):
        hp = dict(rounds=tr.suggest_int('rounds', 300, 3000, step=100), lr=tr.suggest_float('lr', 0.02, 0.3, log=True), num_leaves=tr.suggest_int('num_leaves', 7, 127, log=True),
                  min_data_in_leaf=tr.suggest_int('min_data_in_leaf', 5, 100, log=True), feature_fraction=tr.suggest_float('feature_fraction', 0.5, 1.0),
                  bagging_fraction=tr.suggest_float('bagging_fraction', 0.5, 1.0), delta=tr.suggest_float('delta', 0.01, 0.3, log=True), lambda_l2=tr.suggest_float('lambda_l2', 1e-3, 10.0, log=True))
        K = tr.suggest_categorical('K', [3, 5]); m = tr.suggest_float('m', -0.3, 0.5); t0 = time.time(); rows = []
        for f, (rs, P) in enumerate(folds):
            rows += veto_rows(rs, f, P, gbm_frame(rs, **hp), 'GBM', bases[f], [(K, m)]); d = pd.DataFrame(rows); tr.report(float((d.mean_ratio * d.n).sum() / d.n.sum()), f)
            if tr.should_prune(): raise optuna.TrialPruned()
        d = pd.DataFrame(rows); v = float((d.mean_ratio * d.n).sum() / d.n.sum())
        tr.set_user_attr('per_fold', d.mean_ratio.round(4).tolist()); tr.set_user_attr('overrides', int(d.overrides.sum())); tr.set_user_attr('helped', int(d.helped.sum())); tr.set_user_attr('hurt', int(d.hurt.sum()))
        print(f'trial {tr.number:3d}  GBM veto x{v:.4f}  folds {d.mean_ratio.round(3).tolist()}  overrides {int(d.overrides.sum())} (+{int(d.helped.sum())}/-{int(d.hurt.sum())})  K={K} m={m:.3f}  {time.time() - t0:.0f}s', flush=True)
        return v

    st.optimize(objective, n_trials=a.trials)
    done = [t for t in st.trials if t.state == optuna.trial.TrialState.COMPLETE]; b = min(done, key=lambda t: t.value)
    res = dict(objective=OBJ, cv_value=b.value, attrs=b.user_attrs, params=b.params, trials_complete=len(done), trials_total=len(st.trials)); print('BEST', json.dumps(res), flush=True)
    if a.out: json.dump(res, open(a.out, 'w'), indent=1); st.trials_dataframe().to_csv(a.out.replace('.json', '') + '.trials.csv', index=False)


if __name__ == '__main__': main()
