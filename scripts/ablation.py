#!/usr/bin/env python3
"""ablation.py - what each ingredient of the route decision buys, on ONE held-out set of cases.

    ablation.py <table.csv> <test.csv> <test_est.csv> [--out ablation.md] [--seed 0] [--trees 150]

table.csv     the measured table (tune_routes measure), every row incl. failures
test.csv      the held-out cases (its base cases are the test set; everything else trains)
test_est.csv  the same rows with est_ms of the installed cost models fitted on the training cases only

A sample is (case, delivered format in {dense, coo}); its candidates are the routes measured on it (a native 'any' row also counts for the route's own format), a row is a success when status == ok.
Levels (each one adds a piece of the design; the pick is always an argmin over the same candidates):
  L0  fitted cost models only                      argmin est_ms
  L1  CART dense/sparse + cost models              a CART (2 outputs) decides the representation of the winner, the cost models pick inside it
  L2  CART over the routes                         multi-output regression tree: ratio-to-best of every route from the case features (F0 old columns | F1 + equation q.* | F2 + data statistics)
  L3  expert stack                                 one expert per (algorithm, forward/backward): intermediate outputs -> kernel ms, conversion ms, ok; outer argmin over the applicable experts
Metrics: ms of the picks vs the oracle's, mean ratio to best, % best pick, % within 5% (+0.02 ms).
"""
import argparse, sys, warnings
import numpy as np, pandas as pd
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
from sklearn.model_selection import GroupKFold, cross_val_predict
warnings.filterwarnings('ignore')
ap = argparse.ArgumentParser(); ap.add_argument('table'); ap.add_argument('test'); ap.add_argument('test_est')
ap.add_argument('--out', default=None); ap.add_argument('--dump', default=None); ap.add_argument('--seed', type=int, default=0); ap.add_argument('--trees', type=int, default=150)
a = ap.parse_args()
rng = np.random.RandomState(a.seed)

F0 = ['nnz', 'nA', 'nB', 'cA', 'cB', 'out_cells', 'out_far', 'dflops', 'anumel', 'bwd', 'nsp', 'nde', 'opat']                 # what the cost models' columns describe
F1 = F0 + ['q.nops', 'q.nlabels', 'q.ncontr', 'q.out_rank', 'q.nbatch', 'q.nrep', 'k.real', 'nsh.real', 'tcells.real', 'red.real', 'ws_cells.real', 'pat_nnz', 'pat_work.real']   # + the equation
F2 = F1 + ['live.real', 'liveN.real', 'rowsNZ.real', 'P4.real', 'H2.real']                                                        # + statistics of the data (a pass over the operands)
INTERMEDIATE_OUT = ['out_nnz.real', 'out_rows.real', 'out_stored.real', 'rows_ne.real']                                              # known after the run; predicted by the expert (out_cells, out_far are exact)

def base_case(c): return c.split(':')[0].split('@')[0]
def route_info(x):
    out = 'stream' if x == 'stream.auto' else 'dense' if (x.endswith('.dense') or x == 'ndvec.einsum') else 'sparse' if (x.endswith('.coo') or x == 'spgemm.twophase') else 'native'
    p = x.split('.')
    if x.startswith('legacy.') and len(p) == 3: return out, 1, p[1]
    if x.startswith('plan.') and len(p) == 4: return out, 0, p[1] + '.' + p[2]
    return out, 0, x

tb = pd.read_csv(a.table, low_memory=False)
te = pd.read_csv(a.test, usecols=['case'], low_memory=False)
est = pd.read_csv(a.test_est, usecols=['case', 'route', 'want', 'thr', 'est_ms'], low_memory=False)
test_cases = set(te.case.map(base_case))
tb['base'] = tb.case.map(base_case); tb['test'] = tb.base.isin(test_cases)
info = {r: route_info(r) for r in tb.route.unique()}
tb['out'] = tb['r.native'].map({1: 'dense', 2: 'sparse', 3: 'rowsparse'}); tb['legacy'] = tb.route.map(lambda r: info[r][1]); tb['algo'] = tb.route.map(lambda r: info[r][2])
tb = tb[tb.route != 'stream.auto'].copy()                                                                                                    # the stream route consumes through a cursor: not a candidate for a dense/coo delivery
tb['ok'] = (tb.status == 'ok').astype(int)
tb = tb.drop(columns=['est_ms'], errors='ignore')
tb = tb.merge(est.drop_duplicates(['case', 'route', 'want', 'thr']), how='left', on=['case', 'route', 'want', 'thr'])
for c in F2 + ['thr', 'pin', 'bind_ms', 'out_conv_ms'] + INTERMEDIATE_OUT:
    if c not in tb.columns: tb[c] = 0.0
tb[F2 + ['thr', 'pin'] + INTERMEDIATE_OUT] = tb[F2 + ['thr', 'pin'] + INTERMEDIATE_OUT].fillna(0)
tb['algo_ms'] = (tb.ms - tb.out_conv_ms.fillna(0)).clip(lower=0)

# ---- delivery rows: (sample, delivered format) <- the row of that format, and the native 'any' row of a route whose own format is that one
rows = []
for want, native in (('dense', 'dense'), ('coo', 'sparse')):                                                                 # r.native: 1 dense, 2 coo, 3 row-sparse (neither: converted)
    d1 = tb[tb.want == want].copy(); d1['deliver'] = want; d1['native_row'] = 0
    d2 = tb[(tb.want == 'any') & (tb.out == native)].copy(); d2['deliver'] = want; d2['native_row'] = 1
    rows += [d1, d2]
d3 = tb[tb.want == 'any'].copy(); d3['deliver'] = 'any'; d3['native_row'] = 0; rows.append(d3)                                       # the consumer takes whatever the route computes
R = pd.concat(rows, ignore_index=True)
R['sample'] = R.case + '|' + R.deliver
R['cand'] = R.route + '@' + R.thr.astype(int).astype(str)
R = R.sort_values(['sample', 'cand', 'native_row']).drop_duplicates(['sample', 'cand'], keep='first')                                  # a delivered row wins over the native one
R['dense_out'] = R.deliver.map({'any': 0, 'dense': 1, 'coo': 2}).astype(int)                                                  # the delivery asked for, as a number

def rep_of(r): return 0 if r == 'dense' else 1          # the representation the route computes in
R['rep'] = R.out.map(rep_of)
S = R.groupby('sample')
best = R[R.ok == 1].groupby('sample').ms.min(); R['best'] = R['sample'].map(best); R = R[R.best.notna()].copy()
R['ratio'] = np.where(R.ok == 1, np.minimum(10.0, (R.ms + 0.02) / (R.best + 0.02)), np.nan)
train, test = R[~R.test], R[R.test]
print(f'{R.case.nunique()} cases ({test.base.nunique()} base cases held out), {R["sample"].nunique()} samples, {len(R)} candidate rows ({int((R.ok == 0).sum())} failures)', file=sys.stderr)

PER = {}
def evaluate(name, picks):                                                                                  # picks: sample -> chosen cand
    tot = orc = 0.0; ratios = []; exact = w5 = n = nfail = 0
    for s, g in test.groupby('sample'):
        c = picks.get(s)
        if c is None: continue
        row = g[g.cand == c]
        if row.empty or row.ok.iloc[0] == 0: ms = float(g.ms.max()) * 10 + 1.0; nfail += 1               # a pick that fails costs 10x the slowest route that ran, + 1 ms
        else: ms = float(row.ms.iloc[0])
        PER.setdefault(name.split(' (')[0].split(':')[0][:40] + ('' if 'F' not in name else name[name.index('(') + 1:name.index('(') + 3]), {})[s] = (ms, float(g.best.iloc[0]), c, float(g.out_cells.iloc[0]) if 'out_cells' in g else 0)
        b = float(g.best.iloc[0]); n += 1; tot += ms; orc += b; ratios.append(min(10.0, (ms + 0.02) / (b + 0.02))); exact += ms <= b * 1.0000001; w5 += ms <= 1.05 * b + 0.02
    return dict(level=name, n=n, picked_ms=tot, oracle_ms=orc, regret=100 * (tot / orc - 1), mean_ratio=float(np.mean(ratios)), best_pct=100 * exact / n, within5=100 * w5 / n, failed=nfail)

def argmin_by(df, col):
    d = df[df[col].notna()]
    return d.loc[d.groupby('sample')[col].idxmin()].set_index('sample').cand.to_dict()

results = []
# ---- single best route (the constant)
cnt = test.groupby('cand').apply(lambda g: g[g.ok == 1].sample.nunique() if hasattr(g, 'sample') else 0) if False else None
cover = test.groupby('cand')['sample'].nunique(); full = cover[cover >= 0.9 * test['sample'].nunique()].index
tot = {c: test[(test.cand == c)].ms.sum() for c in full}
if tot:
    cbest = min(tot, key=tot.get); results.append(evaluate(f'constant: best single route ({cbest})', {s: cbest for s in test['sample'].unique()}))
# ---- L0
test_e = test.copy(); test_e['pred'] = test_e.est_ms
results.append(evaluate('L0 fitted cost models (argmin est_ms)', argmin_by(test_e, 'pred')))

# ---- sample matrices for the CARTs: one row per sample, ratio per route (unavailable / failed = the sample's worst finite ratio, as the route tree does)
def sample_matrix(df, feats, cands):
    X, Y, names = [], [], []
    for s, g in df.groupby('sample'):
        x = g.iloc[0]; X.append([x[f] for f in feats] + [x.dense_out]); names.append(s)
        r = g.drop_duplicates('cand').set_index('cand').ratio.reindex(cands)
        worst = np.nanmax(r.values) if np.isfinite(r.values).any() else 10.0
        Y.append(r.fillna(worst).values)
    return np.array(X, float), np.array(Y, float), names

cands = sorted(train.cand.unique())
def group_of(names): return [base_case(n.split('|')[0]) for n in names]
def fit_tree(Xt, Yt, groups, grid=((4, 4), (6, 4), (8, 4), (10, 4), (12, 2), (None, 1), (None, 4), (8, 8))):
    best, bp = 1e18, None
    gkf = GroupKFold(n_splits=5)
    for depth, leaf in grid:
        sc = 0
        for tr, va in gkf.split(Xt, Yt, groups):
            m = DecisionTreeRegressor(max_depth=depth, min_samples_leaf=leaf, random_state=a.seed).fit(Xt[tr], Yt[tr])
            p = m.predict(Xt[va]); sc += np.mean(Yt[va][np.arange(len(va)), p.argmin(1)])
        if sc < best: best, bp = sc, (depth, leaf)
    return DecisionTreeRegressor(max_depth=bp[0], min_samples_leaf=bp[1], random_state=a.seed).fit(Xt, Yt), bp

# ---- L1: CART decides the representation (dense-computing vs sparse-computing winner), the cost models pick inside it
def rep_matrix(df, feats):
    X, Y, names = [], [], []
    for s, g in df.groupby('sample'):
        x = g.iloc[0]; X.append([x[f] for f in feats] + [x.dense_out]); names.append(s)
        row = []
        for rp in (0, 1):
            m = g[(g.rep != 1 - rp) & (g.ok == 1)] if rp == 0 else g[(g.rep == 1) & (g.ok == 1)]
            row.append(m.ratio.min() if len(m) else 10.0)
        Y.append(row)
    return np.array(X, float), np.array(Y, float), names
for fname, feats in (('F0', F0), ('F2', F2)):
    Xt, Yt, nt = rep_matrix(train, feats); m, bp = fit_tree(Xt, Yt, group_of(nt), grid=((2, 4), (3, 4), (4, 4), (6, 4), (8, 4), (None, 2)))
    Xe, _, ne = rep_matrix(test, feats); choose = dict(zip(ne, m.predict(Xe).argmin(1)))
    picks = {}
    for s, g in test_e.groupby('sample'):
        want_rep = choose[s]; sub = g[(g.rep == 1) if want_rep == 1 else (g.rep != 1)]                    # rep 0 = dense-computing, 2 = native (undecided): counted with dense
        sub = sub if sub['est_ms'].notna().any() else g
        c = argmin_by(sub, 'est_ms').get(s) or argmin_by(g, 'est_ms').get(s)
        if c: picks[s] = c
    results.append(evaluate(f'L1 CART dense/sparse ({fname}, depth {bp[0]}) + cost models', picks))

# ---- L2: CART over the routes
for fname, feats in (('F0', F0), ('F1', F1), ('F2', F2)):
    Xt, Yt, nt = sample_matrix(train, feats, cands); m, bp = fit_tree(Xt, Yt, group_of(nt))
    Xe, _, ne = sample_matrix(test, feats, cands); P = m.predict(Xe)
    picks = {}
    for i, s in enumerate(ne):
        avail = set(test[test['sample'] == s].cand)
        order = [cands[j] for j in np.argsort(P[i]) if cands[j] in avail]
        if order: picks[s] = order[0]
    results.append(evaluate(f'L2 CART over routes ({fname}, depth {bp[0]}, leaf {bp[1]})', picks))

# ---- L3: expert stack. One expert per (algorithm, forward/backward); delivered format, representation and configuration are INPUTS
def expert_inputs(df):
    X = df[F2 + ['thr', 'pin', 'legacy', 'dense_out', 'nnzN']].copy()                                       # nA, nB are in F0
    X['native_row'] = df.native_row.values; X['rep'] = df.rep.values
    return X
for c in ('nnzN',):
    if c not in R.columns: R[c] = 0.0
R[['nnzN', 'nA', 'nB']] = R[['nnzN', 'nA', 'nB']].fillna(0)
train, test = R[~R.test].copy(), R[R.test].copy()
Xtr, Xte = expert_inputs(train), expert_inputs(test)
train['key'] = train.algo + '|' + train.bwd.astype(int).astype(str); test['key'] = test.algo + '|' + test.bwd.astype(int).astype(str)
def lg(v): return np.log1p(np.maximum(v, 0) * 1e3)                                                           # microseconds, log
def rf(): return RandomForestRegressor(n_estimators=a.trees, min_samples_leaf=1, max_features=0.6, n_jobs=1, random_state=a.seed)
pred = pd.Series(np.nan, index=test.index); sa_s = pd.Series(0.0, index=test.index); pa_s = pd.Series(0.0, index=test.index); pc_s = pd.Series(0.0, index=test.index); pok = pd.Series(1.0, index=test.index)
sizes = {}
for key, g in train.groupby('key'):
    idx_te = test.index[test.key == key]
    if len(idx_te) == 0: continue
    X = Xtr.loc[g.index]; gr = g.base.values; sizes[key] = len(g)
    okm = (g.ok == 1).values
    # stage 1: intermediate outputs (known after the run) from the inputs, out-of-fold on the training rows
    inter_tr = np.zeros((len(g), len(INTERMEDIATE_OUT))); inter_te = np.zeros((len(idx_te), len(INTERMEDIATE_OUT)))
    if okm.sum() >= 6:
        nf = min(3, len(set(gr[okm])))
        for j, c in enumerate(INTERMEDIATE_OUT):
            y = np.log1p(np.maximum(g[c].values, 0))
            if nf >= 2: inter_tr[okm, j] = cross_val_predict(rf(), X[okm], y[okm], groups=gr[okm], cv=GroupKFold(n_splits=nf))
            m = rf().fit(X[okm], y[okm]); inter_te[:, j] = m.predict(Xte.loc[idx_te])
            if not okm.all(): inter_tr[~okm, j] = m.predict(X[~okm])
    X2 = np.hstack([X.values, inter_tr]); X2te = np.hstack([Xte.loc[idx_te].values, inter_te])
    # stage 2: kernel ms and conversion ms (ok rows only), ok (all rows)
    if okm.sum() >= 1:
        ya, yc = lg(g.algo_ms.values), lg(g.out_conv_ms.fillna(0).values)
        sa = np.zeros(len(idx_te))
        if okm.sum() >= 2:
            ma = rf().fit(X2[okm], ya[okm]); pa = ma.predict(X2te); pc = rf().fit(X2[okm], yc[okm]).predict(X2te)
            sa = np.std([t.predict(X2te) for t in ma.estimators_], axis=0)                                   # spread of the trees = how sure the expert is of its kernel time
        else: pa, pc = np.full(len(idx_te), ya[okm][0]), np.full(len(idx_te), yc[okm][0])
        tot = (np.expm1(pa) + np.expm1(pc)) * 1e-3
        pred.loc[idx_te] = tot; sa_s.loc[idx_te] = sa; pa_s.loc[idx_te] = pa; pc_s.loc[idx_te] = pc
    if len(set(okm)) == 2:
        pok.loc[idx_te] = RandomForestClassifier(n_estimators=a.trees, min_samples_leaf=1, class_weight='balanced', n_jobs=1, random_state=a.seed).fit(X2, okm).predict_proba(X2te)[:, 1]
test['pred'] = pred; test['pok'] = pok; test['sa'] = sa_s; test['pa'] = pa_s; test['pc'] = pc_s
# an expert that never saw this algorithm/phase (no training rows) has no prediction: it cannot be chosen; its absence is counted
missing = int(test.pred.isna().sum())
t3 = test[test.pred.notna()].copy(); t3['score'] = t3.pred.where(t3.pok >= 0.5, np.inf)
t3.loc[~np.isfinite(t3.score), 'score'] = np.nan
picks = argmin_by(t3, 'score')
for s, g in test.groupby('sample'):                                                                          # no expert says ok: the least risky one
    if s not in picks and g.pred.notna().any(): picks[s] = g.loc[g.pok.idxmax()].cand
results.append(evaluate(f'L3 expert stack ({len(sizes)} experts; {missing} test rows without an expert)', picks))
# L3 without the OK head / without the intermediates (what each stage buys)
t4 = test[test.pred.notna()].copy(); results.append(evaluate('L3 without the ok head', argmin_by(t4, 'pred')))

# risk-aware outer argmin: the expert's kernel time at `lam` standard deviations of its trees above the mean (the minimum over many noisy predictions is biased low: the winner's curse)
for lam in (1.0, 2.0):
    t5 = t3.copy(); t5['score'] = (np.expm1(t5.pa + lam * t5.sa) + np.expm1(t5.pc)) * 1e-3
    t5.loc[t5.pok < 0.5, 'score'] = np.nan
    pk = argmin_by(t5, 'score')
    for s_, g in test.groupby('sample'):
        if s_ not in pk and g.pred.notna().any(): pk[s_] = g.loc[g.pok.idxmax()].cand
    results.append(evaluate(f'L3 expert stack, risk-aware (lambda {lam:g})', pk))
df = pd.DataFrame(results)
pd.set_option('display.width', 250); pd.set_option('display.max_colwidth', 90)
print(df.round(3).to_string(index=False))
if a.out:
    with open(a.out, 'w') as f:
        f.write('| level | samples | picked ms | oracle ms | regret | mean ratio | best pick | within 5% | failing picks |\n|---|---|---|---|---|---|---|---|---|\n')
        for r in results: f.write(f"| {r['level']} | {r['n']} | {r['picked_ms']:.1f} | {r['oracle_ms']:.1f} | {r['regret']:+.1f}% | x{r['mean_ratio']:.3f} | {r['best_pct']:.1f}% | {r['within5']:.1f}% | {r['failed']} |\n")
    print('->', a.out)
if a.dump:
    pd.DataFrame([(lv, smp, *v) for lv, d in PER.items() for smp, v in d.items()], columns=['level', 'sample', 'ms', 'best', 'pick', 'out_cells']).to_csv(a.dump, index=False)
small = sorted(sizes.items(), key=lambda kv: kv[1])[:5]
print('smallest experts (rows):', small, '| median rows per expert:', int(np.median(list(sizes.values()))))
