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
from sklearn.linear_model import Ridge
warnings.filterwarnings('ignore')
ap = argparse.ArgumentParser(); ap.add_argument('table'); ap.add_argument('test'); ap.add_argument('test_est')
ap.add_argument('--phase', choices=['all', 'fwd', 'bwd'], default='all', help='train and evaluate on ONE direction only (the forward and the backward small models are independent)'); ap.add_argument('--out', default=None); ap.add_argument('--dump', default=None); ap.add_argument('--student', type=int, default=0, help='hidden width of the distilled student (0: off)'); ap.add_argument('--student-out', default=None); ap.add_argument('--seed', type=int, default=0); ap.add_argument('--trees', type=int, default=150)
a = ap.parse_args()
rng = np.random.RandomState(a.seed)

F0 = ['nnz', 'nA', 'nB', 'cA', 'cB', 'out_cells', 'out_far', 'dflops', 'anumel', 'bwd', 'nsp', 'nde', 'opat']                 # what the cost models' columns describe
F1 = F0 + ['q.nops', 'q.nlabels', 'q.ncontr', 'q.out_rank', 'q.nbatch', 'q.nrep', 'k.real', 'nsh.real', 'tcells.real', 'red.real', 'ws_cells.real', 'pat_nnz', 'pat_work.real']   # + the equation
F2 = F1 + ['live.real', 'liveN.real', 'rowsNZ.real', 'P4.real', 'H2.real']                                                        # + statistics of the data (a pass over the operands)
if a.phase == 'bwd': F2 = F2 + ['pat_ratio', 'pat_rows']   # the backward direction also sees the fill and the stored cells per row of the output pattern (0 for a backward case without a pattern); the forward models are unchanged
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
tb = tb[tb.route != 'stream.auto'].copy()
if a.phase != 'all': tb = tb[tb.bwd == (1 if a.phase == 'bwd' else 0)].copy()   # one direction: its rows only                                                                                                    # the stream route consumes through a cursor: not a candidate for a dense/coo delivery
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
    tot = orc = 0.0; ratios = []; exact = w5 = n = nfail = 0; ran_ms = ran_orc = 0.0
    for s, g in test.groupby('sample'):
        c = picks.get(s)
        if c is None: continue
        row = g[g.cand == c]; failed_pick = False
        if row.empty or row.ok.iloc[0] == 0: ms = float(g.ms.max()) * 10 + 1.0; nfail += 1; failed_pick = True               # a pick that fails costs 10x the slowest route that ran, + 1 ms
        else: ms = float(row.ms.iloc[0])
        PER.setdefault(name.split(' (')[0].split(':')[0][:40] + ('' if 'F' not in name else name[name.index('(') + 1:name.index('(') + 3]), {})[s] = (ms, float(g.best.iloc[0]), c, float(g.out_cells.iloc[0]) if 'out_cells' in g else 0, int(failed_pick))
        b = float(g.best.iloc[0]); n += 1
        if not failed_pick: ran_ms += ms; ran_orc += b
        tot += ms; orc += b; ratios.append(min(10.0, (ms + 0.02) / (b + 0.02))); exact += ms <= b * 1.0000001; w5 += ms <= 1.05 * b + 0.02
    return dict(level=name, n=n, picked_ms=tot, oracle_ms=orc, regret=100 * (tot / orc - 1), mean_ratio=float(np.mean(ratios)), best_pct=100 * exact / n, within5=100 * w5 / n, failed=nfail, ran_ms=ran_ms, ran_orc=ran_orc)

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
def fit_experts(train, test, trees=None):
    """one expert per (algorithm, forward/backward) fitted on `train` rows; returns `test` with the columns pred (ms), pok, pa/pc/sa (log kernel/conversion us, tree spread)"""
    Xtr, Xte = expert_inputs(train), expert_inputs(test)
    train = train.copy(); test = test.copy(); train['key'] = train.algo + '|' + train.bwd.astype(int).astype(str); test['key'] = test.algo + '|' + test.bwd.astype(int).astype(str)
    def lg(v): return np.log1p(np.maximum(v, 0) * 1e3)                                                           # microseconds, log
    def rf(): return RandomForestRegressor(n_estimators=trees or a.trees, min_samples_leaf=1, max_features=0.6, n_jobs=1, random_state=a.seed)
    pred = pd.Series(np.nan, index=test.index); predb = pd.Series(np.nan, index=test.index); sa_s = pd.Series(0.0, index=test.index); pa_s = pd.Series(0.0, index=test.index); pc_s = pd.Series(0.0, index=test.index); pok = pd.Series(1.0, index=test.index)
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
            # L3b: a power law per expert (ridge in log space on cells / non-zeros / work) carries the scale, the forest learns only the residual: a forest alone is flat beyond the largest training size
            PH = ['out_cells', 'nnzN', 'liveN.real', 'dflops', 'nnz']
            Ltr = np.log1p(np.maximum(g[PH].values, 0)); Lte = np.log1p(np.maximum(test.loc[idx_te, PH].values, 0))
            if okm.sum() >= 2:
                rd = Ridge(alpha=1.0).fit(Ltr[okm], ya[okm]); btr, bte = rd.predict(Ltr), rd.predict(Lte)
                pb = bte + rf().fit(np.hstack([X2, btr[:, None]])[okm], (ya - btr)[okm]).predict(np.hstack([X2te, bte[:, None]]))
            else: pb = pa
            predb.loc[idx_te] = (np.expm1(pb) + np.expm1(pc)) * 1e-3
        if len(set(okm)) == 2:
            pok.loc[idx_te] = RandomForestClassifier(n_estimators=trees or a.trees, min_samples_leaf=1, class_weight='balanced', n_jobs=1, random_state=a.seed).fit(X2, okm).predict_proba(X2te)[:, 1]

    test['pred'] = pred; test['predb'] = predb; test['pok'] = pok; test['sa'] = sa_s; test['pa'] = pa_s; test['pc'] = pc_s
    return test, sizes
train, test = R[~R.test].copy(), R[R.test].copy()
test, sizes = fit_experts(train, test)
# an expert that never saw this algorithm/phase (no training rows) has no prediction: it cannot be chosen; its absence is counted
missing = int(test.pred.isna().sum())
t3 = test[test.pred.notna()].copy(); t3['score'] = t3.pred.where(t3.pok >= 0.5, np.inf)
t3.loc[~np.isfinite(t3.score), 'score'] = np.nan
picks = argmin_by(t3, 'score')
for s, g in test.groupby('sample'):                                                                          # no expert says ok: the least risky one
    if s not in picks and g.pred.notna().any(): picks[s] = g.loc[g.pok.idxmax()].cand
results.append(evaluate(f'L3 expert stack ({len(sizes)} experts; {missing} test rows without an expert)', picks))
t6 = test[test.pred.notna()].copy(); t6['score'] = t6.predb.where(t6.pok >= 0.5)
pk6 = argmin_by(t6, 'score')
for s_, g in test.groupby('sample'):
    if s_ not in pk6 and g.pred.notna().any(): pk6[s_] = g.loc[g.pok.idxmax()].cand
results.append(evaluate('L3b expert stack, power-law baseline + forest residual', pk6))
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

# ---- L4: the amortised student of the expert stack. A tiny MLP  query features -> (log ms, ok logit) for EVERY route; the applicability mask (the gate / in-domain candidates) is applied to its outputs; argmin.
# Teacher labels on the training queries are out-of-fold (3 grouped folds) predictions of the expert stack (the experts would otherwise just replay their training rows); "direct" trains the same network on the measured times.
if a.student:
    from sklearn.model_selection import GroupKFold as _GKF
    allc = sorted(set(train.cand) | set(test.cand)); cid = {c: i for i, c in enumerate(allc)}; C = len(allc)
    def qmatrix(df):
        smp = {s_: i for i, s_ in enumerate(df['sample'].unique())}
        first = df.drop_duplicates('sample').set_index('sample').loc[list(smp)]
        X = np.log1p(np.abs(first[F2 + ['dense_out']].values.astype(float)))                                         # sizes span 10 decades: log scale
        return smp, X, first.base.values
    def cube(df, smp, col, fill=np.nan):
        M = np.full((len(smp), C), fill); M[df['sample'].map(smp).values, df.cand.map(cid).values] = df[col].values; return M
    tr_oof = []
    for tr_i, te_i in _GKF(n_splits=3).split(train, groups=train.base.values):
        t_, _ = fit_experts(train.iloc[tr_i], train.iloc[te_i], trees=max(20, a.trees // 3)); tr_oof.append(t_)
    teach = pd.concat(tr_oof).loc[train.index]
    smp_tr, Xtr_q, g_tr = qmatrix(train); smp_te, Xte_q, g_te = qmatrix(test)
    mu, sd = Xtr_q.mean(0), Xtr_q.std(0) + 1e-6; Xtr_q = (Xtr_q - mu) / sd; Xte_q = (Xte_q - mu) / sd
    mask_tr = ~np.isnan(cube(teach, smp_tr, 'pred')); mask_te = ~np.isnan(cube(test, smp_te, 'ms'))                   # test mask = the candidates present (what the gate lets through)
    def train_student(Y, O, M, H, seed, epochs=1500, lr=3e-3, wd=1e-4):
        r = np.random.RandomState(seed); d = Xtr_q.shape[1]
        W1 = r.randn(d, H) * np.sqrt(2 / d); b1 = np.zeros(H); W2 = r.randn(H, H) * np.sqrt(2 / H); b2 = np.zeros(H); W3 = r.randn(H, 2 * C) * 0.1; b3 = np.zeros(2 * C)
        P = [W1, b1, W2, b2, W3, b3]; m_ = [np.zeros_like(x) for x in P]; v_ = [np.zeros_like(x) for x in P]
        Yl = np.where(M, Y, 0.0); Mf = M.astype(float); cnt = Mf.sum() + 1
        for ep in range(1, epochs + 1):
            h1 = np.maximum(0, Xtr_q @ P[0] + P[1]); h2 = np.maximum(0, h1 @ P[2] + P[3]); out = h2 @ P[4] + P[5]
            yh, ol = out[:, :C], out[:, C:]; pr = 1 / (1 + np.exp(-ol))
            gy = 2 * Mf * (yh - Yl) / cnt; go = 0.3 * Mf * (pr - O) / cnt
            gout = np.hstack([gy, go]); g4 = h2.T @ gout; gb3 = gout.sum(0); gh2 = (gout @ P[4].T) * (h2 > 0)
            g2 = h1.T @ gh2; gb2 = gh2.sum(0); gh1 = (gh2 @ P[2].T) * (h1 > 0); g1 = Xtr_q.T @ gh1; gb1 = gh1.sum(0)
            gr_ = [g1 + wd * P[0], gb1, g2 + wd * P[2], gb2, g4 + wd * P[4], gb3]
            for k in range(6):
                m_[k] = 0.9 * m_[k] + 0.1 * gr_[k]; v_[k] = 0.999 * v_[k] + 0.001 * gr_[k] ** 2
                P[k] -= lr * (m_[k] / (1 - 0.9 ** ep)) / (np.sqrt(v_[k] / (1 - 0.999 ** ep)) + 1e-8)
        return P
    def student_pick(P, Xq, M, smp):
        h = np.maximum(0, np.maximum(0, Xq @ P[0] + P[1]) @ P[2] + P[3]) @ P[4] + P[5]; yh, ol = h[:, :C], h[:, C:]
        score = np.where(M & (ol >= 0), yh, np.inf); score = np.where(np.isinf(score).all(1, keepdims=True), np.where(M, -ol, np.inf), score)   # no route says ok: the most likely one
        inv = {i: s_ for s_, i in smp.items()}; return {inv[i]: allc[int(score[i].argmin())] for i in range(len(inv))}, P
    # teacher targets: log of the predicted total ms, ok = teacher p(ok) >= 0.5
    Yt = np.log(np.maximum(cube(teach, smp_tr, 'pred'), 1e-6)); Ot = (cube(teach, smp_tr, 'pok', 1.0) >= 0.5).astype(float)
    # direct targets: the measured times (ok rows) and the measured ok flag
    dm = train.copy(); dm['lms'] = np.log(np.maximum(dm.ms, 1e-6)); Yd = cube(dm.assign(lms=dm.lms.where(dm.ok == 1, np.nan)), smp_tr, 'lms'); Od = cube(dm, smp_tr, 'ok', 1.0)
    Md = ~np.isnan(Yd) | (cube(dm, smp_tr, 'ok', 1.0) == 0)
    tp = {}
    for kind, (Y, O, M) in (('distilled from the experts', (Yt, Ot, mask_tr)), ('direct on the measured times', (Yd, Od, Md))):
        for H in (a.student,):
            P_, = [train_student(Y, O, M, H, a.seed)]
            pk, _ = student_pick(P_, Xte_q, mask_te, smp_te)
            res = evaluate(f'L4 student {H}x{H} {kind}', pk); results.append(res)
            if kind.startswith('distilled'):
                tp['P'] = P_; tp['H'] = H; tp['mu'] = mu; tp['sd'] = sd; tp['cands'] = allc
                tpk = argmin_by(t3.assign(score=t3.score), 'score'); agree = np.mean([tpk.get(s_) == c_ for s_, c_ in pk.items() if s_ in tpk]); print(f'  student agrees with the expert stack on {100 * agree:.1f}% of the held-out queries', file=sys.stderr)
    if a.student_out:
        np.savez(a.student_out, W1=tp['P'][0], b1=tp['P'][1], W2=tp['P'][2], b2=tp['P'][3], W3=tp['P'][4], b3=tp['P'][5], mu=tp['mu'], sd=tp['sd'], cands=np.array(tp['cands']), feats=np.array(F2 + ['dense_out']))
df = pd.DataFrame(results)
pd.set_option('display.width', 250); pd.set_option('display.max_colwidth', 90)
print(df.round(3).to_string(index=False))
if a.out:
    with open(a.out, 'w') as f:
        f.write('| level | samples | picked ms | oracle ms | regret | mean ratio | best pick | within 5% | failing picks | picks that ran: ms / oracle ms |\n|---|---|---|---|---|---|---|---|---|---|\n')
        for r in results: f.write(f"| {r['level']} | {r['n']} | {r['picked_ms']:.1f} | {r['oracle_ms']:.1f} | {r['regret']:+.1f}% | x{r['mean_ratio']:.3f} | {r['best_pct']:.1f}% | {r['within5']:.1f}% | {r['failed']} | {r['ran_ms']:.1f} / {r['ran_orc']:.1f} |\n")
    print('->', a.out)
if a.dump:
    pd.DataFrame([(lv, smp, *v) for lv, d in PER.items() for smp, v in d.items()], columns=['level', 'sample', 'ms', 'best', 'pick', 'out_cells', 'failed']).to_csv(a.dump, index=False)
small = sorted(sizes.items(), key=lambda kv: kv[1])[:5]
print('smallest experts (rows):', small, '| median rows per expert:', int(np.median(list(sizes.values()))))
