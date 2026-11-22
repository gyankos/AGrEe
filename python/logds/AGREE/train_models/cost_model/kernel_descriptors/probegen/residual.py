#!/usr/bin/env python3
"""Per-kernel residual layer on top of the derived physics prediction, with cross-validation (out-of-sample numbers only).
  target  y = log(measured / predicted)          model  y ~ ridge(features)         corrected prediction = predicted * exp(model)
  features: [1, log flops, log span, log touched, random_jump_frac, page_jump_frac, row_len_cv]   (columns constant on the training set are dropped; the intercept is not penalised)
  lambda is chosen INSIDE each training fold by leave-one-out (nested), so no number below has seen its own test case.
  families = the kernel function the cases time: DotRows (dot_rows, dot_rows_rand), Csc (csc, csc_shuf), L1Workspace (axpy); one residual per family.
  schemes: 5-fold (shuffled, repeated), leave-one-out, leave-one-shape-out (the hard one: a shape the family never saw).
usage: residual.py <features csv from compare_derived.py --emit> [--reps 20]"""
import csv, math, sys
import numpy as np

FAM = {'dot_rows': 'DotRows', 'dot_rows_rand': 'DotRows', 'csc': 'Csc', 'csc_shuf': 'Csc', 'axpy': 'L1Workspace'}
SETS = {'intercept only': [], '+ size (flops, span, touched)': ['log_flops', 'log_span', 'log_touched'], '+ locality (random, page)': ['log_flops', 'log_span', 'log_touched', 'random_jump_frac', 'page_jump_frac'],
        '+ row skew (all 7)': ['log_flops', 'log_span', 'log_touched', 'random_jump_frac', 'page_jump_frac', 'row_len_cv']}
LAMS = [1e-3, 1e-2, 1e-1, 1.0, 10.0, 100.0]


def load(path):
    R = []
    for r in csv.DictReader(open(path)):
        d = {k: float(v) for k, v in r.items() if k not in ('kernel', 'params')}; d['kernel'] = r['kernel']; d['params'] = r['params']; d['fam'] = FAM[r['kernel']]
        d['log_flops'], d['log_span'], d['log_touched'] = (math.log(max(1.0, d[c])) for c in ('flops', 'span', 'touched')); d['y'] = math.log(d['measured_ns'] / d['pred_ns'])
        a = r['params'].split(); d['shape'] = (r['kernel'] in ('dot_rows', 'dot_rows_rand'), a[1]) if d['fam'] == 'DotRows' else ((a[1], a[2]) if d['fam'] == 'Csc' else (a[1],))   # shape = the dimensions that are not the working-set knob
        R.append(d)
    return R


def X_of(rows, cols): return np.array([[1.0] + [r[c] for c in cols] for r in rows])


def fit(X, y, lam):
    mu = X[:, 1:].mean(axis=0) if X.shape[1] > 1 else np.zeros(0); sd = X[:, 1:].std(axis=0) if X.shape[1] > 1 else np.zeros(0); keep = sd > 1e-12
    Z = np.hstack([np.ones((len(X), 1)), (X[:, 1:][:, keep] - mu[keep]) / sd[keep]]); P = np.eye(Z.shape[1]) * lam; P[0, 0] = 0.0
    w = np.linalg.solve(Z.T @ Z + P, Z.T @ y); return dict(w=w, mu=mu, sd=sd, keep=keep)


def predict(m, X):
    Z = np.hstack([np.ones((len(X), 1)), (X[:, 1:][:, m['keep']] - m['mu'][m['keep']]) / m['sd'][m['keep']]]); return Z @ m['w']


def best_lam(X, y):
    if len(y) < 4 or X.shape[1] == 1: return LAMS[0]
    errs = []
    for lam in LAMS:
        e = 0.0
        for i in range(len(y)):
            tr = np.arange(len(y)) != i; e += (predict(fit(X[tr], y[tr], lam), X[i:i + 1])[0] - y[i]) ** 2
        errs.append(e)
    return LAMS[int(np.argmin(errs))]


def oof(rows, cols, folds):
    """out-of-fold log-corrections: `folds` = list of (train idx, test idx) over `rows` (all families together, each family fitted on its own training cases)"""
    out = np.zeros(len(rows)); X = X_of(rows, cols); y = np.array([r['y'] for r in rows]); fam = np.array([r['fam'] for r in rows])
    for tr, te in folds:
        for f in set(fam[te]):
            a = tr[fam[tr] == f]; b = te[fam[te] == f]
            if len(a) == 0: continue
            lam = best_lam(X[a], y[a]); out[b] = predict(fit(X[a], y[a], lam), X[b])
    return out


def kfold(rows, k, rng):
    folds = [[] for _ in range(k)]
    for f in sorted({r['fam'] for r in rows}):
        idx = [i for i, r in enumerate(rows) if r['fam'] == f]; rng.shuffle(idx)
        for j, i in enumerate(idx): folds[j % k].append(i)
    ALL = np.arange(len(rows)); return [(np.setdiff1d(ALL, np.array(t)), np.array(t)) for t in folds]


def loo(rows): ALL = np.arange(len(rows)); return [(np.delete(ALL, i), np.array([i])) for i in ALL]


def lofo(rows):
    ALL = np.arange(len(rows)); keys = sorted({(r['fam'], r['shape']) for r in rows}, key=str)
    return [(np.array([i for i in ALL if (rows[i]['fam'], rows[i]['shape']) != k]), np.array([i for i in ALL if (rows[i]['fam'], rows[i]['shape']) == k])) for k in keys]


def score(rows, corr):
    y = np.array([r['measured_ns'] for r in rows]); p = np.array([r['pred_ns'] for r in rows]) * np.exp(corr); e = np.abs(p / y - 1); return float(np.median(e)), float(e.max())


if __name__ == '__main__':
    rows = load(sys.argv[1]); reps = int(sys.argv[sys.argv.index('--reps') + 1]) if '--reps' in sys.argv else 20; rng = np.random.default_rng(11)
    b = score(rows, np.zeros(len(rows))); print(f'{len(rows)} cases; families: ' + ', '.join(f'{f} {sum(r["fam"] == f for r in rows)}' for f in sorted(set(FAM.values()))))
    print(f'row_len_cv is constant (all rows equal length) on these cases: {len({r["row_len_cv"] for r in rows}) == 1} -> its coefficient is not identifiable here (column dropped by the fit)\n')
    print(f'{"model":34s} {"5-fold x" + str(reps) + " med / max |err|":>30s} {"LOO med / max":>16s} {"leave-shape-out med / max":>28s}')
    print(f'{"derived physics, no residual":34s} {100*b[0]:>16.1f}% / {100*b[1]:5.1f}% {100*b[0]:>8.1f}% / {100*b[1]:5.1f}% {100*b[0]:>14.1f}% / {100*b[1]:5.1f}%')
    for name, cols in SETS.items():
        k5 = [score(rows, oof(rows, cols, kfold(rows, 5, rng))) for _ in range(reps)]; l1 = score(rows, oof(rows, cols, loo(rows))); lf = score(rows, oof(rows, cols, lofo(rows)))
        print(f'{name:34s} {100*np.mean([x[0] for x in k5]):>16.1f}% / {100*np.mean([x[1] for x in k5]):5.1f}% {100*l1[0]:>8.1f}% / {100*l1[1]:5.1f}% {100*lf[0]:>14.1f}% / {100*lf[1]:5.1f}%')
    print('\nper family (all 7 features, leave-one-out), median |err|: derived -> corrected')
    full = oof(rows, SETS['+ row skew (all 7)'], loo(rows))
    for f in sorted(set(FAM.values())):
        ix = [i for i, r in enumerate(rows) if r['fam'] == f]; s0 = score([rows[i] for i in ix], np.zeros(len(ix))); s1 = score([rows[i] for i in ix], full[ix]); print(f'  {f:12s} n={len(ix):2d}  {100*s0[0]:5.1f}% -> {100*s1[0]:5.1f}%   max {100*s0[1]:5.1f}% -> {100*s1[1]:5.1f}%')
