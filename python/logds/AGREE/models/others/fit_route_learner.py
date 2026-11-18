#!/usr/bin/env python3
"""Structural route learners, trained ONLY on measured times (labels) and on structural features of the query (inputs).

Inputs of a query (all derived from "eq|<equation>|<spec>;<spec>..." - nothing predicted by a cost model):
  per operand (up to 3):  sparse flag, rank, log2 extents padded to 8 dimensions (1 -> 0), log10 density
  per equation:           number of batch / row / contracted / column labels, transposed flag (contracted label before the output rows in the sparse operand),
                          log10 of the exact dense FLOP count, of the sparse work (FLOP x product of the densities), of every nnz, of the output cells, of the dense bytes
Labels: the measured time of every route that accepted the query (long table written by `tune_routes add-eq`).

Learners compared (decision = argmin over the routes that are applicable to the query, which the route probes know at run time):
  fixed        one route for everything (the best single route on the training set), the Dense policy (legacy.*.dense) and the oracle
  loglinear    per route  log t_r = w_r . phi(x)  (ridge, power law in the sizes: extrapolates along the trend); decision = argmin of the predictions
  softmax      per route score s_r = w_r . phi(x); p = softmax over the applicable routes; minimises the EXPECTED RELATIVE REGRET sum_i sum_r p_ir (t_ir / t_i* - 1) (regret-weighted)
  tree         depth-limited CART whose leaves hold a route ranking; split = minimum summed relative regret of the first applicable route of the leaf ranking
Evaluation: random split (interpolation) and EXTRAPOLATION split (train on the smaller queries by dense FLOP, test on the larger ones).
Regret: per query t_chosen / t_best - 1; reported as mean, geometric mean of the ratio -1, 90th percentile and worst, plus the ratio-of-sums regret  sum t_chosen / sum t_best - 1.

usage: fit_route_learner.py TABLE.csv [--dump learner.json] [--seed S]
"""
import argparse, csv, json, math, sys
import numpy as np
from scipy.optimize import minimize

MAXD = 8

def parse_name(name):
    _, eq, specs = name.split("|", 2)
    eq = eq.replace("+", ",")
    ops = []
    for s in specs.split("&"):
        p = s.split(":")
        dims = [int(x) for x in p[1].split("x")]
        ops.append(("S" if p[0] == "S" else "D", dims, float(p[2]) if p[0] == "S" else 1.0))
    return eq, ops

def features(eq, ops):
    ins, out = eq.split("->"); ins = ins.split(",")
    ext = {}
    for s, (_, d, _) in zip(ins, ops):
        for c, x in zip(s, d): ext[c] = x
    labels = set(ext)
    cnt = {}
    for c in labels: cnt[c] = sum(c in s for s in ins)
    contracted = [c for c in labels if c not in out]
    batch = [c for c in labels if c in out and cnt[c] >= len(ins)]
    flops = float(np.prod([ext[c] for c in labels]))
    nnz = [float(np.prod(d)) * r for (_, d, r) in ops]
    sw = flops
    for (k, d, r) in ops:
        if k == "S": sw *= r
    outc = float(np.prod([ext[c] for c in out])) if out else 1.0
    # transposed: in the (first) sparse operand a contracted label comes before an output-only label
    trans = 0.0
    for s, (k, d, r) in zip(ins, ops):
        if k != "S": continue
        pos_c = [i for i, c in enumerate(s) if c in contracted]; pos_o = [i for i, c in enumerate(s) if c in out and cnt[c] == 1]
        if pos_c and pos_o and min(pos_c) < max(pos_o): trans = 1.0
    f = []
    for j in range(3):
        if j < len(ops):
            k, d, r = ops[j]
            f += [1.0 if k == "S" else 0.0, float(len(d))] + [math.log2(x) for x in d] + [0.0] * (MAXD - len(d)) + [math.log10(r)]
        else:
            f += [0.0, 0.0] + [0.0] * MAXD + [0.0]
    f += [float(len(ins)), float(len(batch)), float(len(contracted)), float(len(out) - len(batch)), trans,
          math.log10(flops), math.log10(max(sw, 1.0)), math.log10(max(outc, 1.0)),
          math.log10(max(sum(float(np.prod(d)) for (k, d, r) in ops if k == "D"), 1.0)),
          sum(math.log10(max(x, 1.0)) for x in nnz)]
    f += [math.log10(max(x, 1.0)) for x in nnz[:3]] + [0.0] * (3 - len(nnz[:3]))
    return np.array(f, float), math.log10(flops)

NAMES = []
for j in range(3): NAMES += [f"op{j}_sparse", f"op{j}_rank"] + [f"op{j}_log2ext{i}" for i in range(MAXD)] + [f"op{j}_log10rho"]
NAMES += ["n_ops", "n_batch", "n_contracted", "n_rows", "transposed", "log10_flops", "log10_sparse_work", "log10_out_cells", "log10_dense_cells", "log10_nnz_sum", "log10_nnz0", "log10_nnz1", "log10_nnz2"]

def native_dense(r): return r.endswith(".dense") or r == "ndvec.einsum" or r.startswith("star.")
def load(path, want="dense"):
    """measured time of every route on every query. want=dense: what the tape consumes - the time INCLUDES the conversion into a dense result (a route whose native output is dense
    has only its native row; any other route has its own want=dense row)"""
    rows = {}
    with open(path) as fh:
        for r in csv.DictReader(fh):
            w = r.get("want", "any")
            if want == "dense":
                if not ((w == "dense") or (w == "any" and native_dense(r["route"]))): continue
            elif w != want: continue
            try: ms = float(r["ms"])
            except ValueError: continue
            if not (ms > 0): continue
            rows.setdefault(r["case"], {"group": r["group"], "t": {}})["t"][r["route"]] = ms
    Q = []
    for name, v in rows.items():
        if not name.startswith("eq|") or len(v["t"]) < 2: continue
        eq, ops = parse_name(name)
        x, lf = features(eq, ops)
        Q.append({"name": name, "group": v["group"], "x": x, "work": lf, "t": v["t"]})
    return Q

COMPACT = [NAMES.index(n) for n in ["op0_sparse", "op1_sparse", "op0_rank", "op1_rank", "op0_log10rho", "op1_log10rho", "n_ops", "n_batch", "n_contracted", "n_rows", "transposed",
                                    "log10_flops", "log10_sparse_work", "log10_out_cells", "log10_dense_cells", "log10_nnz_sum", "log10_nnz0", "log10_nnz1"]]
FULL = list(range(len(NAMES)))
def phi(X, mu, sd):
    Z = (X - mu) / sd
    return np.hstack([Z, np.ones((len(Z), 1))])

class Data:
    def __init__(self, Q, routes):
        self.routes = routes
        self.X = np.array([q["x"] for q in Q])
        n, R = len(Q), len(routes)
        self.T = np.full((n, R), np.inf)
        for i, q in enumerate(Q):
            for j, r in enumerate(routes):
                if r in q["t"]: self.T[i, j] = q["t"][r]
        self.best = self.T.min(axis=1)
        self.ok = np.isfinite(self.T)
    def sub(self, idx):
        d = Data.__new__(Data); d.routes = self.routes; d.X = self.X[idx]; d.T = self.T[idx]; d.best = self.best[idx]; d.ok = self.ok[idx]; return d

def regret_stats(D, pick):
    t = D.T[np.arange(len(pick)), pick]
    ratio = t / D.best
    bad = ~np.isfinite(t)
    ratio[bad] = np.nan
    r = ratio - 1
    return {"mean": float(np.nanmean(r)), "geo": float(np.exp(np.nanmean(np.log(ratio))) - 1), "p90": float(np.nanpercentile(r, 90)), "worst": float(np.nanmax(r)),
            "sum": float(np.nansum(t) / D.best[~bad].sum() - 1), "win": float(np.mean(ratio <= 1.0 + 1e-9)), "n": int(len(pick)), "invalid": int(bad.sum())}

# ---- learners ---------------------------------------------------------------------------------------------------------------------------
def fit_fixed(Dtr):
    """deterministic route ranking by mean relative cost on the training set (an inapplicable route counts as the worst applicable ratio of that query)"""
    C = np.where(Dtr.ok, Dtr.T / Dtr.best[:, None], np.nan)
    worst = np.nanmax(C, axis=1, keepdims=True)
    return np.argsort(np.where(np.isfinite(C), C, worst).mean(axis=0))
def pick_fixed(D, order):
    return np.array([next((j for j in order if D.ok[i, j]), int(np.argmax(D.ok[i]))) for i in range(len(D.X))])   # first applicable route of the ranking: no look at the measured times of the query

def fit_loglinear(Dtr, lam=1.0, feats=None, kappa=0.0, huber=True):
    feats = FULL if feats is None else feats
    Xs = Dtr.X[:, feats]; mu, sd = Xs.mean(0), Xs.std(0) + 1e-9
    F = phi(Xs, mu, sd); W = np.zeros((F.shape[1], len(Dtr.routes))); sig = np.zeros(len(Dtr.routes))
    for j in range(len(Dtr.routes)):
        m = Dtr.ok[:, j]
        if m.sum() < 5: W[:, j] = np.nan; sig[j] = np.inf; continue
        A = F[m]; y = np.log(Dtr.T[m, j]); wts = np.ones(len(y))
        reg = lam * np.eye(A.shape[1]); reg[-1, -1] = 0
        for it in range(6 if huber else 1):                     # iteratively reweighted least squares: Huber loss on the log time (a few catastrophic points do not bend the line)
            Aw = A * wts[:, None]
            w = np.linalg.solve(A.T @ Aw + reg, Aw.T @ y)
            res = y - A @ w
            if huber: c = 1.345 * max(np.median(np.abs(res)) / 0.6745, 1e-3); wts = np.where(np.abs(res) <= c, 1.0, c / np.abs(res))
        W[:, j] = w; sig[j] = float(np.sqrt(np.mean(res ** 2)))
    return {"mu": mu, "sd": sd, "W": W, "feats": feats, "sig": sig, "kappa": kappa}
def pred_loglinear(M, D):
    S = phi(D.X[:, M["feats"]], M["mu"], M["sd"]) @ M["W"] + M["kappa"] * M["sig"][None, :]      # risk-averse: a route the model fits badly must look that much faster to win
    S = np.where(D.ok & np.isfinite(S), S, np.inf)
    return np.argmin(S, axis=1)

def fit_softmax(Dtr, lam=0.05, iters=300, feats=None, cost="log"):
    feats = FULL if feats is None else feats
    Xs = Dtr.X[:, feats]; mu, sd = Xs.mean(0), Xs.std(0) + 1e-9
    F = phi(Xs, mu, sd); n, d = F.shape; R = len(Dtr.routes)
    ratio = np.where(Dtr.ok, Dtr.T / Dtr.best[:, None], 1.0)
    C = np.log(ratio) if cost == "log" else np.minimum(ratio - 1.0, 50.0)       # expected log-ratio (default) or expected relative regret (capped)
    mask = Dtr.ok
    def f(w):
        W = w.reshape(d, R); S = F @ W; S = np.where(mask, S, -1e9); S -= S.max(1, keepdims=True)
        E = np.exp(S); P = E / E.sum(1, keepdims=True)
        loss = (P * C).sum() / n + lam * (W[:-1] ** 2).sum() / n
        G_S = P * (C - (P * C).sum(1, keepdims=True)) / n
        G = F.T @ G_S + 2 * lam * np.vstack([W[:-1], np.zeros((1, R))]) / n
        return loss, G.ravel()
    res = minimize(f, np.zeros(d * R), jac=True, method="L-BFGS-B", options={"maxiter": iters})
    return {"mu": mu, "sd": sd, "W": res.x.reshape(d, R), "feats": feats}
def pred_softmax(M, D):
    S = phi(D.X[:, M["feats"]], M["mu"], M["sd"]) @ M["W"]
    return np.argmin(np.where(D.ok, -S, np.inf), axis=1)

def cv_select(Dtr, grid, fit, pred, folds=4, seed=0):
    """nested hyper-parameter selection INSIDE the training split: k-fold cross-validated geometric-mean ratio"""
    rng = np.random.default_rng(seed); idx = rng.permutation(len(Dtr.X)); parts = np.array_split(idx, folds); best = (np.inf, None)
    for hp in grid:
        lr = []
        for k in range(folds):
            te = parts[k]; tr = np.concatenate([parts[j] for j in range(folds) if j != k])
            M = fit(Dtr.sub(tr), **hp); D2 = Dtr.sub(te); p = pred(M, D2)
            lr.append(np.log(D2.T[np.arange(len(p)), p] / D2.best))
        score = float(np.mean(np.concatenate(lr)))
        if score < best[0]: best = (score, hp)
    return best[1]
LL_GRID = [dict(lam=l, feats=f, kappa=k) for l in (1.0, 10.0, 100.0) for f in (FULL, COMPACT) for k in (0.0, 1.0, 2.0)]
SM_GRID = [dict(lam=l, feats=f) for l in (0.02, 0.3, 3.0) for f in (FULL, COMPACT)]

def fit_tree(Dtr, depth=4, min_leaf=8):
    C = np.where(Dtr.ok, Dtr.T / Dtr.best[:, None], np.inf)
    def leaf(idx):
        # ranking of the routes by the mean ratio over the queries where they apply (inapplicable: counted as the worst applicable ratio of that query)
        Cm = C[idx]; worst = np.where(np.isfinite(Cm), Cm, -np.inf).max(1, keepdims=True)
        Cf = np.where(np.isfinite(Cm), Cm, worst); order = np.argsort(Cf.mean(0))
        return order
    def cost_of(idx, order):
        c = 0.0
        for i in idx:
            for j in order:
                if Dtr.ok[i, j]: c += C[i, j]; break
        return c
    def build(idx, dep):
        order = leaf(idx); base = cost_of(idx, order)
        node = {"order": [int(j) for j in order[:4]], "n": int(len(idx))}
        if dep == 0 or len(idx) < 2 * min_leaf: return node
        best = (base - 1e-9, None)
        for f in range(Dtr.X.shape[1]):
            v = np.unique(Dtr.X[idx, f])
            if len(v) < 2: continue
            cuts = (v[:-1] + v[1:]) / 2
            if len(cuts) > 24: cuts = np.quantile(Dtr.X[idx, f], np.linspace(0.04, 0.96, 24))
            for c in np.unique(cuts):
                L = idx[Dtr.X[idx, f] <= c]; Rr = idx[Dtr.X[idx, f] > c]
                if len(L) < min_leaf or len(Rr) < min_leaf: continue
                cost = cost_of(L, leaf(L)) + cost_of(Rr, leaf(Rr))
                if cost < best[0]: best = (cost, (f, float(c), L, Rr))
        if best[1] is None: return node
        f, c, L, Rr = best[1]
        node.update({"f": int(f), "c": c, "l": build(L, dep - 1), "r": build(Rr, dep - 1)})
        return node
    return build(np.arange(len(C)), depth)
def pred_tree(T, D):
    out = np.zeros(len(D.X), int)
    for i, x in enumerate(D.X):
        n = T
        while "f" in n: n = n["l"] if x[n["f"]] <= n["c"] else n["r"]
        out[i] = next((j for j in n["order"] if D.ok[i, j]), int(np.argmin(np.where(D.ok[i], D.T[i], np.inf))))
    return out


def prior_json(M):
    """the fitted power law in the format of learned_prior.cpp (JSON, read with yaml-cpp)"""
    routes = {}
    for j, name in enumerate(M["routes"]):
        w = M["W"][:, j]
        if not np.all(np.isfinite(w)) or not np.isfinite(M["sig"][j]): continue
        routes[name] = {"w": [float(v) for v in w], "sig": float(M["sig"][j])}
    return {"feats": [int(f) for f in M["feats"]], "mu": [float(v) for v in M["mu"]], "sd": [float(v) for v in M["sd"]], "kappa": float(M["kappa"]), "routes": routes}

def prior_picks(tune, table, Q, D, tr, te, tmp, hp=None):
    """fit the power law on the training queries, hand it to the C++ registry (choose with routes.prior=1) and let it rank the test queries"""
    import subprocess, os
    Dtr = D.sub(tr)
    hp = hp or cv_select(Dtr, LL_GRID, fit_loglinear, pred_loglinear)
    M = fit_loglinear(Dtr, **hp); M["routes"] = D.routes
    pj = os.path.join(tmp, "prior_fold.json"); json.dump(prior_json(M), open(pj, "w"))
    keep = set(Q[i]["name"] for i in te); te_t = os.path.join(tmp, "pr_test.csv")
    with open(table) as fh, open(te_t, "w") as out:
        out.write(next(fh))
        for line in fh:
            if line.split(",", 1)[0].strip('"') in keep: out.write(line)
    pick = os.path.join(tmp, "pr_pick.csv")
    subprocess.run([tune, "pick-table", te_t, pick, "--prior", pj], capture_output=True, timeout=1200)
    return {r["case"]: r["rank1"] for r in csv.DictReader(open(pick))}

def cost_model_picks(tune, table, train_cases, test_cases, tmp, refit=True, timeout=1200):
    """the existing cost-model registry: refit on the training queries (tune_routes fit) and let `choose` rank the test queries; returns {case: top route}"""
    import subprocess, os
    def subset(cases, path):
        keep = set(cases)
        with open(table) as fh, open(path, "w") as out:
            rd = csv.reader(fh); out.write(",".join(next(rd)) + "\n")
            fh.seek(0); next(fh)
            for line in fh:
                if line.split(",", 1)[0].strip('"') in keep: out.write(line)
    te_t = os.path.join(tmp, "cm_test.csv"); subset(test_cases, te_t)
    models = None
    if refit and train_cases:
        tr_t = os.path.join(tmp, "cm_train.csv"); subset(train_cases, tr_t); models = os.path.join(tmp, "cm_models.txt")
        subprocess.run([tune, "fit", tr_t, models], capture_output=True, timeout=timeout)
    pick = os.path.join(tmp, "cm_pick.csv")
    cmd = [tune, "pick-table", te_t, pick] + (["--models", models] if models and os.path.exists(models) else [])
    subprocess.run(cmd, capture_output=True, timeout=timeout)
    return {r["case"]: r["rank1"] for r in csv.DictReader(open(pick))}

def picks_from_routes(D, Q_sub, names):
    idx = {r: j for j, r in enumerate(D.routes)}
    return np.array([idx.get(names.get(q["name"], ""), -1) for q in Q_sub])

def evaluate(D, tr, te, tag, rows, Q=None, tune=None, table=None, tmp="/tmp"):
    Dtr, Dte = D.sub(tr), D.sub(te)
    res = {}
    order = fit_fixed(Dtr); res["fixed ranking"] = pick_fixed(Dte, order)
    dense = [k for k, r in enumerate(D.routes) if r.endswith(".dense") and r.startswith("legacy.")]
    if dense: res["dense-policy"] = pick_fixed(Dte, [dense[0]] + [int(k) for k in order])
    hp = cv_select(Dtr, LL_GRID, fit_loglinear, pred_loglinear); res["loglinear (power law)"] = pred_loglinear(fit_loglinear(Dtr, **hp), Dte)
    hp2 = cv_select(Dtr, SM_GRID, fit_softmax, pred_softmax); res["softmax (log-regret)"] = pred_softmax(fit_softmax(Dtr, **hp2), Dte)
    res["tree(d4)"] = pred_tree(fit_tree(Dtr, 4), Dte)
    res["oracle"] = np.argmin(np.where(Dte.ok, Dte.T, np.inf), axis=1)
    if tune and Q is not None:
        for label, refit in (("cost model (shipped)", False), ("cost model (refit on train)", True)):
            names = cost_model_picks(tune, table, [Q[i]["name"] for i in tr], [Q[i]["name"] for i in te], tmp, refit)
            res[label] = picks_from_routes(D, [Q[i] for i in te], names)
    if tune and Q is not None:
        names = prior_picks(tune, table, Q, D, tr, te, tmp)
        res["power-law prior inside choose"] = picks_from_routes(D, [Q[i] for i in te], names)
    for k, p in res.items():
        valid = p >= 0
        if not valid.all():   # a pick that was not measured on the query (route failed / not in the universe): counted as the worst applicable route of that query
            p = np.where(valid, p, np.argmax(np.where(Dte.ok, Dte.T, -np.inf), axis=1))
        s = regret_stats(Dte, p); s["invalid"] = int((~valid).sum()); rows.append((tag, k, s))
    return res

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("table"); ap.add_argument("--dump"); ap.add_argument("--seed", type=int, default=1); ap.add_argument("--want", default="dense"); ap.add_argument("--tune", default=""); ap.add_argument("--prior-out", default=""); ap.add_argument("--tmp", default="/tmp"); ap.add_argument("--min-routes", type=int, default=20); ap.add_argument("--native", default="dense", help="dense: only routes that deliver a dense result without conversion (what the tape consumes); any: all routes")
    a = ap.parse_args()
    Q = load(a.table, a.want)
    cnt = {}
    for q in Q:
        for r in q["t"]: cnt[r] = cnt.get(r, 0) + 1
    routes = sorted([r for r, c in cnt.items() if c >= a.min_routes and (a.native == "any" or a.want == "dense" or native_dense(r))])
    for q in Q: q["t"] = {r: t for r, t in q["t"].items() if r in routes}
    Q = [q for q in Q if len(q["t"]) >= 2]
    D = Data(Q, routes)
    print(f"{len(Q)} queries, {len(routes)} routes; groups: " + ", ".join(f"{g}={sum(q['group']==g for q in Q)}" for g in sorted({q['group'] for q in Q})))
    rng = np.random.default_rng(a.seed); n = len(Q)
    work = np.array([q["work"] for q in Q]); rows = []
    # interpolation: 5 random folds pooled
    perm = rng.permutation(n); folds = np.array_split(perm, 5)
    pooled = {}
    for k in range(5):
        te = folds[k]; tr = np.concatenate([folds[j] for j in range(5) if j != k])
        Dtr, Dte = D.sub(tr), D.sub(te)
        order = fit_fixed(Dtr)
        dense = [kk for kk, r in enumerate(routes) if r.startswith("legacy.") and r.endswith(".dense")]
        picks = {"fixed ranking": pick_fixed(Dte, order), "loglinear (power law)": pred_loglinear(fit_loglinear(Dtr, **cv_select(Dtr, LL_GRID, fit_loglinear, pred_loglinear)), Dte), "softmax (log-regret)": pred_softmax(fit_softmax(Dtr, **cv_select(Dtr, SM_GRID, fit_softmax, pred_softmax)), Dte), "tree(d4)": pred_tree(fit_tree(Dtr, 4), Dte), "oracle": np.argmin(np.where(Dte.ok, Dte.T, np.inf), axis=1)}
        if dense: picks["dense-policy"] = pick_fixed(Dte, [dense[0]] + [int(k) for k in order])
        if a.tune:
            for label, refit in (("cost model (shipped)", False), ("cost model (refit on train)", True)):
                names = cost_model_picks(a.tune, a.table, [Q[i]["name"] for i in tr], [Q[i]["name"] for i in te], a.tmp, refit)
                picks[label] = picks_from_routes(D, [Q[i] for i in te], names)
        if a.tune:
            names = prior_picks(a.tune, a.table, Q, D, tr, te, a.tmp)
            picks["power-law prior inside choose"] = picks_from_routes(D, [Q[i] for i in te], names)
        for name, p in picks.items():
            pooled.setdefault(name, []).append((te, p))
    for name, lst in pooled.items():
        te = np.concatenate([t for t, _ in lst]); p = np.concatenate([x for _, x in lst]); valid = p >= 0
        if not valid.all(): p = np.where(valid, p, np.argmax(np.where(D.sub(te).ok, D.sub(te).T, -np.inf), axis=1))
        st = regret_stats(D.sub(te), p); st["invalid"] = int((~valid).sum()); rows.append(("interpolation (5-fold)", name, st))
    # extrapolation: train on the smaller 60% by dense FLOP, test on the largest 40%
    for q in (0.5, 0.65):
        thr = np.quantile(work, q); tr = np.where(work <= thr)[0]; te = np.where(work > thr)[0]
        evaluate(D, tr, te, f"extrapolation (train log10 FLOP <= {thr:.1f}: {len(tr)} q; test {len(te)} q)", rows, Q, a.tune, a.table, a.tmp)
    # leave-family-out: train on random equations, test on the experiment equations (and the reverse)
    gr = np.array([q["group"] for q in Q])
    if (gr == "exp").any() and (gr == "rand").any():
        evaluate(D, np.where(gr == "rand")[0], np.where(gr == "exp")[0], "train random equations -> test experiment equations", rows, Q, a.tune, a.table, a.tmp)
    last = None
    for tag, name, s in rows:
        if tag != last: print(f"\n{tag}"); print(f"  {'policy':<20}{'mean':>9}{'geo':>9}{'p90':>9}{'worst':>10}{'sum-ratio':>11}{'best %':>8}{'n':>6}{'inval':>6}"); last = tag
        print(f"  {name:<20}{s['mean']*100:8.1f}%{s['geo']*100:8.1f}%{s['p90']*100:8.0f}%{s['worst']*100:9.0f}%{s['sum']*100:10.1f}%{s['win']*100:7.0f}%{s['n']:6d}{s.get('invalid',0):6d}")
    if a.dump or a.prior_out:
        M = fit_softmax(D, **cv_select(D, SM_GRID, fit_softmax, pred_softmax)); L = fit_loglinear(D, **cv_select(D, LL_GRID, fit_loglinear, pred_loglinear)); T = fit_tree(D, 4)
        Lp = dict(L); Lp["routes"] = routes
        if a.prior_out: json.dump(prior_json(Lp), open(a.prior_out, "w")); print("wrote", a.prior_out)
        if a.dump:
            json.dump({"features": NAMES, "routes": routes, "softmax": {k: np.asarray(v).tolist() for k, v in M.items()}, "loglinear": {k: np.asarray(v).tolist() for k, v in L.items()}, "tree": T}, open(a.dump, "w"))
            print("\nwrote", a.dump)

if __name__ == "__main__":
    main()
