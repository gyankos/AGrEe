#!/usr/bin/env python3
"""symbolic_cost.py - genetic-programming symbolic regression of what the shipped cost model misses.

The engine is the protected-operator GP regressor supplied by the project owner (safe ln / exp / sqrt / inverse, square, cube, + - *; y = scale * Tree + offset with scale / offset solved in closed form;
tournament selection, subtree crossover / mutation, size penalty), generalised from one input t to a feature matrix: the terminal TIME becomes VAR(i), column i of X.
Target per route: the residual r = ln(ms / est_ms) - m_route (m_route = the median of ln(ms / est_ms) of the route's TRAIN rows: the per-route scale).  The cost model's est_ms comes from `tune_routes fit` on the
train split only; the held-out split is never touched by the search.  Inputs: the top --nvars features by |Spearman| with the residual (train), in sign * log1p scale.
Output: per route the discovered formula, its train / held-out median |ln error| next to the per-route scale and next to a depth-3 CART, and a CSV for the follow-up (which terms recur -> candidate terms for the equations).
  python symbolic_cost.py <exp_dir> [suffix=9] [--routes N=8] [--pop 300] [--gens 80] [--nvars 8] [--seed 1] [--out DIR]
needs abl_train_<S>.csv, abl_test_est_<S>.csv (run_gbm.sh data) and abl_train_est_<S>.csv (tune_routes estimate abl_train_<S>.csv --models abl_models_<S>.txt --write ...)."""
import argparse, copy, os, random, sys
import numpy as np

EPS = 1e-9; MAX_VAL = 1e12
def clamp_val(x): return np.clip(np.nan_to_num(x, nan=MAX_VAL, posinf=MAX_VAL, neginf=-MAX_VAL), -MAX_VAL, MAX_VAL)
def safeln(x): return np.log(np.abs(x) + EPS)
def safelog2(x): return np.log2(np.abs(x) + EPS)
def safelog10(x): return np.log10(np.abs(x) + EPS)
def safeexp(x): return np.exp(np.clip(x, -30.0, 30.0))
def safeexp2(x): return np.exp2(np.clip(x, -40.0, 40.0))
def safeexp3(x): return np.power(3.0, np.clip(x, -25.0, 25.0))
def safesqrt(x): return np.sqrt(np.abs(x))
def safeinv(x): return np.where(np.abs(x) < EPS, np.where(x >= 0, 1.0 / EPS, -1.0 / EPS), 1.0 / np.where(np.abs(x) < EPS, 1.0, x))
def square(x): return np.square(np.clip(x, -1e6, 1e6))
def cube(x): return np.power(np.clip(x, -1e4, 1e4), 3.0)
UNARY_OPS = {"safeln": safeln, "exp": safeexp, "safelog2": safelog2, "safelog10": safelog10, "exp2": safeexp2, "exp3": safeexp3, "safesqrt": safesqrt, "safeinv": safeinv, "square": square, "cube": cube}
BINARY_OPS = {"times": np.multiply, "plus": np.add, "diff": np.subtract}
TERMINALS = ["VAR", "CONST"]; NON_TERMINALS = list(UNARY_OPS) + list(BINARY_OPS); ALL_OPS = TERMINALS + NON_TERMINALS
def get_arity(op): return 0 if op in TERMINALS else 2 if op in BINARY_OPS else 1


class Node:
    def __init__(self, op, val=1.0, left=None, right=None, var=0): self.op, self.val, self.left, self.right, self.var = op, val, left, right, var
    def eval(self, X):
        if self.op == "VAR": res = X[:, self.var]
        elif self.op == "CONST": res = np.full(X.shape[0], self.val, dtype=np.float64)
        elif self.op in UNARY_OPS: res = UNARY_OPS[self.op](self.left.eval(X))
        else: res = BINARY_OPS[self.op](self.left.eval(X), self.right.eval(X))
        return clamp_val(res)
    def to_str(self, names):
        if self.op == "VAR": return names[self.var]
        if self.op == "CONST": return f"{self.val:.4g}"
        if self.op in UNARY_OPS: return f"{self.op}({self.left.to_str(names)})"
        return f"({self.left.to_str(names)} {dict(times='*', plus='+', diff='-')[self.op]} {self.right.to_str(names)})"
    def size(self): return 1 + (self.left.size() if self.left else 0) + (self.right.size() if self.right else 0)
    def vars(self): return ({self.var} if self.op == "VAR" else set()) | (self.left.vars() if self.left else set()) | (self.right.vars() if self.right else set())


class Individual:
    def __init__(self, tree): self.tree, self.scale, self.offset, self.fitness = tree, 1.0, 0.0, float("inf")
    def predict(self, X): return self.scale * self.tree.eval(X) + self.offset
    def formula(self, names): return f"{self.scale:.4g} * [{self.tree.to_str(names)}] + ({self.offset:.4g})"


class SymbolicRegressor:
    def __init__(self, seed=42, nvars=1, size_penalty=1e-3, max_size=25): self.rng = random.Random(seed); self.nvars = nvars; self.lam = size_penalty; self.max_size = max_size
    def _random_tree(self, max_depth, grow=True):
        if max_depth <= 0 or (grow and self.rng.random() < 0.3): chosen = "VAR" if self.rng.random() < 0.7 else "CONST"
        else: chosen = self.rng.choice(NON_TERMINALS)
        val = self.rng.uniform(-5.0, 5.0) if chosen == "CONST" else 1.0; var = self.rng.randrange(self.nvars) if chosen == "VAR" else 0; ar = get_arity(chosen)
        return Node(chosen, val, self._random_tree(max_depth - 1, grow) if ar >= 1 else None, self._random_tree(max_depth - 1, grow) if ar == 2 else None, var)
    def _refs(self, node):
        r = []
        for a in ("left", "right"):
            c = getattr(node, a)
            if c: r.append((node, a, c)); r.extend(self._refs(c))
        return r
    def _mutate(self, root):
        root = copy.deepcopy(root); parent, attr, target = self.rng.choice([(None, "root", root)] + self._refs(root)); r = self.rng.random()
        if r < 0.35 and target.op == "CONST": target.val += self.rng.gauss(0.0, 0.5)
        elif r < 0.35 and target.op == "VAR": target.var = self.rng.randrange(self.nvars)
        elif r < 0.70:
            target.op = self.rng.choice([o for o in ALL_OPS if get_arity(o) == get_arity(target.op)])
            if target.op == "CONST": target.val = self.rng.uniform(-5.0, 5.0)
            if target.op == "VAR": target.var = self.rng.randrange(self.nvars)
        else:
            sub = self._random_tree(2, True)
            if parent is None: return sub
            setattr(parent, attr, sub)
        return root
    def _crossover(self, p1, p2):
        child, donor = copy.deepcopy(p1), copy.deepcopy(p2); parent, attr, _ = self.rng.choice([(None, "root", child)] + self._refs(child)); _, _, sub = self.rng.choice([(None, "root", donor)] + self._refs(donor))
        if parent is None: child = sub
        else: setattr(parent, attr, sub)
        return copy.deepcopy(p1) if child.size() > self.max_size else child
    def _evaluate(self, ind, X, y):
        g = ind.tree.eval(X); dg = g - g.mean(); dy = y - y.mean(); den = float(dg @ dg)
        if den < EPS: ind.scale, ind.offset = 0.0, float(y.mean())
        else: ind.scale = float(dg @ dy / den); ind.offset = float(y.mean() - ind.scale * g.mean())
        ind.fitness = float(np.mean((y - (ind.scale * g + ind.offset)) ** 2)) + self.lam * ind.tree.size()
    def fit(self, X, y, pop_size=300, generations=80):
        X = np.asarray(X, float); y = np.asarray(y, float); pop = [Individual(self._random_tree(3, i % 2 == 0)) for i in range(pop_size)]
        for i in pop: self._evaluate(i, X, y)
        best = copy.deepcopy(min(pop, key=lambda i: i.fitness))
        for _ in range(generations):
            pop.sort(key=lambda i: i.fitness)
            if pop[0].fitness < best.fitness: best = copy.deepcopy(pop[0])
            nxt = [copy.deepcopy(i) for i in pop[:max(1, pop_size // 20)]]
            tour = lambda: min(self.rng.sample(pop, 5), key=lambda i: i.fitness)
            while len(nxt) < pop_size:
                t = self._crossover(tour().tree, tour().tree) if self.rng.random() < 0.7 else copy.deepcopy(tour().tree)
                if self.rng.random() < 0.4: t = self._mutate(t)
                c = Individual(t); self._evaluate(c, X, y); nxt.append(c)
            pop = nxt
        return best


def main():
    import pandas as pd
    from scipy.stats import spearmanr
    from sklearn.tree import DecisionTreeRegressor
    ap = argparse.ArgumentParser(); ap.add_argument('exp'); ap.add_argument('suffix', nargs='?', default='9'); ap.add_argument('--routes', type=int, default=8); ap.add_argument('--pop', type=int, default=300)
    ap.add_argument('--gens', type=int, default=80); ap.add_argument('--nvars', type=int, default=8); ap.add_argument('--seed', type=int, default=1); ap.add_argument('--max-rows', type=int, default=1500); ap.add_argument('--ops', choices=['full', 'simple'], default='simple', help='simple: ln, sqrt, square, + - * only (readable terms); full: the whole protected set'); ap.add_argument('--penalty', type=float, default=None); ap.add_argument('--out'); a = ap.parse_args()
    global UNARY_OPS, NON_TERMINALS, ALL_OPS
    if a.ops == 'simple': UNARY_OPS = {k: UNARY_OPS[k] for k in ('safeln', 'safesqrt', 'square')}; NON_TERMINALS = list(UNARY_OPS) + list(BINARY_OPS); ALL_OPS = TERMINALS + NON_TERMINALS
    import warnings; warnings.filterwarnings('ignore')
    tr = pd.read_csv(f'{a.exp}/abl_train_est_{a.suffix}.csv', low_memory=False); ts = pd.read_csv(f'{a.exp}/abl_test_est_{a.suffix}.csv', low_memory=False)
    leak = {'ms', 'flops', 'algo_ms', 'conv_ms', 'bind_ms', 'out_conv_ms', 'est_ms', 'err', 'ms_sd', 'n_reps', 'status', 'ok', 'alg.id', 'H2', 'P4'}
    num = [c for c in tr.columns if tr[c].dtype.kind in 'fi' and c not in leak and not c.endswith('_ms') and tr[c].notna().mean() > .9 and tr[c].nunique() > 2]
    def prep(d): d = d[d.est_ms.notna() & (d.est_ms > 0) & (d.ms > 0)].copy(); d['lr'] = np.log(d.ms / d.est_ms); d['rk'] = d.route + '|' + d.thr.astype(str) + '|' + d.want.astype(str); return d
    tr, ts = prep(tr), prep(ts); med = tr.groupby('rk').lr.median(); tr['m'] = tr.rk.map(med); ts['m'] = ts.rk.map(med).fillna(0)
    F = lambda d, cols: np.sign(d[cols].fillna(0).values) * np.log1p(np.abs(d[cols].fillna(0).values))
    order = [k for k, n in tr.route.value_counts().items() if n >= 300]; res = []; rng = np.random.default_rng(a.seed)
    # routes with the worst held-out residual first: that is where the equations have the most to learn
    worst = sorted(order, key=lambda k: -np.abs(ts[ts.route == k].lr - ts[ts.route == k].m).median() if (ts.route == k).any() else 0)[:a.routes]
    for k in worst:
        g = tr[tr.route == k]; s = ts[ts.route == k]
        if len(g) > a.max_rows: g = g.iloc[rng.choice(len(g), a.max_rows, replace=False)]
        y = (g.lr - g.m).values; Xall = F(g, num); rho = np.array([abs(spearmanr(Xall[:, j], y)[0]) if Xall[:, j].std() > 0 else 0 for j in range(len(num))]); rho = np.nan_to_num(rho)
        sel = list(np.argsort(-rho)[:a.nvars]); names = [num[j] for j in sel]; Xg, Xs = Xall[:, sel], F(s, num)[:, sel]
        reg = SymbolicRegressor(seed=a.seed, nvars=len(sel), size_penalty=a.penalty if a.penalty is not None else (3e-3 if a.ops == 'simple' else 1e-3), max_size=15 if a.ops == 'simple' else 25); best = reg.fit(Xg, y, a.pop, a.gens)
        scale_err = np.abs(s.lr - s.m).median(); sym_err = np.abs(s.lr - s.m - best.predict(Xs)).median()
        t3 = DecisionTreeRegressor(max_depth=3, min_samples_leaf=40, random_state=0).fit(F(tr[tr.route == k], num), (tr[tr.route == k].lr - tr[tr.route == k].m).values); tree_err = np.abs(s.lr - s.m - t3.predict(F(s, num))).median()
        res.append(dict(route=k, n_train=len(g), n_test=len(s), per_route_scale=scale_err, depth3_tree=tree_err, symbolic=sym_err, size=best.tree.size(), vars=';'.join(names[v] for v in sorted(best.tree.vars())), formula=best.formula(names)))
        print(f"{k:34s} n_test={len(s):5d}  scale {scale_err:.3f}  tree {tree_err:.3f}  symbolic {sym_err:.3f}  (size {best.tree.size()}, vars {res[-1]['vars']})\n    d ln(ms/est) = {best.formula(names)}", flush=True)
    df = pd.DataFrame(res); print('\nmedian over these routes: scale %.3f | depth-3 tree %.3f | symbolic %.3f' % (df.per_route_scale.median(), df.depth3_tree.median(), df.symbolic.median()))
    if a.out: os.makedirs(a.out, exist_ok=True); df.to_csv(os.path.join(a.out, 'symbolic_cost.csv'), index=False, float_format='%.5g')


if __name__ == '__main__': main()
