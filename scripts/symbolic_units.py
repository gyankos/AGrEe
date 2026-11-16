#!/usr/bin/env python3
"""symbolic_units.py - unit-aware symbolic regression of the per-route TIME (FastSymbolicGP, MIT, https://github.com/nandelic2022/FastSymbolicGP) on RAW structural quantities, to see which cost equations the data prefers.

Dimensions: the library tracks dimensions only (no scale), over SI base symbols.  We map  seconds -> s (target and fixed overhead),  elements / cells / nonzeros -> mol  (a count),  flops -> cd  (a count of operations),
so a typed expression is forced into the cost-model form  t = c0 [s] + c1 [s/flop] * flops + c2 [s/elem] * elems + ... , with products / ratios of quantities allowed only when the dimensions work out;
the constants have typed bounds (constant_units).  Loss rmsle (a log error, the metric we score on); the held-out split is the base cases never seen by the search.
Compared on the held-out rows of each route: the shipped model est_ms, est_ms * per-route scale (median ln(ms/est) of the train rows), and the symbolic time.  Output: formulas, errors, and (--export DIR) the C / C++ code of each model.
  python symbolic_units.py <exp_dir> [suffix=9] [--routes N=6] [--pop 150] [--gens 25] [--want coo|dense|any] [--export DIR] [--src PATH_TO_FastSymbolicGP/src]
needs abl_train_est_<S>.csv, abl_test_est_<S>.csv (see symbolic_cost.py), numpy + scikit-learn + fastsymbolicgp (pip install fastsymbolicgp, or --src <clone>/src)."""
import argparse, os, sys
import numpy as np, pandas as pd

# column -> unit; only quantities that are counts of flops / elements or dimensionless ratios
FLOP = ['dflops', 'chain_dflops', 'chain_sflops', 'work']
ELEM = ['nnz', 'nnzN', 'anumel', 'out_cells', 'cells_big', 'numel']
RATIO = ['density']


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('exp'); ap.add_argument('suffix', nargs='?', default='9'); ap.add_argument('--routes', type=int, default=6); ap.add_argument('--pop', type=int, default=150)
    ap.add_argument('--gens', type=int, default=25); ap.add_argument('--want', default='any'); ap.add_argument('--thr', type=int, default=1); ap.add_argument('--export'); ap.add_argument('--src'); ap.add_argument('--seed', type=int, default=1)
    ap.add_argument('--max-rows', type=int, default=1500); a = ap.parse_args()
    if a.src: sys.path.insert(0, a.src)
    from fastsymbolicgp import FastSymbolicRegressor
    tr = pd.read_csv(f'{a.exp}/abl_train_est_{a.suffix}.csv', low_memory=False); ts = pd.read_csv(f'{a.exp}/abl_test_est_{a.suffix}.csv', low_memory=False)
    def prep(d): d = d[(d.thr == a.thr) & (d.want.astype(str) == a.want) & d.est_ms.notna() & (d.est_ms > 0) & (d.ms > 0)].copy(); d['lr'] = np.log(d.ms / d.est_ms); return d
    tr, ts = prep(tr), prep(ts); feats = [c for c in FLOP + ELEM + RATIO if c in tr.columns and tr[c].notna().mean() > .95 and tr[c].nunique() > 3]
    unit = {c: ('cd' if c in FLOP else 'mol' if c in ELEM else '1') for c in feats}; print('features', {c: unit[c] for c in feats}, '| rows train/test', len(tr), len(ts))
    med = tr.groupby('route').lr.median(); rows = []
    for k in [r for r, n in tr.route.value_counts().items() if n >= 120]:
        s = ts[ts.route == k]
        if len(s): rows.append((np.abs(s.lr - med.get(k, 0)).median(), k))
    rows.sort(reverse=True); out = []
    for _, k in rows[:a.routes]:
        g = tr[tr.route == k]; s = ts[ts.route == k]
        if len(g) > a.max_rows: g = g.sample(a.max_rows, random_state=a.seed)
        X = g[feats].fillna(0).astype(float); y = (g.ms / 1e3).values            # seconds
        m = FastSymbolicRegressor(function_set=('add', 'sub', 'mul', 'div', 'sqrt'), population_size=a.pop, generations=a.gens, feature_units=unit, target_unit='s', unit_policy='enforce', typed_generation='auto',
                                  constant_units={'s': (0.0, 1e3), 's/cd': (0.0, 1e-3), 's/mol': (0.0, 1e-3), '1': (-10.0, 10.0)}, metric='rmsle', random_state=a.seed, verbose=0)
        try: m.fit(X, y)
        except Exception as e: print(f'{k}: fit failed: {str(e)[:120]}'); continue
        pred = np.maximum(m.predict(s[feats].fillna(0).astype(float)) * 1e3, 1e-4); e_sym = np.abs(np.log(pred / s.ms)).median(); e_cur = np.abs(np.log(s.est_ms / s.ms)).median(); e_scale = np.abs(s.lr - med.get(k, 0)).median()
        out.append(dict(route=k, n_test=len(s), current=e_cur, per_route_scale=e_scale, symbolic=e_sym, expr=m.get_expression()))
        print(f'{k:34s} n_test={len(s):5d} current {e_cur:.3f} | scale {e_scale:.3f} | symbolic(units) {e_sym:.3f}\n    t[s] = {m.get_expression()}', flush=True)
        if a.export: os.makedirs(a.export, exist_ok=True); m.export_cpp(os.path.join(a.export, k.replace('.', '_') + '.cpp'))
    if out: d = pd.DataFrame(out); print('\nmedian: current %.3f | per-route scale %.3f | symbolic %.3f' % (d.current.median(), d.per_route_scale.median(), d.symbolic.median()))


if __name__ == '__main__': main()
