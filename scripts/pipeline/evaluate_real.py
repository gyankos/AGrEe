#!/usr/bin/env python3
"""evaluate_real.py - the runtime predictions of the models against what the machine really did, on the ACTUAL data, next to Python.

Per experiment case (the rows of a bench_yaml results CSV), one output row with
  INPUT        the case's structural features (from the training table, when the case is in it) and the attrs of the experiment
  ESTIMATE     the model's predicted time of the route it picks: CART expert (expert_stack --dump predictions) or the dual-head expert (median X, sigma, T_hat = X + k*sigma, status)
  TRAINING     measured time of that route in the training table (median and MAD over the repeated rows; the "actual runtime from the training")
  OUTCOME      the C++ run of the experiment (median_ms of the auto/gate/open runs, median over the repetitions) and the best measured route of the table (oracle) -> regret
  PYTHON       the best Python variant of the same case (python.csv: min over variants of median_ms) and the ratio C++ / Python, with the project verdict (bench_common.verdict, MADs when the CSVs hold repetitions)

  evaluate_real.py --results cpp_gate.csv [cpp_open.csv ...] --python python.csv --table table.csv [table2.csv ...] [--dualhead DIR] [--cart-preds preds.csv] [--picks picks.csv] [--out out.csv] [--summary out.json]
  --picks: optional CSV (case,route) with the route the auto engine really took (bench_yaml --dot, or the debug log); without it the model's OWN argmin / policy pick is evaluated (what it would choose),
           and the C++ outcome column is still the real end-to-end time of the case. Rows of cases missing from the table keep empty model columns (reported, not guessed).
Nothing is measured here; every number comes from files, so the run is repeatable and can be shared."""
import argparse, json, math, os, sys
import numpy as np, pandas as pd
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from metaexpert import load_table, truth_verdict, stats_from_head, decide_stats, STATUS_NAMES
from metaexpert.train_eval import load as load_dh, align


def case_key(name):
    """Experiment case names and table case names differ ('spmm_n512_d0.1' vs 'eq|...|S:..'); a shared key is optional: --casemap CSV (exp_case,table_case). Default: exact name."""
    return str(name)


def load_results(paths, python_csv, phase='fwd'):
    cpp = pd.concat([pd.read_csv(p).assign(_src=os.path.basename(p)) for p in paths], ignore_index=True); cpp = cpp[cpp.phase == phase] if 'phase' in cpp else cpp
    g = cpp.groupby(['case', '_src']).median_ms.agg(['median', lambda v: float(np.median(np.abs(v - np.median(v)))), 'count']); g.columns = ['cpp_ms', 'cpp_mad', 'cpp_n']; g = g.reset_index()
    py = pd.read_csv(python_csv); py = py[py.phase == phase] if 'phase' in py else py
    pv = py.groupby(['case', 'variant']).median_ms.median().reset_index(); best = pv.loc[pv.groupby('case').median_ms.idxmin()].rename(columns={'median_ms': 'py_ms', 'variant': 'py_best_variant'})
    pm = py.groupby('case').median_ms.apply(lambda v: float(np.median(np.abs(v - np.median(v))))).rename('py_mad').reset_index()
    return g, best.merge(pm, on='case')


def main(argv=None):
    ap = argparse.ArgumentParser(); ap.add_argument('--results', nargs='+', required=True); ap.add_argument('--python', required=True); ap.add_argument('--table', nargs='+', required=True)
    ap.add_argument('--dualhead'); ap.add_argument('--cart-preds'); ap.add_argument('--picks'); ap.add_argument('--casemap'); ap.add_argument('--phase', default='fwd')
    ap.add_argument('--out', default='evaluate_real.csv'); ap.add_argument('--summary'); ap.add_argument('--k', type=float, default=0.0); ap.add_argument('--at', type=float, default=0.002); ap.add_argument('--rt', type=float, default=0.05)
    a = ap.parse_args(argv)
    cpp, py = load_results(a.results, a.python, a.phase); cmap = {}
    if a.casemap: cmap = dict(pd.read_csv(a.casemap).values[:, :2])
    ds = load_table(a.table); cells = ds.cells(); gid = {n: i for i, n in enumerate(ds.group_names)}; by_g = ds.cells_by_group()
    X = pd.DataFrame(ds.Xg, columns=ds.feature_names, index=ds.group_names)
    mdl = meta = None; mm = bb = None
    if a.dualhead:
        mdl, meta = load_dh(a.dualhead); dsa = align(ds, meta); ca = dsa.cells(); mm, bb = mdl.predict(dsa.Xg[ca['g']], ca['a']); Xm, sg, _ = stats_from_head(mm, bb); aids = {n: i for i, n in enumerate(meta['actions'])}
        cell_pos = {(int(g), int(act)): i for i, (g, act) in enumerate(zip(ca['g'], ca['a']))}
    picks = dict(pd.read_csv(a.picks).values[:, :2]) if a.picks else {}
    cartp = pd.read_csv(a.cart_preds) if a.cart_preds else None
    rows = []
    for _, r in cpp.iterrows():
        case = r['case']; tcase = cmap.get(case, case_key(case)); o = {'case': case, 'src': r['_src'], 'cpp_ms': r.cpp_ms, 'cpp_mad': r.cpp_mad, 'cpp_n': r.cpp_n, 'table_case': tcase if tcase in gid else None}
        p = py[py.case == case]
        if len(p): o.update({'py_ms': float(p.py_ms.iloc[0]), 'py_best_variant': p.py_best_variant.iloc[0], 'py_mad': float(p.py_mad.iloc[0]), 'cpp_over_py': r.cpp_ms / float(p.py_ms.iloc[0]),
                             'verdict_vs_py': truth_verdict(r.cpp_ms, r.cpp_mad, float(p.py_ms.iloc[0]), float(p.py_mad.iloc[0]), a.at, a.rt)})
        if tcase in gid:
            g = gid[tcase]; idx = by_g[g]; med = cells['med'][idx]; mad = cells['mad'][idx]; b = int(np.argmin(med)); o.update({k: float(v) for k, v in X.loc[tcase].items() if k in ('N', 'k', 'flops', 'nnz', 'out_cells', 'q.nops', 'case.ndv_dense')})
            o.update({'oracle_route': ds.action_names[cells['a'][idx][b]], 'oracle_ms': med[b], 'cpp_over_oracle': r.cpp_ms / med[b]})
            pick_route = picks.get(case)
            if mdl is not None:
                ci = [cell_pos[(g, a_)] for a_ in cells['a'][idx] if (g, a_) in cell_pos]
                if ci:
                    cj = np.array(ci); pk, st, th, _ = decide_stats(Xm[cj], sg[cj], a.at, a.rt, 2.0, a.k); sel = idx[pk] if len(idx) == len(cj) else None
                    name = meta['actions'][ca['a'][cj][pk]]; o.update({'model_route': name, 'model_status': STATUS_NAMES[st], 'model_X_ms': float(Xm[cj][pk]), 'model_sigma_ms': float(sg[cj][pk]), 'model_That_ms': th})
                    j = [i for i in idx if ds.action_names[cells['a'][i]] == name]
                    if j: o.update({'train_route_ms': float(cells['med'][j[0]]), 'train_route_mad': float(cells['mad'][j[0]]), 'train_route_n': int(cells['cnt'][j[0]]), 'model_over_train': float(Xm[cj][pk] / cells['med'][j[0]]), 'model_pick_over_oracle': float(cells['med'][j[0]] / med[b])})
            if pick_route:
                j = [i for i in idx if ds.action_names[cells['a'][i]].split('|')[0] == pick_route.split('|')[0]]
                if j: o.update({'picked_route': pick_route, 'picked_train_ms': float(cells['med'][j[0]]), 'picked_train_over_oracle': float(cells['med'][j[0]] / med[b])})
        rows.append(o)
    df = pd.DataFrame(rows); df.to_csv(a.out, index=False); S = {'rows': int(len(df)), 'rows_in_table': int(df.table_case.notna().sum())}
    if 'cpp_over_py' in df: S['cpp_over_python_geomean'] = float(np.exp(np.log(df.cpp_over_py.dropna()).mean())); S['verdict_vs_py'] = df.verdict_vs_py.value_counts().to_dict()
    if 'cpp_over_oracle' in df: S['cpp_over_oracle_geomean'] = float(np.exp(np.log(df.cpp_over_oracle.dropna()).mean()))
    if 'model_over_train' in df: S['model_over_train_median'] = float(df.model_over_train.median()); S['model_pick_over_oracle_geomean'] = float(np.exp(np.log(df.model_pick_over_oracle.dropna()).mean()))
    print(json.dumps(S, indent=1)); 
    if a.summary: json.dump(S, open(a.summary, 'w'), indent=1)
    return df, S


if __name__ == '__main__': main()
