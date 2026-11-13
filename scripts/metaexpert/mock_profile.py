#!/usr/bin/env python3
"""Mines the perturbation profile of the REAL data that the mock world reproduces (nothing is measured; files are read):
  est misfit        ln(ms / est_ms) of the fitted cost model: per-route offset (mean, sd), size drift, within-route residual sd and its LEARNABLE share (out-of-fold boosted trees, folds grouped by case)
  sessions          rowmeasure passes: per-pass offset sd (session factor), residual after removing it (robust sigma, tail mixture, skew)
  failures          non-ok share of the table (by status), case-level failure rate of the repeated passes (failed.log)
  mine_profile(table, est, rowmeasure_csvs[, failed_log]) -> dict ; written as JSON and read back by meta_mock.make_meta_mock(profile=...)."""
import argparse, json, os, sys
import numpy as np, pandas as pd


def _robust_sigma(x): return float(1.4826 * np.median(np.abs(x - np.median(x))))


def mine_profile(table_csv, est_csv, rowmeasure_csvs, failed_log=None, max_routes=40, seed=0):
    P = {'source': {'table': os.path.basename(table_csv), 'est': os.path.basename(est_csv), 'rowmeasure': [os.path.basename(p) for p in rowmeasure_csvs]}}
    t = pd.read_csv(table_csv, low_memory=False, usecols=['case', 'route', 'want', 'bwd', 'ms', 'status']); P['table_status_share'] = (t.status.value_counts() / len(t)).round(6).to_dict()
    e = pd.read_csv(est_csv, low_memory=False); e = e[(e.ms > 0) & (e.est_ms > 0)].copy(); e['r'] = np.log(e.ms / e.est_ms); e['lf'] = np.log10(e.flops.clip(lower=1))
    rs = e.groupby('route').r.agg(['count', 'mean', 'std']); rs = rs[rs['count'] >= 30]
    drift = np.polyfit(e.lf, e.r, 1)
    P['est_misfit'] = {'mean': float(e.r.mean()), 'sd': float(e.r.std()), 'robust_sigma': _robust_sigma(e.r), 'skew': float(e.r.skew()), 'route_offset_mean': float(rs['mean'].mean()), 'route_offset_sd': float(rs['mean'].std()),
                       'within_route_sd': float(rs['std'].median()), 'drift_per_decade_flops': float(drift[0]), 'p01': float(e.r.quantile(.01)), 'p99': float(e.r.quantile(.99)), 'n_rows': int(len(e)), 'n_routes': int(len(rs))}
    # learnable share of the within-route residual: per-route forests like the project's experts (30 trees, leaf 3), OOF with folds grouped by case, on the largest routes
    from sklearn.ensemble import RandomForestRegressor
    num = [c for c in e.columns if e[c].dtype.kind in 'fiub' and c not in ('ms', 'est_ms', 'r', 'lf')]; const = e.groupby('case')[num].nunique(dropna=False).max(); feats = [c for c in num if const[c] <= 1 or c == 'bwd']
    top = e.route.value_counts().head(max_routes).index; ys, us, cs_, rk = [], [], [], []
    for rt_ in top:
        g = e[e.route == rt_]
        if len(g) < 200: continue
        X = g[feats].astype(np.float32).fillna(0).values; y = (g.r - g.r.mean()).values; fold = pd.factorize(g.case)[0] % 3; oof = np.zeros(len(g))
        for k in range(3): oof[fold == k] = RandomForestRegressor(n_estimators=30, min_samples_leaf=3, n_jobs=1, random_state=seed).fit(X[fold != k], y[fold != k]).predict(X[fold == k])
        ys.append(y); us.append(y - oof); cs_.append(g.case.values); rk.append(np.full(len(g), len(rk)))
    y = np.concatenate(ys); u = pd.Series(np.concatenate(us)); cc = np.concatenate(cs_); cm = u.groupby(cc).transform('mean'); cn = u.groupby(cc).transform('size'); big = cn >= 8
    P['est_misfit']['learnable_share_oof_r2'] = float(max(0.0, 1 - np.var(u) / np.var(y))); P['est_misfit']['unlearnable_sd'] = float(np.std(u)); P['est_misfit']['unlearnable_case_shared_sd'] = float(np.std(cm[big]))
    P['est_misfit']['unlearnable_route_within_case_sd'] = float(np.std((u - cm)[big])); P['est_misfit']['learn_rows_used'] = int(len(y)); P['est_misfit']['learn_routes_used'] = int(len(ys)); P['est_misfit']['learner'] = 'per-route RandomForest(30 trees, leaf 3), 3 folds grouped by case'
    g = t[t.status == 'ok'].copy(); g = g[g.ms > 0]; k_ = g.groupby(['case', 'want', 'bwd']).route.transform('nunique'); g = g[k_ >= 3]; gg = g.groupby(['case', 'want', 'bwd'])
    sd = gg.ms.apply(lambda v: float(np.log(v).std())); gap = gg.ms.apply(lambda v: float(np.log(np.sort(v.values)[1] / np.sort(v.values)[0])))
    P['route_spread'] = {'routes_per_query_median': float(g.groupby(['case', 'want', 'bwd']).route.nunique().median()), 'within_case_sd_ln_ms_median': float(sd.median()), 'gap2_ln_quantiles': {str(q): float(gap.quantile(q)) for q in (.1, .25, .5, .75, .9)},
                         'share_gap_below_5pct': float((gap < np.log(1.05)).mean())}
    # sessions (rowmeasure passes)
    ps = []
    for i, p in enumerate(rowmeasure_csvs):
        d = pd.read_csv(p, low_memory=False, usecols=['case', 'route', 'want', 'ms', 'status', 'bwd']); d = d[(d.status == 'ok') & (d.ms > 0)].copy(); d['pass'] = i; ps.append(d)
    A = pd.concat(ps); piv = A.pivot_table(index=['case', 'route', 'want', 'bwd'], columns='pass', values='ms'); full = piv.dropna(); L = np.log(full); dev = L.sub(L.median(axis=1), axis=0); off = dev.median(); res = dev.sub(off, axis=1).values.ravel()
    ratio = full.max(axis=1) / full.min(axis=1); sg = _robust_sigma(res); out = np.abs(res) > 3 * sg
    P['sessions'] = {'n_passes': int(len(rowmeasure_csvs)), 'cells_all_passes': int(len(full)), 'pass_offsets': [float(x) for x in off.values], 'pass_offset_sd': float(off.std()), 'within_robust_sigma': sg, 'within_sd': float(res.std()),
                     'skew': float(pd.Series(res).skew()), 'outlier_prob': float(out.mean()), 'outlier_pos_share': float((res[out] > 0).mean()) if out.any() else 0.5, 'outlier_median_abs': float(np.median(np.abs(res[out]))) if out.any() else 0.0,
                     'max_over_min_median': float(ratio.median()), 'max_over_min_p90': float(ratio.quantile(.9)), 'max_over_min_p99': float(ratio.quantile(.99))}
    nf = None
    if failed_log and os.path.exists(failed_log):
        lines = [l.split() for l in open(failed_log) if l.strip()]; cases = {l[1] for l in lines if len(l) > 1}; allc = A.case.nunique() + len(cases); nf = {'failed_case_lines': len(lines), 'distinct_failed_cases': len(cases), 'cases_total_est': int(allc), 'case_fail_rate': len(cases) / max(1, allc)}
    P['failures'] = {'table_non_ok_share': float(1 - (t.status == 'ok').mean()), 'rowmeasure': nf}; return P


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('--table', required=True); ap.add_argument('--est', required=True); ap.add_argument('--rowmeasure', nargs='+', required=True); ap.add_argument('--failed'); ap.add_argument('--out', required=True)
    a = ap.parse_args(); P = mine_profile(a.table, a.est, a.rowmeasure, a.failed); json.dump(P, open(a.out, 'w'), indent=1); print(json.dumps(P, indent=1))
