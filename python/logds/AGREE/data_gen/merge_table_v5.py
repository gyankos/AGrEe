#!/usr/bin/env python3
"""Merge the measurements of the new backward pattern routes into table v4 -> v5.
 - v4 rows stay (competitors: legacy / plan.* / ndvec / stream ...); v4's own sddmm.pattern.dense rows are replaced by the re-measurement of the same session as the new routes.
 - the new rows (--opat) are joined on (case, route, want); rows with a bind suffix ('@') are kept only when v4 has the same case (no competitors otherwise: they would corrupt the per-case best).
 - grid / recorded-query / fill tables (--extra) carry ALL routes of their cases (one session): appended as they are.
 - pat_ratio = pat_nnz / out_cells everywhere; pat_rows copied from the new rows of the same base case (old rows without a pattern: 0).
usage: merge_table_v5.py v4.csv out.csv --opat opat_new.csv --extra pg2.csv rq.csv [bwdfill.csv]"""
import argparse, pandas as pd, numpy as np
ap = argparse.ArgumentParser(); ap.add_argument('v4'); ap.add_argument('out'); ap.add_argument('--opat'); ap.add_argument('--extra', nargs='*', default=[])
a = ap.parse_args()
v4 = pd.read_csv(a.v4, low_memory=False); on = pd.read_csv(a.opat, low_memory=False)
key = ['case', 'route', 'want']
new_cases = set(on.case)
v4_keep = v4[~(v4.route.eq('sddmm.pattern.dense') & v4.case.isin(new_cases))]
on = on[~on.case.str.contains('@') | on.case.isin(set(v4.case))]
parts = [v4_keep, on]
for f in a.extra:
    d = pd.read_csv(f, low_memory=False); parts.append(d)
t = pd.concat(parts, ignore_index=True, sort=False)
t = t.drop_duplicates(subset=key, keep='last')
base = lambda s: s.str.split(':').str[0].str.split('@').str[0]
pr = on.assign(b=base(on.case)).groupby('b').pat_rows.first()
t['pat_ratio'] = np.where((t.pat_nnz > 0) & (t.out_cells > 0), t.pat_nnz / t.out_cells, 0.0)
t['pat_rows'] = t.pat_rows.where(t.pat_rows.notna(), base(t.case).map(pr)).fillna(0.0)
for c in ['pat_dflops', 'pat_fwork', 'pat_opcells', 'pat_work_lo', 'pat_work_hi', 'cells_big']:
    if c in t: t[c] = t[c].fillna(0.0)
t.to_csv(a.out, index=False)
print(a.out, t.shape, 'cases', t.case.nunique(), 'routes', t.route.nunique(), 'opat rows', int((t.opat == 1).sum()))
