#!/usr/bin/env python3
"""diagnose_1c.py - what goes wrong in the 1c ablation (the REAL automatic pick, decision + kernel + delivery) for L1 / L2 / L3 (baseline / cost / L3; also student, studentok, gateway if present).
  diagnose_1c.py --table table.csv --ablation DIR --out OUT [--py3 python_thin_cells.csv.gz] [--top 15]
Per variant and case: auto_ms (measured end to end), the route it picked, the oracle C route (fastest measured route of ANY delivery, stream.* allowed) and its time.
The excess time of a case is split in
  wrong route      = table time of the picked route - oracle C            (the decision chose a slower route)
  decision/delivery = auto_ms - table time of the picked route              (decision, feature extraction, binding, conversion: the cost of deciding and of the cold call)
Output: OUT/diagnosis.md and OUT/diagnosis_cases.csv. Route names are compared only here (report code), never on the decision path."""
import argparse, glob, os, sys
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(__file__))
from bench_common import gm, md_table
ap = argparse.ArgumentParser(); ap.add_argument('--table', required=True); ap.add_argument('--ablation', required=True); ap.add_argument('--out', required=True)
ap.add_argument('--py3'); ap.add_argument('--top', type=int, default=15); a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
t = pd.read_csv(a.table, usecols=['case', 'route', 'want', 'ms', 'status', 'dflops'], low_memory=False)
t = t[(t.status == 'ok') & ~t.case.str.contains(':bwd|cover\\.')]
oc = t.loc[t.groupby('case').ms.idxmin()].set_index('case'); ob = t[(t.want == 'dense') & ~t.route.str.contains('stream')]; ob = ob.loc[ob.groupby('case').ms.idxmin()].set_index('case'); DFL = t.drop_duplicates('case').set_index('case').dflops
tab = t[t.want == 'dense'].groupby(['case', 'route']).ms.min()   # the DELIVERED format of the automatic call is dense: the picked route's table time must be its DENSE-delivery row (output materialisation included); no dense row (skipped_mem, failed) -> NaN = not evaluable, never a loss
py = None
if a.py3:
    p = pd.read_csv(a.py3); p = p.rename(columns=lambda c: c[:-4] if c.endswith('_med') else c).drop_duplicates('case').set_index('case')
    ok = lambda s: s.where(s >= 0); py = pd.concat([ok(p.einsum_tot).where(p.einsum_status == 'ok'), ok(p.torch_dense_tot), ok(p.torch_csr_tot), ok(p.scipy_csr_tot)], axis=1).min(axis=1)
rows = []
for f in sorted(glob.glob(os.path.join(a.ablation, 'ab_*_*.csv'))):
    v, s = os.path.basename(f)[3:-4].rsplit('_', 1)
    if v.endswith('_notier'): continue
    d = pd.read_csv(f); d = d[~d.case.str.contains(':bwd|cover\\.')]
    for r in d.itertuples():
        c = r.case; pick = getattr(r, 'pick', ''); a_ms = float(r.auto_ms) if r.auto_ms == r.auto_ms else np.nan
        tp = tab.get((c, pick), np.nan) if isinstance(pick, str) else np.nan
        rows.append(dict(variant=v, split=s, case=c, family=c.split('_')[0], pick=pick, auto_ms=a_ms, pick_table_ms=tp, oracle_route=ob.route.get(c, ''), oracle_ms=ob.ms.get(c, np.nan), oracle_C_ms=oc.ms.get(c, np.nan), oracle_C_route=oc.route.get(c, ''), dflops=DFL.get(c, np.nan),
                         python_ms=py.get(c, np.nan) if py is not None else np.nan))
D = pd.DataFrame(rows)
if D.empty: sys.exit('no ab_<variant>_<split>.csv in ' + a.ablation)
D['excess_ms'] = D.auto_ms - D.oracle_ms; D['route_loss_ms'] = (D.pick_table_ms - D.oracle_ms).clip(lower=0); D['overhead_ms'] = D.auto_ms - D.pick_table_ms
D['same_route'] = D.pick == D.oracle_route; D['ratio'] = D.auto_ms / D.oracle_ms; D['delivery_gap_ms'] = D.oracle_ms - D.oracle_C_ms; D['tier'] = pd.cut(D.dflops, [-1, 1e5, 1e6, 1e8, np.inf], labels=['<=1e5', '1e5-1e6', '1e6-1e8', '>1e8'])
D.to_csv(os.path.join(a.out, 'diagnosis_cases.csv'), index=False, float_format='%.6g')
out = ['# 1c diagnosis: where the automatic pick loses (it delivers a DENSE result: the reachable reference is oracle A = fastest measured DENSE-delivery route WITHOUT stream.* (auto never selects stream.*); oracle C = any delivery, stream allowed, is a lower bound it cannot reach)\n',
       'excess = auto_ms - oracle A; **wrong route** = picked route\'s table time - oracle A (decision quality); **delivery gap** = oracle A - oracle C (what a sparse/any delivery would save; not a decision error); **decision/delivery** = auto_ms - picked route\'s table time (cost of deciding + cold call). Sums in ms over the held-out cases.\n']
rr = []
for v, g in D.groupby('variant', sort=False):
    g = g[g.auto_ms.notna() & g.oracle_ms.notna()]; sp = g[g.python_ms.notna()]
    rr.append([v, len(g), f'{gm(g.ratio):.1f}', f'{g.auto_ms.sum():.2f}', f'{g.oracle_ms.sum():.3f}', f'{g.oracle_C_ms.sum():.3f}', f'{g.route_loss_ms.sum():.2f}', f'{g.overhead_ms.clip(lower=0).sum():.2f}', f'{100 * g.same_route.mean():.0f}%',
               f'{100 * (sp.auto_ms <= sp.python_ms).mean():.0f}%' if len(sp) else '-', f'{gm(sp.python_ms / sp.auto_ms):.2f}x' if len(sp) else '-'])
out += [md_table(['variant', 'cases', 'geomean time/oracle A', 'sum auto (ms)', 'sum oracle A (ms)', 'sum oracle C (ms)', 'wrong-route loss (ms)', 'decision/delivery (ms)', 'pick = oracle A route', 'faster than Python', 'geomean speed-up vs Python'], rr)]
for v, g in D.groupby('variant', sort=False):
    g = g[g.auto_ms.notna() & g.oracle_ms.notna()]
    out += [f'\n## {v}\n', '**by size tier (dflops)**\n', md_table(['tier', 'cases', 'geomean time/oracle', 'sum auto (ms)', 'sum oracle (ms)', 'wrong-route loss (ms)', 'decision/delivery (ms)', 'median decision/delivery (us)'],
            [[str(k), len(h), f'{gm(h.ratio):.1f}', f'{h.auto_ms.sum():.2f}', f'{h.oracle_ms.sum():.3f}', f'{h.route_loss_ms.sum():.2f}', f'{h.overhead_ms.clip(lower=0).sum():.2f}', f'{1e3 * h.overhead_ms.median():.1f}'] for k, h in g.groupby('tier', observed=True)])]
    out += ['\n**by family**\n', md_table(['family', 'cases', 'geomean time/oracle', 'pick = oracle route', 'wrong-route loss (ms)', 'decision/delivery (ms)'],
            [[k, len(h), f'{gm(h.ratio):.1f}', f'{100 * h.same_route.mean():.0f}%', f'{h.route_loss_ms.sum():.2f}', f'{h.overhead_ms.clip(lower=0).sum():.2f}'] for k, h in g.groupby('family')])]
    top = g.sort_values('excess_ms', ascending=False).head(a.top)
    out += [f'\n**{a.top} cases with the largest excess**\n', md_table(['case', 'auto (ms)', 'oracle A (ms)', 'picked route', 'oracle A route', 'picked route table (ms)', 'python (ms)'],
            [[r.case, f'{r.auto_ms:.3g}', f'{r.oracle_ms:.3g}', r.pick, r.oracle_route, f'{r.pick_table_ms:.3g}', f'{r.python_ms:.3g}'] for r in top.itertuples()])]
    wr = g[g.route_loss_ms > 0].groupby(['pick', 'oracle_route']).agg(n=('case', 'size'), loss=('route_loss_ms', 'sum')).sort_values('loss', ascending=False).head(8)
    out += ['\n**most costly (pick -> oracle) confusions**\n', md_table(['picked', 'oracle A', 'cases', 'loss (ms)'], [[i[0], i[1], r.n, f'{r.loss:.3g}'] for i, r in wr.iterrows()])]
open(os.path.join(a.out, 'diagnosis.md'), 'w').write('\n'.join(out) + '\n'); print('\n'.join(out[:3]))
