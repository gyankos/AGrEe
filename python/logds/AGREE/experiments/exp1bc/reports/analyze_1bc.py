#!/usr/bin/env python3
"""1b and 1c - Einstein-sum experiments on the structural workloads (families batched, chain3, star, triangle, outer2; forward cases, delivered dense unless stated).
  analyze_1bc.py --table table.csv --py3 py3.csv --manifest manifest2.csv --ablation DIR --out OUT [--margin-us 2]
Inputs   table.csv  every route measured on every case (tune_routes); py3.csv  scale_python3.py (every Python implementation timed FROM THE SAME COO input, conversions inside);
         DIR/ab_<variant>_<split>.csv  run_ablation_cpp.sh (variants baseline, cost, L3, student, each also *_notier), held-out cases only.
All times are MILLISECONDS.  One row = one instance (case).  Dimensions: n, rank, R, nnz, numel (dense size of the sparse operand), density, out_cells; the three with the strongest
|Spearman| correlation with log(time) are reported per family and time column (OUT/dims.csv) and the three strongest for the reference time (cpp_best_ms) are in every instance row (dim1 = major).

1b  Best C++ solution (oracle: the fastest measured route of the delivered format, `stream.*` excluded - `auto` cannot select it) vs best Python solution (min over torch.einsum on densified
    operands, torch dense / CSR, scipy CSR, each incl. its input conversion).  Sparse/dense handling is explicit in the columns: operand formats (roles), delivery, the Python conversion times
    (dens_ms, conv_scipy_ms, conv_torch_ms) and which Python implementation won (py_best_impl).
1c  ForeSum (predictive Einstein-sum query optimizer) ablation, pre- and post-processing included in every time (decision + kernel + delivery):
    baseline | cost model (warm fit, train split only) | L3 = experts + student (ForeSum) | best across the three  - and torch.einsum (densification + einsum) as the comparison.
    Tables: regret against the best C++ solution of 1b (for torch.einsum too), geomean speed-up of each column against torch.einsum, % of queries faster than torch.einsum."""
import sys, os, glob, argparse, math, collections, statistics as st
import numpy as np, pandas as pd
from logds.AGREE.experiments.commons.bench_common import top_dims, gm, md_table, verdict, SCALE_MAD

ap = argparse.ArgumentParser(); ap.add_argument('--table', required=True); ap.add_argument('--py3', required=True); ap.add_argument('--manifest', required=True)
ap.add_argument('--ablation', required=True); ap.add_argument('--out', required=True); ap.add_argument('--margin-us', type=float, default=2.0); ap.add_argument('--at-us', type=float, default=2.0); ap.add_argument('--rt', type=float, default=0.05); ap.add_argument('--es', type=float, default=2.0); a = ap.parse_args()
os.makedirs(a.out, exist_ok=True); MG = a.margin_us * 1e-3
FAM = ['triangle', 'chain3', 'batched', 'star', 'outer2']
# ---- best C++ (oracle) -------------------------------------------------------------------------------------------------------------------------------------------------
t = pd.read_csv(a.table, usecols=['case', 'route', 'want', 'ms', 'status', 'r.native', 'dflops'])
DFL = t.drop_duplicates('case').set_index('case').dflops   # route-independent case feature: the size buckets of the unified table
t = t[(t.status == 'ok') & (~t.case.str.contains(':bwd|cover\\.'))]
# three oracles (all over measured rows of the case, forward only):  A = dense delivery, stream.* excluded (the original convention; `auto` cannot select stream.*)
#   B = dense delivery, stream.* allowed      C = ANY delivery (dense / coo / any), stream.* allowed = what the library can do when the caller accepts the cheapest representation
#   (Python's scipy / torch-CSR results are sparse; forcing a dense result on the C++ side compares unlike things).  C is the reference interpretation of the ablation.
tB = t[(t.want == 'dense') | ((t.want == 'any') & (t['r.native'] == 1))]; tC = t
bestB = tB.loc[tB.groupby('case').ms.idxmin()].set_index('case'); bestC = tC.loc[tC.groupby('case').ms.idxmin()].set_index('case')
t = t[~t.route.str.contains('stream')]
dense = t[(t.want == 'dense') | ((t.want == 'any') & (t['r.native'] == 1))]; native = t[t.want == 'any']
best = dense.loc[dense.groupby('case').ms.idxmin()].set_index('case')
x = pd.read_csv(a.manifest); x['family'] = x.family; x = x.set_index('case')
x['dflops'] = DFL; x['cpp_B_ms'] = bestB.ms; x['cpp_B_route'] = bestB.route; x['cpp_C_ms'] = bestC.ms; x['cpp_C_route'] = bestC.route; x['cpp_C_want'] = bestC.want; x['cpp_best_ms'] = best.ms; x['cpp_best_route'] = best.route; x['cpp_native_best_ms'] = native.groupby('case').ms.min()
def load_py3(path):
    """the Python counterpart of the thin cases, one row per case with the original column names: accepts the old py3 file, python_thin_cells.csv(.gz) (columns *_med) and the per-session python_thin.csv(.gz) (median over its sessions)"""
    d = pd.read_csv(path); d = d.rename(columns={c: c[:-4] for c in d.columns if c.endswith('_med')}).drop(columns=[c for c in d.columns if c in ('session', 'sess')])
    if d.case.duplicated().any():
        num = [c for c in d.columns if c != 'case' and pd.api.types.is_numeric_dtype(d[c])]; txt = [c for c in d.columns if c != 'case' and c not in num]
        d = d.groupby('case', sort=False).agg({**{c: 'median' for c in num}, **{c: 'first' for c in txt}}).reset_index()
    return d.set_index('case')


p = load_py3(a.py3)
ok = lambda s: s.where(s >= 0)
x['py_dens_ms'] = ok(p.dens_ms); x['py_conv_scipy_ms'] = ok(p.conv_scipy_ms); x['py_conv_torch_ms'] = ok(p.conv_torch_ms)
x['torch_einsum_ms'] = ok(p.einsum_tot).where(p.einsum_status == 'ok')            # densification + torch.einsum
x['torch_einsum_kernel_ms'] = ok(p.einsum_ms).where(p.einsum_status == 'ok')      # dense operands free (most favourable reading)
cands = pd.concat({'torch.einsum': ok(p.einsum_tot).where(p.einsum_status == 'ok'), 'torch_dense': ok(p.torch_dense_tot), 'torch_sparse': ok(p.torch_csr_tot), 'scipy_csr': ok(p.scipy_csr_tot)}, axis=1)
x['py_best_ms'] = cands.min(axis=1); x['py_best_impl'] = cands.fillna(np.inf).idxmin(axis=1).where(x.py_best_ms.notna())
# outer2 has sparse delivery in the C++ suite: its dense comparison uses the dense Python implementations only
o2 = x.family == 'outer2'
dn = pd.concat([cands['torch.einsum'], cands['torch_dense']], axis=1)
x.loc[o2, 'py_best_ms'] = dn.min(axis=1)[o2]; x.loc[o2, 'py_best_impl'] = dn.fillna(np.inf).idxmin(axis=1).where(dn.min(axis=1).notna())[o2]
for k in cands: x[f'py_{k}_ms'] = cands[k].where(~o2 | k.startswith('torch') & (k != 'torch_sparse'))   # per Python implementation (outer2: dense ones only, as above)
# MAD of the winning Python implementation (raw MAD of its repetitions, root-sum-square with the conversion that is charged to it): the 1b/1c verdicts against Python use the same two-step gate as against torch.einsum
_mad = lambda c: ok(p[c]).fillna(0) if c in p else pd.Series(0.0, index=p.index)
_pm = {'torch.einsum': np.sqrt(_mad('einsum_mad') ** 2 + _mad('dens_mad') ** 2), 'torch_dense': np.sqrt(_mad('torch_dense_mad') ** 2 + _mad('conv_torch_mad') ** 2),
       'torch_sparse': np.sqrt(_mad('torch_csr_mad') ** 2 + _mad('conv_torch_mad') ** 2), 'scipy_csr': np.sqrt(_mad('scipy_csr_mad') ** 2 + _mad('conv_scipy_mad') ** 2)}
x['py_best_mad'] = [(_pm[i].get(cs, 0.0) if isinstance(i, str) else 0.0) for cs, i in zip(x.index, x.py_best_impl)]
x['out_cells'] = [float(np.prod([float(v) for v in [r[f'd{k}.out'] for k in range(14)] if v == v])) if True else 0 for _, r in x.iterrows()]
x['operands'] = x.roles; x['delivery'] = x.delivery
# ---- 1c variants -------------------------------------------------------------------------------------------------------------------------------------------------------
V = collections.defaultdict(dict)
for f in glob.glob(os.path.join(a.ablation, 'ab_*_*.csv')):
    v, s = os.path.basename(f)[3:-4].rsplit('_', 1); d = pd.read_csv(f)
    mad = d['auto_mad_ms'] if 'auto_mad_ms' in d else pd.Series(0.0, index=d.index)
    for r, m_ in zip(d.itertuples(), mad): V[v].setdefault(r.case, []).append((r.auto_ms, m_))
for v in V:
    x[f'{v}_ms'] = pd.Series({c: st.median([t for t, _ in l]) for c, l in V[v].items()})
    x[f'{v}_mad'] = pd.Series({c: st.median([m_ for _, m_ in l]) for c, l in V[v].items()})   # raw MAD (ms)
x['torch_einsum_mad'] = np.sqrt(ok(p.dens_mad if 'dens_mad' in p else 0 * p.dens_ms) ** 2 + ok(p.einsum_mad if 'einsum_mad' in p else 0 * p.einsum_ms) ** 2)
VAR = [v for v in ['baseline', 'cost', 'L3', 'student', 'studentok', 'gateway', 'gwall', 'cost_notier', 'L3_notier', 'student_notier', 'studentok_notier'] if f'{v}_ms' in x]
x['best_of_three_ms'] = x[[f'{v}_ms' for v in ('baseline', 'cost', 'L3') if f'{v}_ms' in x]].min(axis=1)
if 'L3_ms' in x: x['foresum_ms'] = x['L3_ms']
x = x.reset_index()
x['family'] = x.family.astype(str)
x = x[x.family.isin(FAM) & ~x.case.str.contains(':bwd')].reset_index(drop=True)
# held-out cases of the main columns: baseline, cost model and L3 all produced a result (a variant that threw on a case is counted in the failure table, not dropped silently)
MAIN = [f'{v}_ms' for v in ('baseline', 'cost', 'L3') if f'{v}_ms' in x]
if f'cost_ms' not in x or 'L3_ms' not in x: MAIN = [f'{v}_ms' for v in ('baseline', 'studentok', 'gateway') if f'{v}_ms' in x]   # a directory with only the gateway run (baseline / studentok / gateway)
held = x[MAIN].notna().all(axis=1) if MAIN else pd.Series(False, index=x.index)
# ---- dimensions --------------------------------------------------------------------------------------------------------------------------------------------------------
DIMS = ['n', 'rank', 'R', 'nnz', 'numel', 'density', 'out_cells']
TIMES = ['cpp_best_ms', 'py_best_ms', 'torch_einsum_ms'] + [f'{c}_ms' for c in ['baseline', 'cost', 'foresum', 'best_of_three']]
dimrows = []; major = {}
for fam in FAM:
    f = x[x.family == fam]
    for tc in TIMES:
        if tc not in f: continue
        inst = [dict(dims={d: float(r[d]) for d in DIMS}, **{tc: float(r[tc])}) for _, r in f.iterrows() if r[tc] == r[tc] and r[tc] > 0]
        td = top_dims(inst, tc) if len(inst) > 4 else []
        for i, (n, rho) in enumerate(td, 1): dimrows.append(dict(family=fam, time_column=tc, rank='major' if i == 1 else f'minor{i-1}', dimension=n, spearman_rho=round(rho, 3)))
        if tc == 'cpp_best_ms': major[fam] = [n for n, _ in td]
pd.DataFrame(dimrows).to_csv(os.path.join(a.out, 'dims.csv'), index=False)
for i in (1, 2, 3):
    x[f'dim{i}'] = [major.get(fm, [''] * 3 + [])[i - 1] if len(major.get(fm, [])) >= i else '' for fm in x.family]
    x[f'dim{i}_value'] = [r[r[f'dim{i}']] if r[f'dim{i}'] else float('nan') for _, r in x.iterrows()]
# ---- instance files ----------------------------------------------------------------------------------------------------------------------------------------------------
c1 = ['case', 'family', 'operands', 'delivery', 'n', 'rank', 'R', 'nnz', 'numel', 'density', 'out_cells', 'dim1', 'dim1_value', 'dim2', 'dim2_value', 'dim3', 'dim3_value',
      'cpp_best_ms', 'cpp_best_route', 'cpp_B_ms', 'cpp_B_route', 'cpp_C_ms', 'cpp_C_route', 'cpp_C_want', 'py_best_ms', 'py_best_mad', 'py_best_impl', 'py_dens_ms', 'py_conv_scipy_ms', 'py_conv_torch_ms', 'torch_einsum_ms', 'torch_einsum_kernel_ms']
b = x[x.cpp_best_ms.notna() & x.py_best_ms.notna()].copy()
b['speedup_cpp_vs_py'] = b.py_best_ms / b.cpp_best_ms; b['cpp_faster'] = b.cpp_best_ms <= b.py_best_ms + MG
b[c1 + ['speedup_cpp_vs_py']].to_csv(os.path.join(a.out, '1b_instances.csv'), index=False, float_format='%.6g')
c0 = x[held & x.cpp_best_ms.notna()].copy() if VAR else x.iloc[0:0]      # held-out cases where baseline, cost model and L3 ran
c = c0[c0.student_ms.notna()].copy() if 'student_ms' in c0 else c0            # common set: every column below is over the SAME cases (the student alone threw on the others: see the failure table)
cols_c = ['case', 'family', 'operands', 'delivery', 'nnz', 'density', 'out_cells', 'dim1', 'dim1_value', 'dim2', 'dim2_value', 'dim3', 'dim3_value', 'cpp_best_ms', 'cpp_C_ms', 'cpp_C_route', 'torch_einsum_ms'] + \
         [f'{v}_ms' for v in VAR] + ['best_of_three_ms']
c[[k for k in cols_c if k in c]].to_csv(os.path.join(a.out, '1c_instances.csv'), index=False, float_format='%.6g')
# ---- tables ------------------------------------------------------------------------------------------------------------------------------------------------------------
AT, RT, ES = a.at_us * 1e-3, a.rt, a.es
out = ['# 1b / 1c - structural Einstein-sum workloads (ms; one process, one core)\n',
       f'Verdicts use the two-step gate: consistency (effect size |dmedian| / pooled(1.4826 MAD) >= {ES:g}) AND practical significance (|dmedian| > {a.at_us:g} us + {RT:g} x min median). '
       '"faster" = consistent AND meaningful; "comparable" = noise or negligible; "slower" = the other one wins; "inconclusive" = large gap but too noisy.\n']
rows = []
for fam in FAM:
    f = b[b.family == fam]
    if f.empty: continue
    rows.append([fam, len(f), f'{f.cpp_best_ms.sum():.3f}', f'{f.py_best_ms.sum():.3f}', f'{gm(f.speedup_cpp_vs_py):.2f}x', f'{100 * f.cpp_faster.mean():.0f}%', f.py_best_impl.value_counts().idxmax()])
out += ['## 1b  best C++ route vs best Python implementation (input conversion charged; outer2: dense delivery). The oracle has no repetition MAD in the route table: only the practical threshold is applied here.\n',
        md_table(['family', 'cases', 'sum best C++ (ms)', 'sum best Python (ms)', 'geomean speed-up C++/Python', 'C++ faster in', 'most frequent best Python impl'], rows)]
rows3 = []
for fam in FAM + ['ALL']:
    f = b if fam == 'ALL' else b[b.family == fam]
    if f.empty or f.cpp_C_ms.isna().all(): continue
    for lab, col in (('A dense, no stream', 'cpp_best_ms'), ('B dense, stream allowed', 'cpp_B_ms'), ('C any delivery, stream allowed', 'cpp_C_ms')):
        g = f[f[col].notna()]; sp = g.py_best_ms / g[col]
        rows3.append([fam, lab, len(g), f'{g[col].sum():.3f}', f'{g.py_best_ms.sum():.3f}', f'{g[col].sum() / g.py_best_ms.sum():.3f}', f'{gm(sp):.2f}x', f'{100 * (g[col] <= g.py_best_ms + MG).mean():.0f}%', int((g[col] > g.py_best_ms + MG).sum())])
out += ['\n## 1b  three oracles against the best Python implementation (A = dense delivery without stream.*, B = dense with stream.*, C = any delivery with stream.*: the reference interpretation)\n',
        md_table(['family', 'oracle', 'cases', 'sum C++ (ms)', 'sum Python (ms)', 'time C++/Python', 'geomean speed-up', 'C++ faster in', 'cases where Python is faster'], rows3)]
# ---- most frequent winning routes (oracle C) and the speed-up over every Python implementation ---------------------------------------------------------------------------
def _t(ms): v, u = (ms * 1e3, 'us') if ms < 1 else (ms, 'ms'); return f'{v:.1f} {u}' if v < 10 else f'{v:.0f} {u}'
PYI = ['torch.einsum', 'torch_dense', 'torch_sparse', 'scipy_csr']
def _tab(header, rows, widths):   # pipe table whose separator dashes carry the relative column widths (pandoc/Quarto -> LaTeX wraps long cells by them); no <br> (it is not understood outside HTML)
    return '\n'.join(['| ' + ' | '.join(header) + ' |', '|' + '|'.join('-' * w for w in widths) + '|'] + ['| ' + ' | '.join(str(c) for c in r) + ' |' for r in rows])
def _bp(g):   # the best Python implementation of the group: most frequent winner and its share of the group's cases
    v = g.py_best_impl.value_counts(normalize=True); return f'`{v.index[0]}` ({100 * v.iloc[0]:.0f}%)' if len(v) else '-'
rk, rp, ri, wrows = [], [], [], []
for fam in FAM:
    f = b[b.family == fam]; f = f[f.cpp_C_ms.notna() & f.cpp_C_route.notna()]
    if f.empty: continue
    sh = f.cpp_C_route.value_counts(); top = list(sh.index[:3]); rest = f[~f.cpp_C_route.isin(top)]
    for r in sh.index: wrows.append(dict(family=fam, route=r, cases=int(sh[r]), share=sh[r] / len(f), geomean_speedup_vs_best_python=gm(f[f.cpp_C_route == r].py_best_ms / f[f.cpp_C_route == r].cpp_C_ms)))
    for k, (lab, g) in enumerate([(f'`{r}`', f[f.cpp_C_route == r]) for r in top] + ([(f'other routes ({len(sh) - 3})', rest)] if len(rest) else [])):
        rk.append([fam if k == 0 else '', lab, f'{len(g)} ({100 * len(g) / len(f):.0f}%)', _t(g.cpp_C_ms.median()), _t(g.py_best_ms.median()), f'{gm(g.py_best_ms / g.cpp_C_ms):.3g}x', _bp(g)])
    pim = f.py_best_impl.value_counts(normalize=True); pi = [f'`{i}` ({100 * v:.0f}%)' for i, v in pim.head(2).items()] + ['', '']
    rp.append([fam, len(f), _t(f.cpp_C_ms.median()), _t(f.py_best_ms.median()), f'{gm(f.py_best_ms / f.cpp_C_ms):.3g}x', pi[0], pi[1]])
    row = [fam, len(f)]
    for k in PYI:
        g = f[f[f'py_{k}_ms'].notna()] if f'py_{k}_ms' in f else f.iloc[0:0]
        row.append(f'{gm(g[f"py_{k}_ms"] / g.cpp_C_ms):.3g}x ({100 * (g.cpp_C_ms <= g[f"py_{k}_ms"] + MG).mean():.0f}%)' if len(g) else '-')
    ri.append(row)
out += ['\n## 1b  most frequent winning routes (oracle C: fastest measured route of ANY delivery, per case) and the speed-up over Python\n',
        'Times are MEDIANS over the cases (oracle C vs the best Python implementation of each case, input conversion charged); speed-up = geomean of best Python / oracle C. The oracle is the best route per case: a lower bound for the automatic pick (the 1c tables show what ForeSum reaches).\n',
        '**winning routes per query (share of the family\'s cases; times and speed-up over the cases each route wins)**\n',
        _tab(['query', 'winning route', 'cases (share)', 'oracle C', 'best Python (time)', 'speed-up', 'best Python (impl, share)'], rk, [10, 30, 12, 10, 11, 9, 22]),
        '\n**per query (all cases)**\n',
        _tab(['query', 'cases', 'oracle C', 'best Python', 'speed-up', 'best Python (share)', '2nd best (share)'], rp, [12, 8, 12, 12, 10, 22, 22]),
        '\n**oracle C against each Python implementation separately: geomean speed-up (% of cases where oracle C is faster); only the cases where that implementation produced a time**\n',
        _tab(['query', 'cases', '`torch.einsum`', '`torch_dense`', '`torch_sparse`', '`scipy_csr`'], ri, [12, 8, 17, 17, 17, 17])]
pd.DataFrame(wrows).to_csv(os.path.join(a.out, '1b_winning_routes.csv'), index=False, float_format='%.6g')
slow = b[b.cpp_C_ms > b.py_best_ms + MG]
out.append(f'\nCases where even oracle C is slower than the best Python implementation: {len(slow)} of {len(b)}' + ('.\n' if not len(slow) else ' (listed in 1b_instances.csv: cpp_C_ms > py_best_ms).\n'))
if len(c):
    out.append('\n## 1c  ablation of ForeSum, held-out common cases (time = decision + kernel + delivery) vs torch.einsum (densification + einsum)\n')
    COLS = [('baseline', 'baseline'), ('cost model', 'cost'), ('ForeSum L3 (experts+student)', 'L3'), ('student alone', 'student'), ('student + ok check (top-1)', 'studentok'), ('ForeSum + gateway', 'gateway')]
    COLS = [(n, k) for n, k in COLS if f'{k}_ms' in c]
    groups = [(fam, c[(c.family == fam) & c.torch_einsum_ms.notna()]) for fam in FAM] + [('ALL', c[c.torch_einsum_ms.notna()])]
    groups = [(g, f) for g, f in groups if len(f)]
    def vs(f, k, other='torch_einsum'):   # verdict counts of variant k against `other` over the rows of f
        cnt = collections.Counter()
        for r in f.itertuples():
            v = verdict(getattr(r, f'{k}_ms'), getattr(r, f'{k}_mad', 0.0) if f'{k}_mad' in f else 0.0, getattr(r, f'{other}_ms'), getattr(r, f'{other}_mad', 0.0) if f'{other}_mad' in f else 0.0, AT, RT, ES)
            cnt['faster' if v == 'A' else 'slower' if v == 'B' else v] += 1
        return cnt
    hdr = ['variant'] + [h for g, f in groups for h in (f'{g} (n={len(f)}) speed-up', f'{g} faster %', f'{g} faster or comparable %')]
    rr = []
    for n, k in COLS:
        line = [n]
        for g, f in groups:
            cn = vs(f, k); line += [f'{gm((f.torch_einsum_ms / f[f"{k}_ms"]).dropna()):.2f}x', f'{100 * cn["faster"] / len(f):.0f}%', f'{100 * (cn["faster"] + cn["comparable-noise"] + cn["comparable-negligible"]) / len(f):.0f}%']
        rr.append(line)
    bt = [(g, f) for g, f in groups]
    rr.append(['best of baseline/cost/L3 (oracle choice)'] + [h for g, f in bt for h in (f'{gm(f.torch_einsum_ms / f.best_of_three_ms):.2f}x', f'{100 * ((f.best_of_three_ms + AT + RT * np.minimum(f.best_of_three_ms, f.torch_einsum_ms)) < f.torch_einsum_ms).mean():.0f}%', f'{100 * (f.best_of_three_ms <= f.torch_einsum_ms + AT + RT * np.minimum(f.best_of_three_ms, f.torch_einsum_ms)).mean():.0f}%')])
    out += ['\n**speed-up (geomean of torch.einsum time / variant time) and faster-in % (gate winners) and faster-or-comparable % (winners + noise/negligible), per query type**\n', md_table(hdr, rr)]
    out.append('\n**full verdicts against torch.einsum: faster / comparable (noise+negligible) / inconclusive / slower, per query type**\n')
    rr = []
    for n, k in COLS:
        line = [n]
        for g, f in groups:
            cn = vs(f, k); line.append(f'{cn["faster"]} / {cn["comparable-noise"] + cn["comparable-negligible"]} / {cn["inconclusive"]} / {cn["slower"]}')
        rr.append(line)
    out.append(md_table(['variant'] + [f'{g} (n={len(f)})' for g, f in groups], rr))
    gp = [(g, f[f.py_best_ms.notna()]) for g, f in groups]; gp = [(g, f) for g, f in gp if len(f)]
    out.append('\n**full verdicts against the BEST PYTHON implementation (input conversion charged; same MAD gate): faster / comparable (noise+negligible) / inconclusive / slower, per query type. "comparable" = within noise or below the practical threshold**\n')
    rr = []
    for n, k in COLS:
        line = [n]
        for g, f in gp:
            cn = vs(f, k, 'py_best'); line.append(f'{cn["faster"]} / {cn["comparable-noise"] + cn["comparable-negligible"]} / {cn["inconclusive"]} / {cn["slower"]}')
        rr.append(line)
    out.append(md_table(['variant'] + [f'{g} (n={len(f)})' for g, f in gp], rr))
    out.append('\n**pairwise: is one ForeSum candidate really better than another? (faster / comparable / inconclusive / slower for the FIRST against the second)**\n')
    pairs = [(a_, b_) for a_, b_ in [('L3', 'baseline'), ('student', 'baseline'), ('student', 'L3'), ('studentok', 'baseline'), ('studentok', 'L3'), ('studentok', 'student'), ('cost', 'baseline')] if f'{a_}_ms' in c and f'{b_}_ms' in c]
    rr = []
    for a_, b_ in pairs:
        line = [f'{a_} vs {b_}']
        for g, f in groups:
            cn = vs(f, a_, b_); line.append(f'{cn["faster"]} / {cn["comparable-noise"] + cn["comparable-negligible"]} / {cn["inconclusive"]} / {cn["slower"]}')
        rr.append(line)
    out.append(md_table(['pair'] + [f'{g}' for g, f in groups], rr))
    out.append('\n**regret vs the best C++ route of 1b: geomean time/best (1.00 = oracle; torch.einsum for reference)**\n')
    rr = []
    for n, k in COLS + [('best of baseline/cost/L3', 'best_of_three'), ('torch.einsum', 'torch_einsum')]:
        rr.append([n] + [f'{gm((f[f"{k}_ms"] / f.cpp_best_ms).dropna()):.2f}' for g, f in groups])
    out.append(md_table(['variant'] + [f'{g}' for g, f in groups], rr))
    out.append('\n**distance to oracle C (best route of ANY delivery, stream.* allowed): a LOWER BOUND that the automatic dense-delivery call cannot reach (it never selects stream.* and always delivers dense); the reachable reference is the regret table above. geomean time/oracle C | sum of times / sum of oracle C**\n')
    rr = []
    for n, k in COLS + [('best of baseline/cost/L3', 'best_of_three'), ('torch.einsum', 'torch_einsum')]:
        rr.append([n] + [f'{gm((f[f"{k}_ms"] / f.cpp_C_ms).dropna()):.1f} | {f[f"{k}_ms"].sum() / f.cpp_C_ms.sum():.1f}' for g, f in groups])
    out.append(md_table(['variant'] + [f'{g}' for g, f in groups], rr))
    # ---- the unified table: per query type (and size bucket), one row per variant with the columns agreed for the ablation: regret | geomean time | speed-up vs fair torch | better than fair torch | better or tie
    #      regret = geomean(time / best C++ route), 1.00 = oracle; geomean time in microseconds (decision + kernel + delivery); speed-up = geomean(torch.einsum time / variant time), torch.einsum on densified operands ("fair":
    #      the densification is charged); better = gate winners (consistent AND meaningful), better or tie = winners + comparable (noise / negligible); also the speed-up against the best Python implementation (conversions charged).
    ugroups = list(groups)
    if 'dflops' in c and c.dflops.notna().any():
        ct = c[c.torch_einsum_ms.notna()]
        ugroups += [(f'dflops<={int(th):.0e}', ct[ct.dflops <= th]) for th in (1e5, 1e6)]
    ugroups = [(g, f) for g, f in ugroups if len(f)]
    urows = []; ucsv = []
    for n, k in COLS + [('best of baseline/cost/L3 (oracle choice)', 'best_of_three')]:
        if f'{k}_ms' not in c: continue
        for g, f in ugroups:
            f = f[f[f'{k}_ms'].notna()]
            if not len(f): continue
            cn = vs(f, k) if k != 'best_of_three' else None
            fast = 100 * cn['faster'] / len(f) if cn else float('nan')
            tie = 100 * (cn['faster'] + cn['comparable-noise'] + cn['comparable-negligible']) / len(f) if cn else float('nan')
            regret = gm((f[f'{k}_ms'] / f.cpp_best_ms).dropna()); gt = gm(f[f'{k}_ms']) * 1e3
            sp = gm((f.torch_einsum_ms / f[f'{k}_ms']).dropna()); spb = gm((f.py_best_ms / f[f'{k}_ms']).dropna()) if 'py_best_ms' in f else float('nan')
            urows.append([g, n, len(f), f'{regret:.2f}', f'{gt:.1f}', f'{sp:.2f}x', f'{fast:.0f}%', f'{tie:.0f}%', f'{spb:.2f}x'])
            ucsv.append(dict(query=g, variant=n, n=len(f), regret=regret, geomean_time_us=gt, speedup_vs_torch_einsum=sp, better_than_torch_pct=fast, better_or_tie_pct=tie, speedup_vs_best_python=spb))
    out.append('\n**unified ablation table, per query type and size bucket: regret | geomean time (us) | speed-up vs fair torch.einsum | better than fair torch | better or tie | speed-up vs best Python**\n')
    out.append(md_table(['query', 'variant', 'n', 'regret (time/best C++)', 'geomean time (us)', 'speed-up vs fair torch.einsum', 'better than fair torch', 'better or tie', 'speed-up vs best Python'], urows))
    pd.DataFrame(ucsv).to_csv(os.path.join(a.out, '1c_columns.csv'), index=False, float_format='%.6g')
    out.append('\n**no timing: held-out cases where the variant produced no timing at all (should be 0; a case the table cannot score is still timed)**\n')
    out.append(md_table(['variant', 'held-out cases', 'no result'], [[n, len(c0), int(c0[f'{k}_ms'].isna().sum())] for n, k in COLS + [('student alone, no tier', 'student_notier'), ('ForeSum L3, no tier', 'L3_notier')] if f'{k}_ms' in c0]))
    out.append('\n**sum of times (ms), common cases**\n')
    out.append(md_table(['variant'] + [f'{g}' for g, f in groups], [[n] + [f'{f[f"{k}_ms"].sum():.3f}' for g, f in groups] for n, k in COLS + [('best of baseline/cost/L3', 'best_of_three'), ('torch.einsum', 'torch_einsum')]]))
    nt = [(n, k) for n, k in [('cost model, no tier', 'cost_notier'), ('ForeSum L3, no tier', 'L3_notier'), ('student alone, no tier', 'student_notier'), ('student + ok check, no tier', 'studentok_notier')] if f'{k}_ms' in c]
    if nt:
        out.append('\n**decision quality alone (size tier off): geomean time/best C++ route | faster-than-torch.einsum % (gate)**\n')
        out.append(md_table(['variant'] + [g for g, f in groups], [[n] + [f'{gm((f[f"{k}_ms"] / f.cpp_best_ms).dropna()):.2f} | {100 * vs(f, k)["faster"] / len(f):.0f}%' for g, f in groups] for n, k in nt]))
dm = pd.DataFrame(dimrows)
if len(dm):
    out.append('\n## most correlated operand dimensions (|Spearman| vs log time; major, minor1, minor2) for the reference time (best C++)\n')
    out.append(md_table(['family', 'major', 'minor1', 'minor2'], [[fam] + [f'{r.dimension} ({r.spearman_rho:+.2f})' for r in dm[(dm.family == fam) & (dm.time_column == 'cpp_best_ms')].itertuples()] for fam in FAM]))
open(os.path.join(a.out, '1bc_summary.md'), 'w').write('\n'.join(out) + '\n'); print('\n'.join(out))
