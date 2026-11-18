#!/usr/bin/env python3
"""C++ vs Python with every Python conversion charged (scale_python3.py).
  python3 cmp_python_cpp.py table.csv py3.csv auto1.csv [auto2.csv ...] [--margin-us 2] [--out cmp.csv]
Two comparisons, both on forward cases:
  BEST : best measured C++ route of the delivered format (table.csv; `stream.*` excluded: `auto` cannot select a streamed delivery)
         against the best Python implementation from the SAME sparse (COO) input, conversion included (py_best_tot = min over
         torch.einsum on densified operands, torch dense/CSR routes, scipy CSR);
  AUTO : the C++ `einsum_auto_dense` call (decision + kernel + delivery; auto*.csv `auto_ms`) against torch.einsum on the densified
         operands (einsum_tot = densification + einsum) -- the generic call a Python user writes; also shown against the einsum kernel
         alone (dense operands given for free: the most favourable reading for Python).
A difference is 'slower' only if it exceeds --margin-us microseconds AND 5 % (5-30 us kernels have 1-2 us noise)."""
import sys, argparse, numpy as np, pandas as pd
def load_py3(path):
    """the Python counterpart of the thin cases, one row per case with the original column names: accepts the old py3 file, python_thin_cells.csv(.gz) (columns *_med) and the per-session python_thin.csv(.gz) (median over its sessions)"""
    d = pd.read_csv(path); d = d.rename(columns={c: c[:-4] for c in d.columns if c.endswith('_med')}).drop(columns=[c for c in d.columns if c in ('session', 'sess')])
    if d.case.duplicated().any():
        num = [c for c in d.columns if c != 'case' and pd.api.types.is_numeric_dtype(d[c])]; txt = [c for c in d.columns if c != 'case' and c not in num]
        d = d.groupby('case', sort=False).agg({**{c: 'median' for c in num}, **{c: 'first' for c in txt}}).reset_index()
    return d.reset_index() if d.index.name == 'case' else d


ap = argparse.ArgumentParser(); ap.add_argument('table'); ap.add_argument('py3'); ap.add_argument('auto', nargs='+'); ap.add_argument('--margin-us', type=float, default=2.0); ap.add_argument('--out', default='')
ap.add_argument('--manifest', default='/tmp/wl_thin/manifest2.csv'); a = ap.parse_args(); mg = a.margin_us * 1e-3
t = pd.read_csv(a.table, usecols=['case', 'route', 'want', 'ms', 'status', 'r.native'])
t = t[(t.status == 'ok') & (~t.case.str.contains(':bwd|cover\\.')) & (~t.route.str.contains('stream'))]
dense = t[(t.want == 'dense') | ((t.want == 'any') & (t['r.native'] == 1))]; coo = t[t.want == 'any']   # native delivery: for outer2 the route's own COO
cd = dense.groupby('case').ms.min().rename('cpp_dense'); cc = coo.groupby('case').ms.min().rename('cpp_coo')
bd = dense.loc[dense.groupby('case').ms.idxmin()].set_index('case').route.rename('cpp_dense_route')
p = load_py3(a.py3); m = pd.read_csv(a.manifest)[['case', 'rank', 'n', 'numel', 'density', 'nnz']]
au = pd.concat([pd.read_csv(f) for f in a.auto]); au = au[~au.case.str.contains(':bwd')].groupby('case').agg(auto_ms=('auto_ms', 'median'), choose_ms=('choose_ms', 'median'), pick=('pick', 'first'))
x = m.merge(p, on='case').set_index('case').join([cd, cc, bd, au]).reset_index()
ok = lambda s: s.where(s >= 0)
x['py_tot'] = ok(x.py_best_tot); x['py_dense_tot'] = pd.concat([ok(x.einsum_tot), ok(x.torch_dense_tot)], axis=1).min(axis=1)
x['py_sparse_tot'] = pd.concat([ok(x.torch_csr_tot), ok(x.scipy_csr_tot)], axis=1).min(axis=1)
x['einsum_tot_ok'] = ok(x.einsum_tot).where(x.einsum_status == 'ok'); x['einsum_k_ok'] = ok(x.einsum_ms).where(x.einsum_status == 'ok')
x['py_pre'] = ok(x.py_best_kernel)
x.to_csv(a.out or '/dev/null', index=False)
def row(f, label, cpp, py):
    s = f[cpp.notna() & py.notna()] if False else f[f[cpp].notna() & f[py].notna()]
    if not len(s): return f'  {label:46s} (no cases)'
    sl = s[(s[cpp] > s[py] + mg) & (s[cpp] > 1.05 * s[py])]; ra = np.exp(np.mean(np.log(s[py] / s[cpp])))
    return f'  {label:46s} n={len(s):3d}  C++ slower {len(sl):3d} ({100*len(sl)/len(s):3.0f}%)  sum C++ {s[cpp].sum():9.3f} ms vs Py {s[py].sum():9.3f} ms  geomean Py/C++ {ra:6.2f}x'
for fam in ['triangle', 'chain3', 'batched', 'star', 'outer2']:
    f = x[x.case.str.startswith(fam)]
    print(f'== {fam}  ({len(f)} cases with Python timings)')
    if fam == 'outer2':
        print(row(f, 'BEST dense C++ vs Python dense (einsum/outer)', 'cpp_dense', 'py_dense_tot'))
        print(row(f, 'BEST coo C++ vs Python sparse (kron/COO)', 'cpp_coo', 'py_sparse_tot'))
    else:
        print(row(f, 'BEST C++ vs best Python, conversion charged', 'cpp_dense', 'py_tot'))
        print(row(f, 'BEST C++ vs best Python, pre-built (old view)', 'cpp_dense', 'py_pre'))
    print(row(f, 'AUTO vs torch.einsum (+densification)', 'auto_ms', 'einsum_tot_ok'))
    print(row(f, 'AUTO vs torch.einsum kernel only (free dense)', 'auto_ms', 'einsum_k_ok'))
    print(row(f, 'AUTO vs best Python, conversion charged', 'auto_ms', 'py_tot'))
