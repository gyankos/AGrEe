"""Experiment 2 (jit_memory): C++ engines vs Python variants, per (case, phase). usage: analyze_exp2.py DIR"""
import sys, pandas as pd, numpy as np
d = sys.argv[1]
def load(f, key):
    x = pd.read_csv(f'{d}/{f}'); x['k'] = key(x); return x
cpp = {n: load(f'cpp_{n}.csv', lambda x: n) for n in ['legacy', 'cold', 'fs']}
py = pd.read_csv(f'{d}/python.csv')
med = lambda x, g: x.groupby(g).median_ms.median()
P = med(py, ['case', 'phase', 'variant']).unstack('variant')
fair = [c for c in P.columns if 'pre' not in c]            # pre-built sparse operands are not charged the conversion: unfair
out = pd.DataFrame({n: med(x, ['case', 'phase']) for n, x in cpp.items()})
out['py_fair'] = P[fair].min(axis=1); out['py_best'] = P.min(axis=1); out['py_best_variant'] = P.idxmin(axis=1)
out.to_csv(f'{d}/exp2_table.csv')
print('python variants:', list(P.columns), ' fair:', fair)
for ref in ['py_fair', 'py_best']:
    print(f'\n== vs {ref}: sum ms and geomean speed-up (>1 = C++ faster), wins/n')
    for n in cpp:
        r = out[ref] / out[n]
        print(f'{n:7s} sum {out[n].sum():8.1f} vs {out[ref].sum():8.1f}  geomean {np.exp(np.log(r).mean()):.2f}x  wins {(r>1).sum()}/{len(r)}')
print('\nlosses of fs vs py_fair (ratio<0.5):'); r = out.py_fair / out.fs; print(out[r < 0.5][['fs', 'py_fair', 'py_best_variant']].round(2).to_string())
