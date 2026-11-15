#!/usr/bin/env python3
"""Merge the output of run_python.sh into ONE compressed table (what merge_exp3.py does for the C++ runs).
  thin  (py3_s<k>.csv from scale_python3.py)  -> <out>/python_thin.csv.gz   one row per (session, case): every column of scale_python3.py + session, core;
                                                  python_thin_cells.csv.gz    one row per case: the median over the sessions of every *_ms / *_tot column (the sessions' spread in *_sd)
  exp3  (parts/ + meta.json from run_exp3.py e2e --arms python) -> <out>/python_exp3.csv.gz   one row per (session, case, rep) ; python_exp3_cells.csv.gz one row per (case, variant, phase): median over reps and sessions of median_ms / min_ms
usage: merge_python.py <out_dir>"""
import glob, json, os, re, sys
import pandas as pd

def thin(out):
    L = []
    for p in sorted(glob.glob(os.path.join(out, 'py3_s*.csv'))):
        m = re.search(r'py3_s(\d+)\.csv$', p); s = int(m.group(1))
        if not os.path.exists(p + '.done'): print('session', s, 'is not finished (no .done): skipped', p); continue
        L.append(pd.read_csv(p).assign(session=s))
    if not L: sys.exit(f'no finished py3_s*.csv in {out}')
    D = pd.concat(L, ignore_index=True)
    D.to_csv(os.path.join(out, 'python_thin.csv.gz'), index=False)
    num = [c for c in D.columns if (c.endswith('_ms') or c.endswith('_tot') or c.endswith('_mad') or c in ('py_best_kernel',)) and pd.api.types.is_numeric_dtype(D[c])]
    txt = [c for c in D.columns if c.endswith('_status')]; g = D.groupby(['case', 'family'], sort=False)
    C = g[num].median().add_suffix('_med').join(g[[c for c in ('py_best_tot', 'einsum_tot') if c in D]].std().add_suffix('_sd')).join(g[txt].agg(lambda x: x.mode().iat[0] if len(x.mode()) else '')).join(g.session.nunique().rename('sessions')).reset_index()
    C.to_csv(os.path.join(out, 'python_thin_cells.csv.gz'), index=False)
    print(f'thin: {len(L)} session(s), {len(D)} rows ({D.case.nunique()} cases) -> python_thin.csv.gz, python_thin_cells.csv.gz ({len(C)} rows)')

def exp3(out):
    import merge_exp3
    merge_exp3.main(out); src = os.path.join(out, 'e2e_python.csv')
    if not os.path.exists(src): sys.exit(f'{src} was not produced (no parts yet?)')
    D = pd.read_csv(src, low_memory=False); D.to_csv(os.path.join(out, 'python_exp3.csv.gz'), index=False); os.remove(src)
    keys = [k for k in ('suite', 'case', 'attrs', 'variant', 'phase') if k in D.columns]; ok = D
    val = [c for c in ('median_ms', 'min_ms') if c in ok.columns]
    if keys and val: ok.groupby(keys, sort=False)[val].median().reset_index().to_csv(os.path.join(out, 'python_exp3_cells.csv.gz'), index=False)
    print(f'exp3: {len(D)} rows -> python_exp3.csv.gz' + (' + python_exp3_cells.csv.gz' if keys and val else ''))

def main(out):
    if glob.glob(os.path.join(out, 'py3_s*.csv')): thin(out)
    elif os.path.exists(os.path.join(out, 'meta.json')): sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); exp3(out)
    else: sys.exit(f'{out}: neither py3_s*.csv (thin) nor meta.json + parts (exp3)')

if __name__ == '__main__': main(sys.argv[1])
