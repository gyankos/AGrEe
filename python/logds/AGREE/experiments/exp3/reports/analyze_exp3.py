#!/usr/bin/env python3
"""Experiment 3 (1d) report from a merged run_experiment3.py `e2e` directory (merge_exp3.py writes e2e_<arm>.csv: legacy, cold, fs_gate, fs_open, python).
Per (case, phase): median over all sessions x repetitions of every arm; python 'fair' = best variant that converts its dense input, 'best' = also pre-built sparse operands (not charged the conversion).
Writes <out>/exp3_table.csv, exp3_report.md, exp3_speedup.png, exp3_scatter.png. Every loss is printed with the arm's own repetition spread: a loss smaller than that spread is NOT a misclassification.
usage: analyze_exp3.py <e2e_dir> [<e2e_dir> ...] [--python-dir DIR] [--out DIR] [--cases a,b,c | --cases-file F]   (several dirs = the folds of a cross-validation: their rows are concatenated, every case is then scored by the models that did NOT train on it; --python-dir = where e2e_python.csv is, when it is not in the first dir)"""
import argparse, os
import numpy as np, pandas as pd

ARMS = ['legacy', 'cold', 'fs_gate', 'fs_open']

def load(dirs, arm):
    L = [pd.read_csv(os.path.join(d, f'e2e_{arm}.csv'), low_memory=False) for d in dirs if os.path.exists(os.path.join(d, f'e2e_{arm}.csv'))]
    return pd.concat(L, ignore_index=True) if L else None

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter); ap.add_argument('dirs', nargs='+'); ap.add_argument('--python-dir'); ap.add_argument('--out'); ap.add_argument('--cases'); ap.add_argument('--cases-file'); ap.add_argument('--title', default='experiment 3 (1d)'); a = ap.parse_args()
    out = a.out or a.dirs[0]; os.makedirs(out, exist_ok=True); keep = set(a.cases.split(',')) if a.cases else (set(open(a.cases_file).read().split()) if a.cases_file else None)
    T = {}; spread = {}
    for arm in ARMS:
        x = load(a.dirs, arm)
        if x is None or not len(x): continue
        x = x[x.median_ms > 0]
        if keep is not None: x = x[x.case_id.isin(keep)]
        g = x.groupby(['case_id', 'phase']).median_ms; T[arm] = g.median(); spread[arm] = g.apply(lambda s: s.max() / s.min() if len(s) > 1 else np.nan)
    py = load([a.python_dir] if a.python_dir else a.dirs, 'python')
    if py is not None:
        py = py[py.median_ms > 0]
        if keep is not None: py = py[py.case_id.isin(keep)]
        P = py.groupby(['case_id', 'phase', 'variant']).median_ms.median().unstack('variant'); fair = [c for c in P.columns if 'pre' not in c]
        T['py_fair'] = P[fair].min(axis=1); T['py_best'] = P.min(axis=1); T['py_best_variant'] = P.idxmin(axis=1)
    D = pd.DataFrame(T); D.index.names = ['case', 'phase']; D.to_csv(os.path.join(out, 'exp3_table.csv')); D = D.reset_index(); D['workload'] = D.case.str.split('_').str[0]
    arms = [x for x in ARMS if x in D]; L = [f'# {a.title}: C++ engines vs hand-written Python', '', f'{len(D)} (case, phase) rows' + (f' (restricted to {len(keep)} cases)' if keep else '') + f'; medians over sessions x repetitions; arms {arms}' + (' + python' if 'py_fair' in D else ''), '']
    if 'py_fair' in D:
        L += ['| arm | summed ms | geomean speed-up vs fair Python | wins vs fair | geomean vs best incl. pre-built | wins vs best |', '|---|---|---|---|---|---|']
        L.append(f'| python fair / best | {D.py_fair.sum():.1f} / {D.py_best.sum():.1f} | - | - | - | - |')
        for n in arms:
            rf, rb = D.py_fair / D[n], D.py_best / D[n]; L.append(f'| {n} | {D[n].sum():.1f} | {np.exp(np.log(rf).mean()):.2f}x | {(rf > 1).sum()}/{len(rf)} | {np.exp(np.log(rb).mean()):.2f}x | {(rb > 1).sum()}/{len(rb)} |')
        L += ['', '## per workload (fs_gate if present, else the last arm; geomean vs fair Python, wins)', '', '| workload | phase | geomean | wins |', '|---|---|---|---|']; ref = 'fs_gate' if 'fs_gate' in D else arms[-1]
        for (w, ph), g in D.groupby(['workload', 'phase']): r = g.py_fair / g[ref]; L.append(f'| {w} | {ph} | {np.exp(np.log(r).mean()):.2f}x | {(r > 1).sum()}/{len(r)} |')
    if 'fs_gate' in D and 'cold' in D:
        L += ['', '## ForeSum (fs_gate) against the compiled-in decision (cold): the decision alone, same engine and kernels', '']; r = D.cold / D.fs_gate; sp = spread.get('fs_gate', pd.Series(dtype=float))
        L.append(f'geomean cold/fs_gate {np.exp(np.log(r).mean()):.3f}x; fs_gate more than 5% slower in {(r < 1 / 1.05).sum()} rows, more than 5% faster in {(r > 1.05).sum()} of {len(r)}.'); L += ['', '| case | phase | cold ms | fs_gate ms | fs/cold | fs rep spread (max/min) | beyond own noise? |', '|---|---|---|---|---|---|---|']
        for i in np.where(r < 1 / 1.05)[0]:
            row = D.iloc[i]; s = spread['fs_gate'].get((row.case, row.phase), np.nan); ratio = row.fs_gate / row.cold; L.append(f'| {row.case} | {row.phase} | {row.cold:.3f} | {row.fs_gate:.3f} | {ratio:.2f} | {s:.2f} | {"YES (probable misroute)" if ratio > s else "no (within spread)"} |')
        if 'cold' in spread: L += ['', f'Repetition spread of the arms (median max/min over rows): ' + ', '.join(f'{k} {np.nanmedian(v):.2f}' for k, v in spread.items())]
    open(os.path.join(out, 'exp3_report.md'), 'w').write('\n'.join(L) + '\n'); print('\n'.join(L))
    try:
        import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
        if 'py_fair' in D:
            ref = 'fs_gate' if 'fs_gate' in D else arms[-1]; E = D.sort_values(['workload', 'case', 'phase']); r = (E.py_fair / E[ref]).values; fig, ax = plt.subplots(figsize=(16, 4.5))
            cols = {'spmm': 'tab:blue', 'chain3': 'tab:orange', 'star': 'tab:green', 'batched': 'tab:red'}; ax.bar(range(len(E)), r, color=[cols.get(w, 'gray') for w in E.workload]); ax.axhline(1, color='k', lw=1); ax.set_yscale('log')
            ax.set_xticks(range(len(E))); ax.set_xticklabels([f'{c}:{p}' for c, p in zip(E.case, E.phase)], rotation=90, fontsize=6); ax.set_ylabel(f'speed-up of {ref} vs fair Python (>1 = C++ faster)'); ax.set_title(a.title)
            ax.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=c) for c in cols.values()], labels=list(cols), ncol=4); fig.tight_layout(); fig.savefig(os.path.join(out, 'exp3_speedup.png'), dpi=130)
            fig, ax = plt.subplots(figsize=(5.5, 5.5)); ax.loglog(E.py_fair, E[ref], '.', label=ref)
            if 'cold' in E: ax.loglog(E.py_fair, E.cold, 'x', alpha=.5, label='cold')
            lim = [E[['py_fair', ref]].min().min() * .8, E[['py_fair', ref]].max().max() * 1.2]; ax.plot(lim, lim, 'k:'); ax.set_xlabel('fair Python ms'); ax.set_ylabel('C++ ms'); ax.legend(); fig.tight_layout(); fig.savefig(os.path.join(out, 'exp3_scatter.png'), dpi=130)
    except Exception as e: print('plots skipped:', e)

if __name__ == '__main__': main()
