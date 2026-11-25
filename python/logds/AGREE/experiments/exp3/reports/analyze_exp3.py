#!/usr/bin/env python3
"""Experiment 3 (1d) report (verdicts are WIN / TIE / LOSS: two times closer than --tol (relative, default 10%) or than --abs-ms (default 0.01 ms), or than the arms' own repetition spread, are a TIE, not a win for one of them; first-call phases are reported apart from the steady fwd / fwd_bwd) from a merged run_experiment3.py `e2e` directory (merge_exp3.py writes e2e_<arm>.csv: legacy, cold, fs_gate, fs_open, python).
Per (case, phase): median over all sessions x repetitions of every arm; python 'fair' = best variant that converts its dense input, 'best' = also pre-built sparse operands (not charged the conversion).
Writes <out>/exp3_table.csv, exp3_report.md, exp3_speedup.png, exp3_scatter.png. Every loss is printed with the arm's own repetition spread: a loss smaller than that spread is NOT a misclassification.
usage: analyze_exp3.py [--table exp3_table.csv | <e2e_dir> [<e2e_dir> ...] [--python-dir DIR] [--out DIR] [--cases a,b,c | --cases-file F]   (several dirs = the folds of a cross-validation: their rows are concatenated, every case is then scored by the models that did NOT train on it; --python-dir = where e2e_python.csv is, when it is not in the first dir)"""
import argparse, os
import numpy as np, pandas as pd

ARMS = ['legacy', 'cold', 'fs_gate', 'fs_open']

def load(dirs, arm):
    L = [pd.read_csv(os.path.join(d, f'e2e_{arm}.csv'), low_memory=False) for d in dirs if os.path.exists(os.path.join(d, f'e2e_{arm}.csv'))]
    return pd.concat(L, ignore_index=True) if L else None

STEADY = ('fwd', 'fwd_bwd'); COLD = ('cold_build', 'cold_first_fwd', 'cold_first_fwd_bwd')

def verdict(ref, x, tol, ab, noise=None):
    """ref = the competitor (python or the cold decision), x = the arm. ratio ref/x > 1: x is faster. TIE inside max(tol, noise) relative or ab absolute (ms)."""
    r = ref / x; t = np.maximum(tol, noise if noise is not None else 0.0)
    return np.where((np.abs(ref - x) < ab) | ((r < 1 + t) & (r > 1 / (1 + t))), 'tie', np.where(r > 1, 'win', 'loss'))

def count(v): return {k: int((v == k).sum()) for k in ('win', 'tie', 'loss')}

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter); ap.add_argument('dirs', nargs='*'); ap.add_argument('--table'); ap.add_argument('--python-dir'); ap.add_argument('--out'); ap.add_argument('--cases'); ap.add_argument('--cases-file')
    ap.add_argument('--tol', type=float, default=0.10); ap.add_argument('--abs-ms', type=float, default=0.01); ap.add_argument('--title', default='experiment 3 (1d)'); a = ap.parse_args()
    keep = set(a.cases.split(',')) if a.cases else (set(open(a.cases_file).read().split()) if a.cases_file else None); spread = {}
    if a.table:
        D = pd.read_csv(a.table); out = a.out or os.path.dirname(os.path.abspath(a.table))
        if keep is not None: D = D[D.case.isin(keep)]
    else:
        out = a.out or a.dirs[0]; T = {}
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
        D = pd.DataFrame(T); D.index.names = ['case', 'phase']; D = D.reset_index(); D.to_csv(os.path.join(out if os.makedirs(out, exist_ok=True) is None else out, 'exp3_table.csv'), index=False)
    os.makedirs(out, exist_ok=True); D['workload'] = D.case.str.split('_').str[0]; arms = [x for x in ARMS if x in D]
    def nz(arm, d): return np.array([(spread[arm].get((c, p), np.nan) - 1) if arm in spread else 0.0 for c, p in zip(d.case, d.phase)]) if spread else None
    nzf = lambda arm, d: np.nan_to_num(nz(arm, d)) if spread else None
    S = D[D.phase.isin(STEADY)]; C0 = D[D.phase.isin(COLD)]; HP = 'py_fair' in D
    L = [f'# {a.title}: C++ engines vs hand-written Python', '', f'{len(D)} (case, phase) rows' + (f' (restricted to {len(keep)} cases)' if keep else '') + f'; medians over sessions x repetitions; arms {arms}' + (' + python' if HP else ''),
         f'**Verdict rule: TIE when two times differ by less than {a.tol:.0%} or by less than {a.abs_ms} ms (or by the arms\' own repetition spread when larger); only differences beyond that are a WIN or a LOSS.** Steady phases (fwd, fwd_bwd) and one-shot first-call phases (cold_*) are separate.', '']
    if HP:
        Sp = S.dropna(subset=['py_fair']); L += [f'## Steady phases ({len(Sp)} rows with a Python reference): C++ arm vs fair Python and vs best Python (incl. pre-built sparse operands)', '', '| arm | summed ms | geomean speed-up vs fair | win / tie / loss vs fair | geomean vs best | win / tie / loss vs best |', '|---|---|---|---|---|---|', f'| python fair / best | {Sp.py_fair.sum():.1f} / {Sp.py_best.sum():.1f} | - | - | - | - |']
        for n in arms:
            vf = verdict(Sp.py_fair.values, Sp[n].values, a.tol, a.abs_ms, nzf(n, Sp)); vb = verdict(Sp.py_best.values, Sp[n].values, a.tol, a.abs_ms, nzf(n, Sp)); cf, cb = count(vf), count(vb)
            L.append(f'| {n} | {Sp[n].sum():.1f} | {np.exp(np.log(Sp.py_fair / Sp[n]).mean()):.2f}x | {cf["win"]} / {cf["tie"]} / {cf["loss"]} | {np.exp(np.log(Sp.py_best / Sp[n]).mean()):.2f}x | {cb["win"]} / {cb["tie"]} / {cb["loss"]} |')
        ref = 'fs_gate' if 'fs_gate' in D else arms[-1]; L += ['', f'### per workload ({ref}, steady phases, vs fair Python)', '', '| workload | phase | geomean | win / tie / loss |', '|---|---|---|---|']
        for (w, ph), g in Sp.groupby(['workload', 'phase']): c = count(verdict(g.py_fair.values, g[ref].values, a.tol, a.abs_ms, nzf(ref, g))); L.append(f'| {w} | {ph} | {np.exp(np.log(g.py_fair / g[ref]).mean()):.2f}x | {c["win"]} / {c["tie"]} / {c["loss"]} |')
    if 'fs_gate' in D and 'cold' in D:
        L += ['', '## ForeSum (fs_gate) against the compiled-in decision (cold): the decision alone, same engine and kernels', '']; vv = verdict(S.cold.values, S.fs_gate.values, a.tol, a.abs_ms, nzf('fs_gate', S)); c = count(vv)
        L.append(f'Steady phases ({len(S)} rows): fs_gate faster {c["win"]}, TIE {c["tie"]}, slower {c["loss"]}. Ties are rows where the two picks are equivalent within the noise: not misroutes.')
        bad = S[vv == 'loss']
        if len(bad): L += ['', 'Rows where fs_gate is slower beyond the tolerance (candidates for a real misroute):', '', '| case | phase | cold ms | fs_gate ms | fs/cold | fs rep spread |', '|---|---|---|---|---|---|'] + [f'| {r.case} | {r.phase} | {r.cold:.3f} | {r.fs_gate:.3f} | {r.fs_gate / r.cold:.2f} | {spread["fs_gate"].get((r.case, r.phase), np.nan):.2f} |' if spread else f'| {r.case} | {r.phase} | {r.cold:.3f} | {r.fs_gate:.3f} | {r.fs_gate / r.cold:.2f} | - |' for r in bad.itertuples()]
    if 'cold' in D:
        L += ['', '## One-shot first-call phases (cold_*): build and first forward / forward+backward in a fresh process', '']; L += ['| phase | arm | median ms | median extra ms over cold (same case) |', '|---|---|---|---|']
        for ph in COLD:
            g = D[D.phase == ph]
            for n in arms: L.append(f'| {ph} | {n} | {g[n].median():.3f} | {(g[n] - g.cold).median():+.3f} |')
        g = D[D.phase == 'cold_first_fwd']
        if 'fs_gate' in D and len(g): off = g.fs_gate - g.cold; L += ['', f'**cold_first_fwd: the ForeSum arms carry a near-constant extra {off.median():.1f} ms (range {off.min():.1f} to {off.max():.1f}) on every one of {len(g)} cases, whatever the size and density.** A routing error would scale with the case; a constant is a fixed first-call cost of the fs arms (model / table initialisation inside the first call?) and has to be explained or moved out of the timing (CLAUDE.md: loading is never part of a decision or of a timing). It is NOT counted as a misroute above.']
    if spread: L += ['', 'Repetition spread of the arms (median max/min over rows): ' + ', '.join(f'{k} {np.nanmedian(v):.2f}' for k, v in spread.items())]
    open(os.path.join(out, 'exp3_report.md'), 'w').write('\n'.join(L) + '\n'); print('\n'.join(L))
    try:
        import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
        if HP:
            ref = 'fs_gate' if 'fs_gate' in D else arms[-1]; E = S.dropna(subset=['py_fair']).sort_values(['workload', 'case', 'phase']); r = (E.py_fair / E[ref]).values; fig, ax = plt.subplots(figsize=(14, 4.5))
            cols = {'spmm': 'tab:blue', 'chain3': 'tab:orange', 'star': 'tab:green', 'batched': 'tab:red'}; v = verdict(E.py_fair.values, E[ref].values, a.tol, a.abs_ms, nzf(ref, E))
            ax.bar(range(len(E)), r, color=[cols.get(w, 'gray') if x != 'tie' else 'lightgray' for w, x in zip(E.workload, v)], edgecolor=['k' if x == 'loss' else 'none' for x in v]); ax.axhspan(1 / (1 + a.tol), 1 + a.tol, color='gray', alpha=.15, zorder=0); ax.axhline(1, color='k', lw=1); ax.set_yscale('log')
            ax.set_xticks(range(len(E))); ax.set_xticklabels([f'{c}:{p}' for c, p in zip(E.case, E.phase)], rotation=90, fontsize=6); ax.set_ylabel(f'{ref} vs fair Python (>1 = C++ faster; grey band / grey bars = TIE)'); ax.set_title(a.title + ' (steady phases)')
            ax.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=c) for c in cols.values()] + [plt.Rectangle((0, 0), 1, 1, color='lightgray')], labels=list(cols) + ['tie'], ncol=5); fig.tight_layout(); fig.savefig(os.path.join(out, 'exp3_speedup.png'), dpi=130)
            fig, ax = plt.subplots(figsize=(5.5, 5.5)); ax.loglog(E.py_fair, E[ref], '.', label=ref)
            if 'cold' in E: ax.loglog(E.py_fair, E.cold, 'x', alpha=.5, label='cold')
            lim = np.array([E[['py_fair', ref]].min().min() * .8, E[['py_fair', ref]].max().max() * 1.2]); ax.plot(lim, lim, 'k:'); ax.fill_between(lim, lim / (1 + a.tol), lim * (1 + a.tol), color='gray', alpha=.15, label=f'tie (+-{a.tol:.0%})'); ax.set_xlabel('fair Python ms'); ax.set_ylabel('C++ ms'); ax.legend(); fig.tight_layout(); fig.savefig(os.path.join(out, 'exp3_scatter.png'), dpi=130)
    except Exception as e: print('plots skipped:', e)

if __name__ == '__main__': main()
