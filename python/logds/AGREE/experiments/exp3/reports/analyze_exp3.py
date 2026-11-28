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
    keep = set(a.cases.split(',')) if a.cases else (set(open(a.cases_file).read().split()) if a.cases_file else None); spread = {}; MISS = []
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
        pp = load([a.python_dir] if a.python_dir else a.dirs, 'pyplan')       # PyTorch's own plan of the YAML model: eager (torch.einsum on the dense operands) and torch.jit.trace
        if pp is not None:
            pp = pp[pp.median_ms > 0]
            if keep is not None: pp = pp[pp.case_id.isin(keep)]
            for var, col in (('eager', 'py_eager'), ('script', 'py_jit'), ('script_fused', 'py_jit_fused'), ('compile', 'py_compile')):
                v = pp[pp.variant == var]
                if len(v): T[col] = v.groupby(['case_id', 'phase']).median_ms.median()
        D = pd.DataFrame(T); D.index.names = ['case', 'phase']; D = D.reset_index(); mi = pd.MultiIndex.from_product([sorted(D.case.unique()), sorted(D.phase.unique())], names=['case', 'phase']); D = D.set_index(['case', 'phase']).reindex(mi).reset_index()   # every (case, phase): a cell without a result stays NaN = MISSING (drawn as missing, never dropped)
        for d_ in [a.python_dir] + list(a.dirs):
            if d_ and os.path.exists(os.path.join(d_, 'e2e_missing.csv')): MISS.append(pd.read_csv(os.path.join(d_, 'e2e_missing.csv')))
        os.makedirs(out, exist_ok=True); D.to_csv(os.path.join(out, 'exp3_table.csv'), index=False)
    os.makedirs(out, exist_ok=True); D['workload'] = D.case.str.split('_').str[0]; arms = [x for x in ARMS if x in D]
    def nz(arm, d): return np.array([(spread[arm].get((c, p), np.nan) - 1) if arm in spread else 0.0 for c, p in zip(d.case, d.phase)]) if spread else None
    nzf = lambda arm, d: np.nan_to_num(nz(arm, d)) if spread else None
    S = D[D.phase.isin(STEADY)]; C0 = D[D.phase.isin(COLD)]; HP = 'py_fair' in D
    L = [f'# {a.title}: C++ engines vs hand-written Python', '', f'{len(D)} (case, phase) rows' + (f' (restricted to {len(keep)} cases)' if keep else '') + f'; medians over sessions x repetitions; arms {arms}' + (' + python' if HP else ''),
         'Systems: fs_gate = AGrEe+ForeSum (Gate), fs_open = AGrEe+ForeSum (no gate: gate open = not activated), cold = AGrEe with the compiled-in decision, legacy = AGrEe legacy engine. Python references: PyTorch eager and PyTorch JIT are PyTorch\'s OWN plan of the same model (the dense operands it needs are PyTorch\'s cost); the hand-written variants are an oracle over per-query kernels, not what PyTorch does by default.', f'**Verdict rule: TIE when two times differ by less than {a.tol:.0%} or by less than {a.abs_ms} ms (or by the arms\' own repetition spread when larger); only differences beyond that are a WIN or a LOSS.** Steady phases (fwd, fwd_bwd) and one-shot first-call phases (cold_*) are separate.', '']
    REFS = [(c, n) for c, n in (('py_eager', 'PyTorch eager (torch.einsum on the dense operands)'), ('py_jit', 'PyTorch JIT (torch.jit.trace of the model)'), ('py_compile', 'PyTorch torch.compile'), ('py_fair', 'hand-written PyTorch, from dense input (oracle over kernels)'), ('py_best', 'hand-written PyTorch, pre-built sparse operands (oracle)')) if c in D]
    ref = 'fs_gate' if 'fs_gate' in D else arms[-1]
    for rc, rn in REFS:
        Sp = S.dropna(subset=[rc]); nmiss = int(S[rc].isna().sum()); L += [f'## Steady phases against {rn}', '', f'{len(Sp)} of {len(S)} steady rows have a result for this reference; **{nmiss} are MISSING** (the reference could not run: see "Missing points" below). Only rows where both sides have a result are scored.', '',
                                                                                  '| arm | summed ms | geomean speed-up | win / tie / loss |', '|---|---|---|---|', f'| {rn} | {Sp[rc].sum():.1f} | - | - |']
        for n in arms:
            v = verdict(Sp[rc].values, Sp[n].values, a.tol, a.abs_ms, nzf(n, Sp)); c = count(v); L.append(f'| {n} | {Sp[n].sum():.1f} | {np.exp(np.log(Sp[rc] / Sp[n]).mean()):.2f}x | {c["win"]} / {c["tie"]} / {c["loss"]} |')
        L.append('')
    if REFS:
        L += [f'### per workload ({ref}, steady phases)', '', '| workload | phase | ' + ' | '.join(c for c, _ in REFS) + ' |', '|---|---|' + '---|' * len(REFS)]
        for (w, ph), g in S.groupby(['workload', 'phase']):
            cells = []
            for rc, _ in REFS: gg = g.dropna(subset=[rc]); c = count(verdict(gg[rc].values, gg[ref].values, a.tol, a.abs_ms, nzf(ref, gg))) if len(gg) else None; cells.append(f'{np.exp(np.log(gg[rc] / gg[ref]).mean()):.2f}x  {c["win"]}/{c["tie"]}/{c["loss"]}' + (f' ({len(g) - len(gg)} missing)' if len(gg) < len(g) else '') if len(gg) else f'all {len(g)} missing')
            L.append(f'| {w} | {ph} | ' + ' | '.join(cells) + ' |')
        L += ['', '(cells: geomean speed-up, win/tie/loss)']
    M = pd.concat(MISS, ignore_index=True) if MISS else pd.DataFrame(columns=['arm', 'case_id', 'reason'])
    holes = [(rc, r.case, r.phase) for rc, _ in REFS + [(x, x) for x in arms] for r in D[D.phase.isin(STEADY)].itertuples() if np.isnan(getattr(r, rc))]
    if holes:
        reason = {(r.arm, r.case_id): r.reason for r in M.itertuples()}; amap = {'py_eager': 'pyplan', 'py_jit': 'pyplan', 'py_compile': 'pyplan', 'py_fair': 'python', 'py_best': 'python'}
        L += ['', '## Missing points (no result: not a tie, not a loss)', '', 'A result is missing when the run was killed by the memory limit, timed out, or the variant could not be built; these cases are drawn as crosses on the bottom edge of the scalability figures.', '', '| system | case | phase | reason |', '|---|---|---|---|']
        L += [f'| {rc} | {c} | {p} | {reason.get((amap.get(rc, rc), c), "no result recorded")} |' for rc, c, p in holes]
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
        if REFS:
            PREF = REFS[0][0]; ref = 'fs_gate' if 'fs_gate' in D else arms[-1]; E = S.dropna(subset=[PREF]).sort_values(['workload', 'case', 'phase']); r = (E[PREF] / E[ref]).values; fig, ax = plt.subplots(figsize=(14, 4.5))
            cols = {'spmm': 'tab:blue', 'chain3': 'tab:orange', 'star': 'tab:green', 'batched': 'tab:red'}; v = verdict(E[PREF].values, E[ref].values, a.tol, a.abs_ms, nzf(ref, E))
            ax.bar(range(len(E)), r, color=[cols.get(w, 'gray') if x != 'tie' else 'lightgray' for w, x in zip(E.workload, v)], edgecolor=['k' if x == 'loss' else 'none' for x in v]); ax.axhspan(1 / (1 + a.tol), 1 + a.tol, color='gray', alpha=.15, zorder=0); ax.axhline(1, color='k', lw=1); ax.set_yscale('log')
            ax.set_xticks(range(len(E))); ax.set_xticklabels([f'{c}:{p}' for c, p in zip(E.case, E.phase)], rotation=90, fontsize=6); ax.set_ylabel(f'{ref} vs ' + PREF + ' (>1 = C++ faster; grey band / grey bars = TIE)'); ax.set_title(a.title + ' (steady phases)')
            ax.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=c) for c in cols.values()] + [plt.Rectangle((0, 0), 1, 1, color='lightgray')], labels=list(cols) + ['tie'], ncol=5); fig.tight_layout(); fig.savefig(os.path.join(out, 'exp3_speedup.png'), dpi=130)
            fig, ax = plt.subplots(figsize=(5.5, 5.5)); ax.loglog(E[PREF], E[ref], '.', label=ref)
            if 'cold' in E: ax.loglog(E[PREF], E.cold, 'x', alpha=.5, label='cold')
            lim = np.array([E[[PREF, ref]].min().min() * .8, E[[PREF, ref]].max().max() * 1.2]); ax.plot(lim, lim, 'k:'); ax.fill_between(lim, lim / (1 + a.tol), lim * (1 + a.tol), color='gray', alpha=.15, label=f'tie (+-{a.tol:.0%})'); ax.set_xlabel('' + PREF + ' ms'); ax.set_ylabel('C++ ms'); ax.legend(); fig.tight_layout(); fig.savefig(os.path.join(out, 'exp3_scatter.png'), dpi=130)
    except Exception as e: print('plots skipped:', e)

if __name__ == '__main__': main()
