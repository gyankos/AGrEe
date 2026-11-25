#!/usr/bin/env python3
"""Noise floor of the route table (experiment 3 / 1d, but valid for any table_reps.csv.gz of run_table.sh): is the machine stable enough that plain (noise-free) training labels are justified?
Reads <table_dir>/table_reps.csv.gz (one row per repetition: case, route, want, thr, status, ms, rep_idx, session, core) and writes noise_floor.md / noise_floor.png / noise_cells.csv to --out.
Per (case, route, want, thr) cell, from the ok repetitions:
  within-session spread   max/min of the repetitions of ONE session (median over sessions)                       -> jitter of the machine in one pass
  between-session offset  max/min of the per-session medians                                                    -> clock / host state drift (a VM can alternate core-speed states)
  first-repetition bias   median(first rep) / median(other reps) in the same session                            -> cold effect the label (a median) hides
Decision-level view (what matters for the labels): per case, the best route of every session. A case is DECIDABLE when the best route is the same in all sessions and the runner-up is slower than
the cell's noise (between-session spread); AMBIGUOUS cases are those whose top routes are within the noise: either pick is equivalent and a pick there is not a misclassification.
usage: noise_floor.py <table_dir> [--out DIR] [--max-spread 1.10]   exit status 3 when the median between-session spread exceeds --max-spread (labels from this machine state are not clean)"""
import argparse, os, sys
import numpy as np, pandas as pd

KEY = ['case', 'route', 'want', 'thr']

def cells(R):
    ok = R[(R.status == 'ok') & (R.ms > 0)].copy(); rows = []
    for k, g in ok.groupby(KEY, sort=False):
        per = g.groupby('session').ms; med = per.median()
        within = per.apply(lambda x: x.max() / x.min() if len(x) > 1 else np.nan).median()
        first = g[g.rep_idx == 0].groupby('session').ms.median(); rest = g[g.rep_idx > 0].groupby('session').ms.median(); fb = (first / rest).dropna().median() if len(rest) else np.nan
        rows.append(dict(zip(KEY, k), n_sessions=len(med), n_reps=len(g), ms=g.ms.median(), within=within, between=med.max() / med.min() if len(med) > 1 else np.nan, first_rep_bias=fb))
    return pd.DataFrame(rows)

def decisions(R, C):
    ok = R[(R.status == 'ok') & (R.ms > 0)]; sm = ok.groupby(KEY + ['session']).ms.median().reset_index(); out = []
    for case, g in sm.groupby('case'):
        best = {s: x.loc[x.ms.idxmin(), ['route', 'want', 'thr']].tolist() for s, x in g.groupby('session')}; ids = {tuple(v) for v in best.values()}
        allm = g.groupby(['route', 'want', 'thr']).ms.median().sort_values(); top, second = (allm.iloc[0], allm.iloc[1]) if len(allm) > 1 else (allm.iloc[0], np.nan)
        cc = C[(C.case == case)]; noise = np.nanmedian(cc.between) if len(cc) else np.nan
        out.append(dict(case=case, routes=len(allm), best_agrees_across_sessions=len(ids) == 1, runner_up_gap=second / top if top > 0 else np.nan, case_noise=noise,
                        decidable=(len(ids) == 1) and (second / top > (noise if np.isfinite(noise) else 1.0))))
    return pd.DataFrame(out)

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter); ap.add_argument('table_dir'); ap.add_argument('--out'); ap.add_argument('--max-spread', type=float, default=1.10); a = ap.parse_args()
    out = a.out or a.table_dir; os.makedirs(out, exist_ok=True); p = os.path.join(a.table_dir, 'table_reps.csv.gz')
    if not os.path.exists(p): p = os.path.join(a.table_dir, 'run', 'table_reps.csv.gz')
    R = pd.read_csv(p); C = cells(R); D = decisions(R, C); C.to_csv(os.path.join(out, 'noise_cells.csv'), index=False)
    q = lambda s, f=.9: float(np.nanquantile(s, f)); L = ['# Noise floor of the route table', '', f'{len(R)} repetition rows, {R.session.nunique()} sessions on cores {sorted(R.core.unique())}, {len(C)} ok cells in {C.case.nunique()} cases; status {R.status.value_counts().to_dict()}', '',
         '| quantity (max/min of repetitions, 1.00 = no noise) | median | p90 | max |', '|---|---|---|---|']
    for lab, col in (('within one session', 'within'), ('between sessions (median of each)', 'between'), ('first repetition / the others', 'first_rep_bias')):
        s = C[col].dropna(); L.append(f'| {lab} | {s.median():.3f} | {q(s):.3f} | {s.max():.3f} |' if len(s) else f'| {lab} | - | - | - |')
    nd = int(D.decidable.sum()); L += ['', f'Cases whose best route is the same in every session: {int(D.best_agrees_across_sessions.sum())} of {len(D)}; DECIDABLE (same best AND runner-up slower than the noise): {nd} of {len(D)}.',
          f'The other {len(D) - nd} cases are ambiguous within the noise: a pick there is not a misclassification, and a label there carries no information beyond "these routes are equivalent".', '']
    med = float(C.between.median()) if C.between.notna().any() else float('nan'); verdict = 'CLEAN' if med <= a.max_spread else 'NOT CLEAN'
    L += [f'**Verdict: {verdict}** (median between-session spread {med:.3f}, limit {a.max_spread:.2f}). ' + ('Plain labels (medians) are justified on this machine state.' if verdict == 'CLEAN' else 'Pin / shield / set the governor and re-run, or the labels need a noise-aware treatment.')]
    open(os.path.join(out, 'noise_floor.md'), 'w').write('\n'.join(L) + '\n'); D.to_csv(os.path.join(out, 'noise_cases.csv'), index=False); print('\n'.join(L))
    try:
        import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
        fig, ax = plt.subplots(1, 3, figsize=(15, 4))
        for a_, col, t in ((ax[0], 'within', 'within one session'), (ax[1], 'between', 'between sessions')):
            s = C[col].dropna(); a_.hist(np.log10(s.clip(lower=1)), bins=40); a_.set_xlabel('log10(max/min)'); a_.set_title(t); a_.axvline(np.log10(a.max_spread), color='r', ls='--')
        ax[2].scatter(D.runner_up_gap.clip(upper=5), D.case_noise.clip(upper=5), c=np.where(D.decidable, 'tab:green', 'tab:red'), s=14); ax[2].plot([1, 5], [1, 5], 'k:'); ax[2].set_xlabel('runner-up / best'); ax[2].set_ylabel('between-session spread'); ax[2].set_title('cases (green = decidable)')
        fig.tight_layout(); fig.savefig(os.path.join(out, 'noise_floor.png'), dpi=130)
    except Exception as e: print('plot skipped:', e)
    sys.exit(0 if verdict == 'CLEAN' else 3)

if __name__ == '__main__': main()
