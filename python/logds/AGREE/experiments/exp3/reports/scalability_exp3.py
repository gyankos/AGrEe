#!/usr/bin/env python3
"""Experiment 3 (1d) scalability figure in the style of experiment 1a: runtime (ms) against the size variable that correlates best with it, one line per system, one SUBPLOT per type of query (spmm, chain3, star, batched), one figure per phase (forward, forward+backward).
usage: scalability_exp3.py <exp3_table.csv> [--out DIR] [--all-arms]
Points = every case; line = log-log least-squares trend (slope in the legend: 1 = proportional to x, < 1 = a fixed cost dominates). Systems (colour): AGrEe+ForeSum (Gate) = fs_gate (the learned gate decides the route); AGrEe+ForeSum (no gate) = fs_open (gate open = not activated); PyTorch = the hand-written eager Python of the experiment, two lines:
  'PyTorch, from dense input'  = the best variant that converts its dense operands itself (the fair one), 'PyTorch, pre-built sparse operands' = also best of the variants fed sparse tensors built beforehand (conversion not charged).
--all-arms adds AGrEe legacy and AGrEe with the compiled-in decision (cold).
x = per subplot, the data dimension with the largest |Spearman| correlation with log(time) over the (case, system) points of that query and phase, among: n (matrix side), density, dense cells (n^2), non-zeros per sparse operand (density * n^2), exactly as plot_exp1.py ranks batch / width / depth / cells.
One figure per phase (exp3_scalability_fwd.png, exp3_scalability_fwd_bwd.png), one panel per type of query, the best-correlated x chosen per panel; the one-shot first-call phases are not a scalability quantity and are not drawn. Axis scales come from plot_exp1.auto_scale (printed under each panel)."""
import argparse, os, re
import numpy as np, pandas as pd

ARMS = {'py_eager': ('PyTorch eager (torch.einsum, dense operands)', 'k', '-'), 'py_jit': ('PyTorch JIT (torch.jit.trace)', '0.3', '-.'), 'py_compile': ('PyTorch torch.compile', '0.2', '-.'), 'fs_gate': ('AGrEe+ForeSum (Gate)', 'C3', '-'), 'fs_open': ('AGrEe+ForeSum (no gate)', 'C1', '--'), 'py_fair': ('hand-written PyTorch, from dense input', 'k', '-'), 'py_best': ('hand-written PyTorch oracle, pre-built sparse operands', '0.6', ':'),
        'cold': ('AGrEe, compiled-in decision', 'C2', ':'), 'legacy': ('AGrEe legacy', 'C0', ':')}
MARK = {'spmm': 'o', 'chain3': 's', 'star': '^', 'batched': 'D'}; QUERY = {'spmm': 'spmm: S@D', 'chain3': 'chain3: S@S@D', 'star': 'star (sum of products)', 'batched': 'batched sparse matmul'}

def sizes(case):
    m = re.match(r'([a-z0-9]+)_n(\d+)_d([0-9.]+)$', case)
    if not m: return None
    n, d = int(m.group(2)), float(m.group(3)); return dict(workload=m.group(1), n=n, density=d, cells=float(n) * n, nnz=d * n * n)

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter); ap.add_argument('table'); ap.add_argument('--out'); ap.add_argument('--all-arms', action='store_true'); ap.add_argument('--phases', default='fwd,fwd_bwd')
    a = ap.parse_args(); import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
    from logds.AGREE.experiments.exp1a.reports.plot_exp1 import auto_scale, style
    D = pd.read_csv(a.table); out = a.out or os.path.dirname(os.path.abspath(a.table)); os.makedirs(out, exist_ok=True)
    S = pd.DataFrame([dict(sizes(c), case=c) for c in D.case.unique() if sizes(c)]); D = D.merge(S, on='case'); plan = [k for k in ('py_eager', 'py_jit', 'py_compile') if k in D]; arms = [k for k in ARMS if k in D and (a.all_arms or k in ('fs_gate', 'fs_open', 'py_best') + (tuple(plan) if plan else ('py_fair',)))]
    XL = {'n': 'matrix side n', 'density': 'density', 'cells': 'dense elements per operand (n^2)', 'nnz': 'non-zeros per sparse operand (density * n^2)'}; LL = ['# scalability (exp3): best-correlated size variable per query', '']; TITLE = {'fwd': 'Forward', 'fwd_bwd': 'Forward + backward'}
    for ph in [p for p in a.phases.split(',') if p in set(D.phase)]:
        d = D[D.phase == ph]; fig, axs = plt.subplots(2, 2, figsize=(13, 9.5)); LL.append(f'## {ph}')
        for ax, (w, qname) in zip(axs.ravel(), QUERY.items()):
            q = d[d.workload == w]
            if q.empty: ax.axis('off'); continue
            allp = pd.concat([q[['n', 'density', 'cells', 'nnz']].assign(arm=k, ms=q[k]) for k in arms]); long = allp.dropna(subset=['ms']); long = long[long.ms > 0]
            rank = {c: abs(float(long[c].rank().corr(np.log(long.ms).rank()))) for c in ('n', 'density', 'nnz') if long[c].nunique() > 2}; xcol = max(rank, key=rank.get)
            xs, wx = auto_scale(long[xcol].values); ys, wy = auto_scale(long.ms.values)
            for k in arms:
                lab, col, ls = ARMS[k]; g = long[long.arm == k].groupby(xcol).ms.agg(['median', 'min', 'max']).sort_index(); lsx = '--' if k == 'fs_open' else ls
                ax.fill_between(g.index, g['min'], g['max'], color=col, alpha=.08, lw=0); ax.plot(g.index, g['median'], ls=lsx, lw={'fs_gate': 2.6, 'fs_open': 1.3}.get(k, 1.5), marker={'fs_gate': 'o', 'fs_open': 's', 'py_fair': 'D', 'py_best': 'v', 'py_eager': 'D', 'py_jit': 'P', 'py_compile': 'h', 'cold': 'x', 'legacy': '+'}[k],
                                                            ms={'fs_gate': 7, 'fs_open': 4}.get(k, 5), color=col, mfc='none' if k == 'fs_open' else col, zorder={'fs_gate': 3, 'fs_open': 4}.get(k, 2), label=lab)
            for ai, k in enumerate(arms):       # MISSING points: the system produced no result for this case (memory limit, timeout, variant not buildable) -> a cross on the bottom edge, never silently dropped
                mx = allp[(allp.arm == k) & allp.ms.isna()][xcol].unique()
                if len(mx): ax.plot(mx, np.full(len(mx), 0.012 + 0.025 * ai), ls='', marker='x', ms=8, mew=2, color=ARMS[k][1], transform=ax.get_xaxis_transform(), clip_on=False, zorder=5); LL.append(f'{ph} {w}: {ARMS[k][0]} has NO result for {len(mx)} x value(s): {sorted(round(float(v), 4) for v in mx)}')
            style(ax, xs, ys, XL[xcol], f'{ph} time (ms)', f'x: {xs} ({wx}); y: {ys} ({wy})'); ax.set_title(f'{qname}: x = {xcol} (|rho| ' + ', '.join(f'{k} {v:.2f}' for k, v in rank.items()) + ')', fontsize=9); LL.append(f'{w}: x = {xcol}; |rho| ' + ', '.join(f'{k} {v:.2f}' for k, v in rank.items()))
        h_, l_ = axs[0][0].get_legend_handles_labels(); from matplotlib.lines import Line2D; axs[0][0].legend(h_ + [Line2D([], [], ls='', marker='x', color='gray', mew=2, label='x on the bottom edge = no result (could not run)')], l_ + ['x on the bottom edge = no result (could not run)'], fontsize=7, loc='upper left'); fig.suptitle(f'Experiment 3 (1d), {TITLE[ph]}: AGrEe+ForeSum vs PyTorch, one panel per type of query (line = median over the cases sharing x, band = min-max)', fontsize=10); fig.tight_layout(rect=(0, 0, 1, .96))
        for ext in ('png', 'pdf'): fig.savefig(os.path.join(out, f'exp3_scalability_{ph}.{ext}'), dpi=140, bbox_inches='tight')
        plt.close(fig)
    open(os.path.join(out, 'exp3_scalability.md'), 'w').write('\n'.join(LL) + '\n'); print('\n'.join(LL))

if __name__ == '__main__': main()
