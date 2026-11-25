#!/usr/bin/env python3
"""Experiment 3 (1d) scalability figure in the style of experiment 1a: runtime (ms) against the size variable that correlates best with it, one line per system, marker shape = TYPE OF QUERY (spmm, chain3, star, batched).
usage: scalability_exp3.py <exp3_table.csv> [--out DIR] [--all-arms]
Points = every case; line = log-log least-squares trend (slope in the legend: 1 = proportional to x, < 1 = a fixed cost dominates). Systems (colour): AGrEe+ForeSum (Gate) = fs_gate (the learned gate decides the route); AGrEe+ForeSum (no gate) = fs_open (gate open = not activated); PyTorch = the hand-written eager Python of the experiment, two lines:
  'PyTorch, from dense input'  = the best variant that converts its dense operands itself (the fair one), 'PyTorch, pre-built sparse operands' = also best of the variants fed sparse tensors built beforehand (conversion not charged).
--all-arms adds AGrEe legacy and AGrEe with the compiled-in decision (cold).
x = the data dimension with the largest |Spearman| correlation with log(time) over all (case, system) points of the phase, among: n (matrix side), density, dense cells (n^2), non-zeros per sparse operand (density * n^2), exactly as plot_exp1.py ranks batch / width / depth / cells.
One figure per phase (exp3_scalability_fwd.png, exp3_scalability_fwd_bwd.png), one panel per type of query, the best-correlated x chosen per panel; the one-shot first-call phases are not a scalability quantity and are not drawn. Axis scales come from plot_exp1.auto_scale (printed under each panel)."""
import argparse, os, re
import numpy as np, pandas as pd

ARMS = {'fs_gate': ('AGrEe+ForeSum (Gate)', 'C3', '-'), 'fs_open': ('AGrEe+ForeSum (no gate)', 'C1', '--'), 'py_fair': ('PyTorch, from dense input', 'k', '-'), 'py_best': ('PyTorch, pre-built sparse operands', '0.45', '--'),
        'cold': ('AGrEe, compiled-in decision', 'C2', ':'), 'legacy': ('AGrEe legacy', 'C0', ':')}
MARK = {'spmm': 'o', 'chain3': 's', 'star': '^', 'batched': 'D'}; QUERY = {'spmm': 'spmm: S@D', 'chain3': 'chain3: S@S@D', 'star': 'star (sum of products)', 'batched': 'batched sparse matmul'}

def sizes(case):
    m = re.match(r'([a-z0-9]+)_n(\d+)_d([0-9.]+)$', case)
    if not m: return None
    n, d = int(m.group(2)), float(m.group(3)); return dict(workload=m.group(1), n=n, density=d, cells=float(n) * n, nnz=d * n * n)

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter); ap.add_argument('table'); ap.add_argument('--out'); ap.add_argument('--all-arms', action='store_true'); ap.add_argument('--phases', default='fwd,fwd_bwd'); ap.add_argument('--bins', type=int, default=8); a = ap.parse_args()
    import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
    from logds.AGREE.experiments.exp1a.reports.plot_exp1 import auto_scale, style
    D = pd.read_csv(a.table); out = a.out or os.path.dirname(os.path.abspath(a.table)); os.makedirs(out, exist_ok=True)
    S = pd.DataFrame([dict(sizes(c), case=c) for c in D.case.unique() if sizes(c)]); D = D.merge(S, on='case'); arms = [k for k in ARMS if k in D and (a.all_arms or k in ('fs_gate', 'fs_open', 'py_fair', 'py_best'))]
    XL = {'n': 'matrix side n', 'density': 'density', 'cells': 'dense elements per operand (n^2)', 'nnz': 'non-zeros per sparse operand (density * n^2)'}; L = ['# scalability (exp3): best-correlated size variable per phase and query', '']
    for ph in [p for p in a.phases.split(',') if p in set(D.phase)]:
        works = [w for w in MARK if w in set(D.workload)]; fig, axs = plt.subplots(1, len(works), figsize=(4.6 * len(works), 4.8), squeeze=False)
        for ax, w in zip(axs[0], works):
            d = D[(D.phase == ph) & (D.workload == w)]; long = pd.concat([d[['n', 'density', 'cells', 'nnz']].assign(arm=k, ms=d[k]) for k in arms]).dropna(subset=['ms']); long = long[long.ms > 0]
            rank = {c: abs(float(long[c].rank().corr(np.log(long.ms).rank()))) for c in ('n', 'density', 'cells', 'nnz') if long[c].nunique() > 2}; xcol = max(rank, key=rank.get)
            xs, wx = auto_scale(long[xcol].values); ys, wy = auto_scale(long.ms.values)
            for k in arms:
                lab, col, ls = ARMS[k]; g = long[long.arm == k]; mk = {'fs_gate': 'o', 'fs_open': 's', 'py_fair': 'v', 'py_best': '^'}.get(k, 'x'); hollow = k == 'fs_open'
                ax.plot(g[xcol], g.ms, ls='', marker=mk, ms=5 if k != 'fs_gate' else 6, color=col, mfc='none' if hollow else col, alpha=.55, zorder=2)      # every case, no line between them: time is not a function of x alone (n and density both act)
                if g[xcol].nunique() > 2:
                    b1, b0 = np.polyfit(np.log(g[xcol]), np.log(g.ms), 1); xx = np.geomspace(g[xcol].min(), g[xcol].max(), 50); lw = {'fs_gate': 2.8, 'fs_open': 1.4}.get(k, 1.6)
                    ax.plot(xx, np.exp(b0 + b1 * np.log(xx)), ls='--' if hollow else ('-' if k != 'py_best' else '-.'), lw=lw, color=col, zorder={'fs_gate': 3, 'fs_open': 4}.get(k, 2), label=f'{ARMS[k][0]}  (slope {b1:.2f})')
                    L.append(f'{ph} / {w} / {k}: log-log slope {b1:.2f}')
            style(ax, xs, ys, XL[xcol], f'{ph} time (ms)', f'x: {xs} ({wx}); y: {ys} ({wy})'); ax.set_title(f'{QUERY[w]}\nx = {xcol} (|rho| ' + ', '.join(f'{k} {v:.2f}' for k, v in rank.items()) + ')', fontsize=8)
            L.append(f'{ph} / {w}: x = {xcol}; |Spearman rho| with log time: ' + ', '.join(f'{k} {v:.2f}' for k, v in rank.items()))
        axs[0][0].legend(fontsize=7, loc='upper left'); fig.suptitle(f'Experiment 3 (1d), {ph}: AGrEe+ForeSum (Gate / no gate) vs hand-written eager PyTorch, one panel per type of query (point = case, line = log-log trend)', fontsize=10); fig.tight_layout(rect=(0, 0, 1, .93))
        for ext in ('png', 'pdf'): fig.savefig(os.path.join(out, f'exp3_scalability_{ph}.{ext}'), dpi=140, bbox_inches='tight')
        print('->', os.path.join(out, f'exp3_scalability_{ph}.png'))
    open(os.path.join(out, 'exp3_scalability.md'), 'w').write('\n'.join(L) + '\n'); print('\n'.join(L))

if __name__ == '__main__': main()
