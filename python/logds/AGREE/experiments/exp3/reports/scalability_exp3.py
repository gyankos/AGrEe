#!/usr/bin/env python3
"""Experiment 3 (1d) scalability figure in the style of experiment 1a: runtime (ms) against the size variable that correlates best with it, one line per system, marker shape = TYPE OF QUERY (spmm, chain3, star, batched).
usage: scalability_exp3.py <exp3_table.csv> [--out DIR] [--all-arms]
Systems (colour): AGrEe+ForeSum (Gate) = fs_gate (the learned gate decides the route); AGrEe+ForeSum (no gate) = fs_open (gate open = not activated); PyTorch = the hand-written eager Python of the experiment, two lines:
  'PyTorch, from dense input'  = the best variant that converts its dense operands itself (the fair one), 'PyTorch, pre-built sparse operands' = also best of the variants fed sparse tensors built beforehand (conversion not charged).
--all-arms adds AGrEe legacy and AGrEe with the compiled-in decision (cold).
x = the data dimension with the largest |Spearman| correlation with log(time) over all (case, system) points of the phase, among: n (matrix side), density, dense cells (n^2), non-zeros per sparse operand (density * n^2), exactly as plot_exp1.py ranks batch / width / depth / cells.
One figure per phase (fwd, fwd_bwd) side by side; the one-shot first-call phases are not a scalability quantity and are not drawn. Axis scales come from plot_exp1.auto_scale (printed under each panel)."""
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
    phases = [p for p in a.phases.split(',') if p in set(D.phase)]; fig, axs = plt.subplots(1, len(phases), figsize=(8 * len(phases), 6.2), squeeze=False); L = ['# scalability (exp3): best-correlated size variable', '']
    for ax, ph in zip(axs[0], phases):
        d = D[D.phase == ph]; long = pd.concat([d[['workload', 'n', 'density', 'cells', 'nnz']].assign(arm=k, ms=d[k]) for k in arms]).dropna(subset=['ms']); long = long[long.ms > 0]
        rank = {c: abs(float(long[c].rank().corr(np.log(long.ms).rank()))) for c in ('n', 'density', 'cells', 'nnz') if long[c].nunique() > 2}; xcol = max(rank, key=rank.get)
        xs, wx = auto_scale(long[xcol].values); ys, wy = auto_scale(long.ms.values)
        xv = np.sort(long[xcol].unique()); edges = np.geomspace(xv.min(), xv.max() * (1 + 1e-9), a.bins + 1) if len(xv) > a.bins else None   # like plot_exp1.aggregate: log-spaced bins, median of the cases that share a bin
        key = np.digitize(long[xcol], edges[1:-1]) if edges is not None else long[xcol].values; long = long.assign(_k=key)
        for k in arms:
            lab, col, ls = ARMS[k]; z = {'fs_gate': 3, 'fs_open': 4}.get(k, 2); lw = {'fs_gate': 2.6, 'fs_open': 1.2}.get(k, 1.3); lsx = '--' if k == 'fs_open' else ls; ms_ = {'fs_gate': 8, 'fs_open': 4}.get(k, 5)
            for w, m in MARK.items():
                g = long[(long.arm == k) & (long.workload == w)].groupby('_k').agg(x=(xcol, lambda v: float(np.exp(np.log(v).mean()))), y=('ms', 'median')).sort_values('x')
                if len(g): ax.plot(g.x, g.y, ls=lsx, lw=lw, marker=m, ms=ms_, color=col, alpha=.9, zorder=z, mfc='none' if k == 'fs_open' else col)
        xl = {'n': 'matrix side n', 'density': 'density', 'cells': 'dense elements per operand (n^2)', 'nnz': 'non-zeros per sparse operand (density * n^2)'}[xcol]
        style(ax, xs, ys, xl, f'{ph} time (ms), median over the cases in an x bin', f'x: {xs} ({wx}); y: {ys} ({wy})'); ax.set_title(f'{ph}: best-correlated x = {xcol} (|rho| ' + ', '.join(f'{k} {v:.2f}' for k, v in rank.items()) + ')', fontsize=9)
        L.append(f'{ph}: x = {xcol}; |Spearman rho| with log time: ' + ', '.join(f'{k} {v:.2f}' for k, v in rank.items()))
    from matplotlib.lines import Line2D
    h = [Line2D([], [], color=ARMS[k][1], ls=ARMS[k][2], label=ARMS[k][0]) for k in arms] + [Line2D([], [], color='0.3', ls='', marker=m, label=QUERY[w]) for w, m in MARK.items()]
    axs[0][0].legend(handles=h, fontsize=7, loc='upper left'); fig.suptitle('Experiment 3 (1d): gated-MLP pipeline with the einsum node, AGrEe+ForeSum vs PyTorch (colour = system, marker = type of query)', fontsize=10); fig.tight_layout(rect=(0, 0, 1, .95))
    for ext in ('png', 'pdf'): fig.savefig(os.path.join(out, f'exp3_scalability.{ext}'), dpi=140, bbox_inches='tight')
    open(os.path.join(out, 'exp3_scalability.md'), 'w').write('\n'.join(L) + '\n'); print('\n'.join(L), '\n->', os.path.join(out, 'exp3_scalability.png'))

if __name__ == '__main__': main()
