#!/usr/bin/env python3
"""plot_exp1.py - the final figure of experiment 1 (jit_gated_mlp): C++ (logds) against the PyTorch variants, from all.csv + manifest_sizes.csv (make_manifest.py).
    plot_exp1.py <all.csv> [more.csv ...] --manifest exp1_out/experiments/manifest_sizes.csv --out DIR [--phase fwd|fwd_bwd] [--x auto|cells|batch|width|depth|flops] [--xscale auto|linear|log] [--yscale ...]
Panels (one figure per phase):
  row 1   time against the swept variable, one panel per sweep (batch / width / depth; the other two are fixed there), one line per system
  row 2   time against the predominant data dimension (every case, all sweeps), speed-up of PyTorch eager over every other system against the same x, cold time to the first result (cold_* rows, if any)
x = a DATA dimension, never a time or a rate: `auto` ranks batch, width, depth and `cells` (total elements of all operands) by rank correlation with the time and takes the best; `--x flops` (a COUNT of operations, 2*batch*weight cells, derived from the sizes) stays available as a secondary view.
Scales: every axis is decided by `auto_scale` (see its docstring) and the choice is printed and written under each panel, so a log-log, log-linear, linear-log or linear-linear plot is never an accident of the defaults.
Also written: <out>/exp1_overview.{png,pdf} (ONE bird's-eye figure: the predominant data dimension - the size variable most rank-correlated with the time - against the median time over the cases sharing an x value; --x batch|width|depth forces the axis), <out>/exp1_fig_<phase>.{png,pdf}, <out>/exp1_fit_<phase>.csv (log-log exponent of the time against the FLOPs, small and large half, per system)."""
import argparse, os, sys, collections
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from bench_common import system_of

LABEL = {'cells': 'data size: elements of all operands (inputs + parameters)', 'flops': 'GEMM work: floating-point operations (count, not a rate)'}
COLD = ('cold_build', 'cold_first_fwd', 'cold_first_fwd_bwd')


def auto_scale(values, forced='auto'):
    """-> ('log' | 'linear', reason).  Log is possible only when every value is > 0.  Rule (the same for x and y, so the four combinations come out of two independent decisions):
       * span = log10(max / min) < 0.7 (less than ~5x): linear (a log axis would only squeeze the data);
       * span >= 2 (two decades or more): log (a linear axis puts most points in the first few percent of its range);
       * in between: the scale in which the sorted distinct values are more evenly spaced (smaller coefficient of variation of the gaps) - geometric grids (8, 32, 128, ...) are log, 1..10 steps are linear."""
    v = np.unique(np.asarray([x for x in values if x == x], float))
    if forced in ('linear', 'log'): return forced, 'forced'
    if len(v) < 3: return 'linear', 'fewer than 3 distinct values'
    if v.min() <= 0: return 'linear', 'non-positive values'
    span = np.log10(v.max() / v.min())
    if span < 0.7: return 'linear', f'span {span:.2f} decades'
    if span >= 2: return 'log', f'span {span:.1f} decades'
    cv = lambda a: float(np.std(np.diff(a)) / np.mean(np.diff(a)))
    cl, cg = cv(v), cv(np.log(v))
    return ('log' if cg < cl else 'linear'), f'span {span:.1f} decades, gap CV linear {cl:.2f} / log {cg:.2f}'


def load(csvs, manifest, phase):
    rows = []
    for p in csvs: rows.append(pd.read_csv(p))
    d = pd.concat(rows, ignore_index=True); d = d[d.suite == d.suite.iloc[0]] if 'suite' in d else d
    d['sys'] = [('logds ' + system_of(i, v, e)[1]) if i.startswith('logds') else f'PyTorch {v}' for i, v, e in zip(d.impl, d.variant, d.engine)]
    m = pd.read_csv(manifest)
    wc = [(n, c) for n, c in zip(m.operands.str.split(';'), m.op_numel.str.split(';'))]
    m['wcells'] = [sum(int(c) for nm, c in zip(n, cs) if nm.startswith('W')) for n, cs in wc]
    if 'batch' not in m: raise SystemExit('manifest has no `batch` column: build it with make_manifest.py from the experiments folder')
    m['flops_fwd'] = 2.0 * m.batch * m.wcells
    m['cells'] = [sum(int(c) for c in cs) for cs in m.op_numel.str.split(';')]      # data size: elements of all operands (inputs + parameters)
    d = d.merge(m[['case', 'batch', 'width', 'depth', 'flops_fwd', 'cells'] + (['sweep'] if 'sweep' in m else [])], on='case', how='inner')
    cold = d[d.phase.isin(COLD)]; d = d[d.phase == phase]
    d = d[d.median_ms > 0].groupby(['sys', 'case'], as_index=False).agg(ms=('median_ms', 'median'), batch=('batch', 'first'), width=('width', 'first'), depth=('depth', 'first'),
                                                                        flops_fwd=('flops_fwd', 'first'), cells=('cells', 'first'), **({'sweep': ('sweep', 'first')} if 'sweep' in d else {}))
    d['flops'] = d.flops_fwd * (3.0 if phase == 'fwd_bwd' else 1.0)
    return d, cold


def sweep_cases(d, name):
    """cases of one sweep: by the manifest's `sweep` label when it has one, else the cases where the other two variables take the value they have most often"""
    if 'sweep' in d: return d[d.sweep.astype(str).str.split('+').apply(lambda l: name in l)]
    other = [v for v in ('batch', 'width', 'depth') if v != name]; u = d.drop_duplicates('case')
    mask = np.ones(len(u), bool)
    for o in other: mask &= (u[o] == u[o].mode().iloc[0]).values
    return d[d.case.isin(u.case[mask])]


def style(ax, xs, ys, xl, yl, note, xticks=None):
    from matplotlib.ticker import FuncFormatter, NullFormatter
    plain = FuncFormatter(lambda v, _: f'{v:g}')
    ax.set_xscale(xs); ax.set_yscale(ys); ax.set_xlabel(xl); ax.set_ylabel(yl); ax.grid(True, which='major', alpha=.3)
    for axis, sc in ((ax.xaxis, xs), (ax.yaxis, ys)):
        if sc == 'log': axis.set_major_formatter(plain); axis.set_minor_formatter(NullFormatter())    # no overlapping 2x10^1 minor labels
    if ys == 'log' and ax.get_ylim()[1] / ax.get_ylim()[0] < 30:      # a narrow log axis would show a single tick
        lo, hi = ax.get_ylim(); t = [v for v in (.5, .7, 1, 1.5, 2, 3, 4, 6, 8, 12, 20) if lo <= v <= hi]; ax.set_yticks(t); ax.set_yticklabels([f'{v:g}' for v in t])
    if xticks is not None: ax.set_xticks(xticks); ax.set_xticklabels([f'{t:g}' for t in xticks])
    ax.text(0.5, -0.30, note, transform=ax.transAxes, ha='center', va='top', fontsize=6.5, color='0.35')


def figure(d, cold, phase, a):
    import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
    systems = sorted(d.sys.unique(), key=lambda s: (s.startswith('logds'), s)); col = {s: f'C{i}' for i, s in enumerate(systems)}; mk = {s: m for s, m in zip(systems, 'osD^vP*X')}
    fig, ax = plt.subplots(2, 3, figsize=(15, 8.6)); decisions = []

    def decide(name, vals, forced):
        sc, why = auto_scale(vals, forced); decisions.append((name, sc, why)); return sc, why

    for j, sw in enumerate(('batch', 'width', 'depth')):                       # row 1: the sweeps
        s = sweep_cases(d, sw); x = s[sw]; xs, wx = decide(f'{sw} x', x, a.xscale); ys, wy = decide(f'{sw} y', s.ms, a.yscale)
        for sy in systems:
            g = s[s.sys == sy].sort_values(sw)
            if len(g): ax[0][j].plot(g[sw], g.ms, '-', marker=mk[sy], ms=4, color=col[sy], label=sy, alpha=.9)
        style(ax[0][j], xs, ys, sw, f'{phase} time (ms)', f'x: {xs} ({wx}); y: {ys} ({wy})', xticks=sorted(x.unique())); ax[0][j].set_title(f'sweep {sw}')
    ax[0][0].legend(fontsize=7)
    xcol = predominant_x(d)[0] if a.x == 'auto' else a.x; xl = LABEL.get(xcol, xcol)               # row 2
    xs, wx = decide('x (all cases)', d[xcol], a.xscale); ys, wy = decide('time (all cases)', d.ms, a.yscale)
    for sy in systems:
        g = d[d.sys == sy].sort_values(xcol)
        ax[1][0].plot(g[xcol], g.ms, ls='', marker=mk[sy], ms=5, color=col[sy], label=sy, alpha=.8)
    style(ax[1][0], xs, ys, xl, f'{phase} time (ms)', f'x: {xs} ({wx}); y: {ys} ({wy})'); ax[1][0].set_title('all cases (one marker per case; the sweeps share the data-size axis)')
    base = d[d.sys == 'PyTorch eager'].set_index('case').ms; sp = {}
    for sy in systems:
        if sy == 'PyTorch eager': continue
        g = d[d.sys == sy].set_index('case'); r = (base / g.ms).dropna(); x = g.loc[r.index, xcol]
        sp[sy] = (x, r)
    allr = np.concatenate([r.values for _, r in sp.values()]) if sp else np.array([1.0]); ys2, wy2 = decide('speed-up', allr, a.yscale)
    for sy, (x, r) in sp.items():
        ax[1][1].plot(x.values, r.values, ls='', marker=mk[sy], ms=5, color=col[sy], label=sy, alpha=.8)
    ax[1][1].axhline(1.0, color='k', lw=.8, ls=':'); ax[1][1].legend(fontsize=7); style(ax[1][1], xs, ys2, xl, 'PyTorch eager time / system time', f'x: {xs}; y: {ys2} ({wy2})'); ax[1][1].set_title('speed-up over PyTorch eager (> 1: faster)')
    cs = cold[cold.phase.isin(COLD)].groupby(['sys', 'phase']).median_ms.apply(lambda v: float(np.exp(np.log(v[v > 0]).mean()))).unstack() if len(cold) else pd.DataFrame()
    if len(cs):
        cs = cs.reindex(columns=[c for c in COLD if c in cs]); bot = np.zeros(len(cs))
        ys3, wy3 = decide('cold', cs.sum(axis=1), a.yscale)
        for c, h in zip(cs.columns, ('C0', 'C1', 'C2')):
            ax[1][2].bar(range(len(cs)), cs[c].values, bottom=bot, color=h, label=c.replace('cold_', '')); bot += cs[c].fillna(0).values
        ax[1][2].set_xticks(range(len(cs))); ax[1][2].set_xticklabels(cs.index, rotation=30, ha='right', fontsize=7); ax[1][2].legend(fontsize=7)
        style(ax[1][2], 'linear', ys3, '', 'ms (geomean over the cases)', f'y: {ys3} ({wy3})'); ax[1][2].set_title('time to the first result (cold)')
    else: ax[1][2].axis('off')
    fig.suptitle(f'Experiment 1 (jit_gated_mlp), {phase}: scales chosen by auto_scale (shown under each panel)', fontsize=11); fig.tight_layout(rect=(0, 0.0, 1, 0.97)); fig.subplots_adjust(hspace=0.55)
    return fig, decisions


def fits(d, phase):
    out = []
    for sy, g in d.groupby('sys'):
        g = g.sort_values('cells'); n = len(g)
        if n < 6: continue
        lo, hi = g.iloc[:n // 2], g.iloc[n - n // 2:]
        sl = lambda t: float(np.polyfit(np.log(t.cells), np.log(t.ms), 1)[0])
        out.append(dict(system=sy, phase=phase, exponent_small_half=sl(lo), exponent_large_half=sl(hi), cases=n))
    return pd.DataFrame(out)


def predominant_x(d, candidates=('cells', 'batch', 'width', 'depth')):
    """the x column with the largest |Spearman| correlation with log(time) over every (case, system) point of the phase -> (column, ranking dict)"""
    r = {c: abs(float(d[c].rank().corr(np.log(d.ms).rank()))) for c in candidates if c in d and d[c].nunique() > 2}
    return max(r, key=r.get), r


def aggregate(d, xcol, max_bins=10):
    """per system: one point per x value (the median over the cases that share it); when there are more than `max_bins` distinct x values they are merged into log-spaced bins
    (x = geometric mean of the members, y = median time).  Band = interquartile range (min-max when a point pools fewer than 3 cases).  Returns system -> DataFrame(x, y, lo, hi, n)"""
    out = {}
    xs = np.sort(d[xcol].unique())
    if len(xs) > max_bins:
        edges = np.geomspace(xs.min(), xs.max() * (1 + 1e-9), max_bins + 1); key = np.digitize(d[xcol], edges[1:-1])
    else: key = d[xcol].values
    d = d.assign(_k=key)
    for sy, g in d.groupby('sys'):
        rows = []
        for k, h in g.groupby('_k'):
            q = h.ms.quantile([.25, .75]) if len(h) >= 3 else pd.Series({0.25: h.ms.min(), 0.75: h.ms.max()})
            rows.append(dict(x=float(np.exp(np.log(h[xcol]).mean())), y=float(h.ms.median()), lo=float(q.iloc[0]), hi=float(q.iloc[1]), n=len(h)))
        out[sy] = pd.DataFrame(rows).sort_values('x')
    return out


def overview(phases_data, a):
    """ONE figure: the predominant x against the median runtime, one panel per phase, one line per system (median over the cases sharing an x value, IQR band, n pooled cases printed under the axis)"""
    import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
    fig, axs = plt.subplots(1, len(phases_data), figsize=(7.2 * len(phases_data), 5.6), squeeze=False); info = []
    for ax, (ph, d) in zip(axs[0], phases_data):
        xcol, rank = predominant_x(d) if a.x == 'auto' else (a.x, {})
        agg = aggregate(d, xcol); systems = sorted(agg, key=lambda s: (s.startswith('logds'), s)); mk = {s: m for s, m in zip(systems, 'osD^vP*X')}
        allx = np.concatenate([g.x for g in agg.values()]); ally = np.concatenate([np.r_[g.lo, g.hi] for g in agg.values()])
        xs, wx = auto_scale(allx, a.xscale); ys, wy = auto_scale(ally, a.yscale)
        for i, sy in enumerate(systems):
            g = agg[sy]; ax.fill_between(g.x, g.lo, g.hi, color=f'C{i}', alpha=.12, lw=0); ax.plot(g.x, g.y, '-', marker=mk[sy], ms=4, color=f'C{i}', label=sy)
        n = agg[systems[0]]; style(ax, xs, ys, LABEL.get(xcol, xcol), f'{ph} time (ms), median over the cases', f'x: {xs} ({wx}); y: {ys} ({wy})')
        for x_, n_ in zip(n.x, n.n): ax.annotate(f'n={n_}', (x_, 0), xycoords=('data', 'axes fraction'), xytext=(0, 3), textcoords='offset points', ha='center', fontsize=6, color='0.4')
        ax.set_title(f'{ph}: predominant x = {xcol}' + (f' (|rho| {rank[xcol]:.2f}; ' + ', '.join(f'{k} {v:.2f}' for k, v in rank.items() if k != xcol) + ')' if rank else ''), fontsize=9); info.append((ph, xcol, rank, xs, ys))
    axs[0][0].legend(fontsize=7); fig.suptitle('Experiment 1 (jit_gated_mlp): runtime against the predominant size variable (median over the cases that share an x value; band = interquartile range)', fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, 0.95)); return fig, info


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('csv', nargs='+'); ap.add_argument('--manifest', required=True); ap.add_argument('--out', default='.'); ap.add_argument('--phase', action='append')
    ap.add_argument('--x', default='auto'); ap.add_argument('--xscale', default='auto', choices=['auto', 'linear', 'log']); ap.add_argument('--yscale', default='auto', choices=['auto', 'linear', 'log']); a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    phs = a.phase or ['fwd', 'fwd_bwd']; pd_ = []
    for ph in phs:
        d, cold = load(a.csv, a.manifest, ph)
        if not d.empty: pd_.append((ph, d))
        if d.empty: print(f'no {ph} rows'); continue
        fig, dec = figure(d, cold, ph, a)
        for ext in ('png', 'pdf'): fig.savefig(os.path.join(a.out, f'exp1_fig_{ph}.{ext}'), dpi=140, bbox_inches='tight')
        f = fits(d, ph); f.to_csv(os.path.join(a.out, f'exp1_fit_{ph}.csv'), index=False)
        print(f'\n== {ph}: scale decisions'); [print(f'  {n:18s} {s:6s} {w}') for n, s, w in dec]
        if len(f): print('  log-log exponent of time vs data size (1 = proportional; < 1: a fixed cost dominates, e.g. per-operation overhead)\n' + f.round(2).to_string(index=False))
        print('  ->', os.path.join(a.out, f'exp1_fig_{ph}.png'))
    if pd_:
        fig, info = overview(pd_, a)
        for ext in ('png', 'pdf'): fig.savefig(os.path.join(a.out, f'exp1_overview.{ext}'), dpi=140, bbox_inches='tight')
        print('\n== overview:', ' | '.join(f'{ph}: x={x} ({xs}/{ys})' for ph, x, _, xs, ys in info), '->', os.path.join(a.out, 'exp1_overview.png'))


if __name__ == '__main__': main()
