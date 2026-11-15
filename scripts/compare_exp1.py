#!/usr/bin/env python3
"""Experiment 1 (1a: the JIT pipeline without the einsum node): the comparison table C++ backends vs Python variants, the scalability sweeps, and the check against a reference run (our VM).
  compare_exp1.py NEW_all.csv [--ref data/results_3exp/all.csv] --out DIR [--suite jit_gated_mlp]
Writes DIR/exp1_report.md (+ exp1_scalability.png when matplotlib is installed) and prints the report.
  1. comparison: geometric-mean speed-up of every logds backend/engine against every PyTorch variant (>1: logds faster) and the % of points it wins, per phase, THIS run next to the REFERENCE run.
  2. machine factor: geometric mean of (time here / time in the reference) per system. A factor common to all systems is just a faster/slower machine; the speed-ups of 1. are what must agree.
  3. scalability: per sweep (batch, width, depth) the time of every system at every point, this run vs the reference (ratio), and the speed-up against PyTorch eager.
  4. compliance: do the conclusions agree?  (a) every speed-up of 1. within +-20% of the reference, (b) the winner at every point is the same system class (C++ or PyTorch), (c) the time grows with the sweep value in the same direction.
Times are the median over the repetitions of a (case, phase, system) row, as analyze_1a.py does."""
import sys, os, argparse, collections, statistics as st
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from bench_common import read_rows, system_of, parse_attrs, gm, md_table
ap = argparse.ArgumentParser(); ap.add_argument('new'); ap.add_argument('--ref', default=os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'data', 'results_3exp', 'all.csv'))
ap.add_argument('--out', default='.'); ap.add_argument('--suite', default='jit_gated_mlp'); a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)

def load(path):
    T = collections.defaultdict(list); attrs = {}
    for r in read_rows(path):
        if r['suite'] != a.suite: continue
        try: ms = float(r['median_ms'])
        except ValueError: continue
        if ms <= 0: continue
        s, v = system_of(r['impl'], r['variant'], r['engine']); T[(r['case'], r['phase'], s, v)].append(ms)
        raw = dict(kv.split('=', 1) for kv in r['attrs'].split(';') if '=' in kv); attrs[r['case']] = raw
    return {k: st.median(v) for k, v in T.items()}, attrs
N, attrs = load(a.new); R, rattrs = load(a.ref); attrs = {**rattrs, **attrs}
if not N: sys.exit(f'no {a.suite} rows in {a.new}')
COLD = ('cold_build', 'cold_first_fwd', 'cold_first_fwd_bwd'); phases = sorted({k[1] for k in N if k[1] not in COLD}); PY = sorted({k[3] for k in N if k[2] == 'PyTorch'}); LG = sorted({(k[2], k[3]) for k in N if k[2] != 'PyTorch'})
def speed(M, ph, s, v, pv):
    ra = [M[(c, p, 'PyTorch', pv)] / M[(c, p, s, v)] for (c, p, s2, v2) in M if p == ph and s2 == s and v2 == v and (c, p, 'PyTorch', pv) in M]
    return ra
common = {k[:2] for k in N if k[1] not in COLD} & {k[:2] for k in R if k[1] not in COLD}
bi = os.path.join(os.path.dirname(os.path.abspath(a.new)), 'build_info.txt')
build = [l.strip() for l in open(bi)] if os.path.exists(bi) else []
out = [f'# Experiment 1 (1a, suite {a.suite}): this run vs the reference run\n', f'this run: {a.new}; reference: {a.ref}; points: {len({k[0] for k in N})} cases x phases {phases}; {len(common)} (case, phase) points in common with the reference' + ('' if len(common) >= 0.9 * len({k[:2] for k in N if k[1] not in COLD}) else '  **(the case sets differ - a --quick run? - so the comparison with the reference is not meaningful)**') + '\n']
fmt = lambda ra: f'{gm(ra):.2f}x ({100 * sum(x > 1 for x in ra) / len(ra):.0f}%)' if ra else '-'
dev = []   # (what, ratio of speed-ups)
out.append('\nBuild of this run (compiler / flags / architecture change the absolute C++ times, so a mismatch in section 1 can come from the build, not from the code): ' + (' | '.join(l for l in build if l.startswith(('CMAKE_CXX_COMPILER:', 'CMAKE_CXX_FLAGS', 'LOGDS_MARCH', 'host', 'Intel', 'icx', 'g++', 'clang')))[:600] or 'no build_info.txt') + '\n')
out.append('\n## 1. C++ backends vs Python variants: geomean speed-up (% of points where logds is faster); this run | reference\n')
for ph in phases:
    out.append(f'\n### {ph}\n'); rows = []
    for s, v in LG:
        line = [v]
        for pv in PY:
            n, r = speed(N, ph, s, v, pv), speed(R, ph, s, v, pv); line.append(f'{fmt(n)} \\| {fmt(r)}')
            if n and r: dev.append((f'{ph} {v} vs {pv}', gm(n) / gm(r)))
        rows.append(line)
    out.append(md_table(['logds backend/engine'] + [f'vs {p}' for p in PY], rows))
out.append('\n## 2. Machine factor: geomean of time(this run) / time(reference), per system (1.00 = same speed; < 1 = this machine is faster)\n')
rows = []
for s, v in [('PyTorch', p) for p in PY] + LG:
    for ph in phases:
        ra = [N[k] / R[k] for k in N if k[1] == ph and k[2] == s and k[3] == v and k in R]
        if ra: rows.append([f'{s}/{v}', ph, f'{gm(ra):.2f}', len(ra)])
out.append(md_table(['system', 'phase', 'time ratio', 'points'], rows))
out.append('\n## 3. Scalability: the sweeps (time in ms; the speed-up is PyTorch eager / system)\n')
sweeps = collections.OrderedDict()
for c, at in sorted(attrs.items(), key=lambda kv: (kv[1].get('sweep', ''), float(kv[1].get(kv[1].get('sweep', ''), 0) or 0))): sweeps.setdefault(at.get('sweep', '?').split('+')[0], []).append(c)
SYS = [('PyTorch', 'eager'), ('PyTorch', 'script')] + [x for x in LG if x[1].endswith(('/baseline', '/ForeSum', '/ForeSum-cold'))]
curves = {}
for sw, cs in sweeps.items():
    for ph in phases:
        rows = []; cur = collections.defaultdict(list)
        for c in cs:
            x = float(attrs[c].get(sw, 0) or 0); line = [f'{sw}={x:g}']
            for s, v in SYS:
                n, r = N.get((c, ph, s, v)), R.get((c, ph, s, v))
                line.append(f'{n:.3g} / {r:.3g}' if n and r else (f'{n:.3g} / -' if n else '-')); 
                if n: cur[(s, v, 'this')].append((x, n))
                if r: cur[(s, v, 'ref')].append((x, r))
            e, bn = N.get((c, ph, 'PyTorch', 'eager')), min((N[(c, ph, s, v)] for s, v in LG if (c, ph, s, v) in N), default=None)
            line.append(f'{e / bn:.2f}x' if e and bn else '-'); rows.append(line)
        out.append(f'\n### sweep {sw}, {ph}: ms this run / reference; last column = PyTorch eager / the fastest logds system (this run)\n')
        out.append(md_table(['point'] + [f'{v}' for s, v in SYS] + ['speed-up'], rows)); curves[(sw, ph)] = cur
out.append('\n## 4. Compliance with the reference\n')
bad = [(w, r) for w, r in dev if not 0.8 <= r <= 1.25]
out.append(f'* speed-ups of section 1 within +-20-25% of the reference: {len(dev) - len(bad)}/{len(dev)}' + ('' if not bad else '; outside: ' + '; '.join(f'{w} (x{r:.2f})' for w, r in bad[:12])))
flip, tot = [], 0
for ph in phases:
    for c in {k[0] for k in N}:
        def cls(M):
            t = {(s, v): M[(c, ph, s, v)] for s, v in [('PyTorch', p) for p in PY] + LG if (c, ph, s, v) in M}
            return min(t, key=t.get)[0] if t else None
        a1, b1 = cls(N), cls(R)
        if a1 and b1: tot += 1; flip += [(c, ph, a1, b1)] if a1 != b1 else []
out.append(f'* same winning class (logds or PyTorch) at every point: {tot - len(flip)}/{tot}' + ('' if not flip else '; different: ' + ', '.join(f'{c} {p} (here {x}, ref {y})' for c, p, x, y in flip[:10])))
monot = []
for (sw, ph), cur in curves.items():
    for key, pts in cur.items():
        if key[2] != 'this': continue
        ref = cur.get((key[0], key[1], 'ref'))
        if ref and len(pts) == len(ref) and len(pts) > 2:
            up = lambda p: p[-1][1] > p[0][1]
            if up(pts) != up(ref): monot.append(f'{sw} {ph} {key[1]}')
out.append(f'* time grows with the sweep value in the same direction as in the reference: {"yes, everywhere" if not monot else "NOT for " + ", ".join(monot[:10])}')
# ---- 5. compilation / time to first result (cold rows; reference runs have none) ------------------------------------------------------------------------------------------------------
cold_sys = sorted({(k[2], k[3]) for k in N if k[1] in COLD})
if cold_sys:
    out.append('\n## 5. Compilation: time to the first result of a model (build the graph / trace / compile + first forward + first forward+backward; ms, one cold sample per process, median over repetitions; process start and library import are excluded for both sides)\n')
    cases_c = sorted({k[0] for k in N if k[1] in COLD}); tot = {}
    for sv in cold_sys:
        for c in cases_c:
            parts = [N.get((c, ph, *sv)) for ph in COLD]
            if all(x is not None for x in parts): tot[(c, sv)] = parts
    lg = [sv for sv in cold_sys if sv[0] != 'PyTorch']; pyv = [sv for sv in cold_sys if sv[0] == 'PyTorch']
    rows = []
    for sv in cold_sys:
        T_ = [sum(v) for (c, x), v in tot.items() if x == sv]
        if T_: rows.append([f'{sv[0]}/{sv[1]}', f'{gm(T_):.3g}', f'{gm([v[0] for (c, x), v in tot.items() if x == sv]):.3g}', f'{gm([v[1] for (c, x), v in tot.items() if x == sv]):.3g}', f'{gm([v[2] for (c, x), v in tot.items() if x == sv]):.3g}', len(T_)])
    out.append(md_table(['system', 'total (geomean)', 'build / trace', 'first forward', 'first fwd+bwd', 'cases'], rows))
    for l in lg:
        for q in pyv:
            ra = [sum(tot[(c, q)]) / sum(tot[(c, l)]) for c in cases_c if (c, q) in tot and (c, l) in tot]
            if ra: out.append(f'\n* {q[0]}/{q[1]} needs {gm(ra):.1f}x the time of {l[0]}/{l[1]} to the first result (geomean over {len(ra)} cases; min {min(ra):.1f}x, max {max(ra):.1f}x)')
    out.append('\nNote: logds "jit" builds the tape and decides the routes at the first forward; it generates no code (the kernels are precompiled), so this is the one-time cost of its decision path, not of a compiler. eager has no cold rows (nothing to build).')
open(os.path.join(a.out, 'exp1_report.md'), 'w').write('\n'.join(out) + '\n'); print('\n'.join(out))
try:
    import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
    keys = sorted(curves); fig, ax = plt.subplots(len(phases), len(sweeps), figsize=(5 * len(sweeps), 3.6 * len(phases)), squeeze=False)
    for j, sw in enumerate(sweeps):
        for i, ph in enumerate(phases):
            for (s, v, who), pts in curves[(sw, ph)].items():
                ax[i][j].plot(*zip(*pts), ('-' if who == 'this' else ':'), marker='o' if who == 'this' else None, ms=3, label=f'{v}' + ('' if who == 'this' else ' (ref)'))
            ax[i][j].set_xscale('log', base=2); ax[i][j].set_yscale('log'); ax[i][j].set_title(f'{ph}: {sw}'); ax[i][j].set_xlabel(sw); ax[i][j].set_ylabel('ms')
    ax[0][0].legend(fontsize=5); fig.tight_layout(); fig.savefig(os.path.join(a.out, 'exp1_scalability.png'), dpi=130); print('plot:', os.path.join(a.out, 'exp1_scalability.png'))
except ImportError: print('(matplotlib not installed: no plot)')
