#!/usr/bin/env python3
"""1a - preliminary JIT experiment over the pipeline WITHOUT the einsum node (the original first experiment: suite jit_gated_mlp, 18 sweep points x {fwd, fwd_bwd}).
  analyze_1a.py all.csv [all2.csv ...] --out DIR
Every C++ backend of logds::ForeSum (std, numcpp, ... whatever is in the CSV) and every PyTorch variant (eager, script, ...).
Timing = the whole pipeline (forward, or forward+backward), WITHOUT operand loading (the runners time the pipeline only), in milliseconds.
Output: DIR/1a_instances.csv  one row per (case, phase, system, backend_or_variant): system | backend_or_variant | case | phase | time_ms | dim1..3 (name, value, rho) | speedup vs PyTorch eager
        DIR/1a_dims.csv       the 3 operand dimensions most correlated with the running time (major + 2 minor), per phase
        DIR/1a_summary.md     geomean speed-up of every logds backend/engine against every PyTorch variant, wins in %"""
import sys, os, argparse, collections, statistics as st
sys.path.insert(0, os.path.dirname(__file__))
from bench_common import *
ap = argparse.ArgumentParser(); ap.add_argument('csv', nargs='+'); ap.add_argument('--out', default='.'); ap.add_argument('--suite', default='jit_gated_mlp'); a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)
T = collections.defaultdict(list); attrs = {}
for r in read_rows(*a.csv):
    if r['suite'] != a.suite: continue
    try: ms = float(r['median_ms'])
    except ValueError: continue
    if ms <= 0 or r['phase'].startswith('cold_'): continue
    T[(r['case'], r['phase'], *system_of(r['impl'], r['variant'], r['engine']))].append(ms); attrs[r['case']] = parse_attrs(r['attrs'])
ms = {k: st.median(v) for k, v in T.items()}
cases = sorted({(k[0], k[1]) for k in ms})
# reference time per (case, phase) for dimension ranking and the speed-up column: PyTorch eager
ref = {(c, p): ms.get((c, p, 'PyTorch', 'eager')) for c, p in cases}
rows = []
dimsout = []
for ph in sorted({p for _, p in cases}):
    inst = [{'dims': attrs[c], 'ref_ms': ref[(c, p)]} for c, p in cases if p == ph and ref[(c, p)]]
    td = top_dims(inst, 'ref_ms'); dimsout.append((ph, td))
    for rank_i, (n, rho) in enumerate(td): pass
for (c, p, sysn, var), t in sorted(ms.items()):
    td = dict(dimsout).get(p, [])
    row = dict(system=sysn, backend_or_variant=var, case=c, phase=p, time_ms=t, speedup_vs_pytorch_eager=(ref[(c, p)] / t if ref.get((c, p)) else float('nan')))
    for i, (n, rho) in enumerate(td, 1): row[f'dim{i}'] = n; row[f'dim{i}_value'] = attrs[c].get(n); row[f'dim{i}_rho'] = rho
    rows.append(row)
cols = ['system', 'backend_or_variant', 'case', 'phase', 'time_ms'] + [f'dim{i}{s}' for i in (1, 2, 3) for s in ('', '_value', '_rho')] + ['speedup_vs_pytorch_eager']
write_csv(os.path.join(a.out, '1a_instances.csv'), rows, cols)
with open(os.path.join(a.out, '1a_dims.csv'), 'w') as f:
    f.write('phase,rank,dimension,spearman_rho_vs_log_time\n')
    for ph, td in dimsout:
        for i, (n, rho) in enumerate(td, 1): f.write(f'{ph},{"major" if i == 1 else "minor"+str(i-1)},{n},{rho:.3f}\n')
# summary: geomean speed-up (PyTorch variant time / logds time) and % faster
logds = sorted({(k[2], k[3]) for k in ms if k[2] != 'PyTorch'}); pys = sorted({k[3] for k in ms if k[2] == 'PyTorch'})
out = ['# 1a - JIT pipeline without the einsum node (time = whole pipeline, ms, no operand loading)\n']
for ph in sorted({p for _, p in cases}):
    out.append(f'\n## {ph}: geomean speed-up of logds (backend/engine) vs PyTorch variant (>1: logds faster) | logds faster in % of the points\n')
    hdr = ['logds backend/engine'] + [f'vs {v}' for v in pys]; rr = []
    for s, v in sorted({(k[2], k[3]) for k in ms if k[2] != 'PyTorch'}):
        line = [v]
        for pv in pys:
            ra = [ms[(c, ph, 'PyTorch', pv)] / ms[(c, ph, s, v)] for c, p in cases if p == ph and (c, ph, 'PyTorch', pv) in ms and (c, ph, s, v) in ms]
            line.append(f'{gm(ra):.2f}x ({100 * sum(x > 1 for x in ra) / len(ra):.0f}%)' if ra else '-')
        rr.append(line)
    out.append(md_table(hdr, rr))
    out.append('\nMost correlated operand dimensions (|Spearman| vs log time of PyTorch eager): ' + ', '.join(f'{n} ({rho:+.2f})' for n, rho in dict(dimsout).get(ph, [])))
open(os.path.join(a.out, '1a_summary.md'), 'w').write('\n'.join(out) + '\n'); print('\n'.join(out))
