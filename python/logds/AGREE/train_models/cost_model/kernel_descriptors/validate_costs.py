#!/usr/bin/env python3
"""Times kernels (probe_kernel_cost: one process per case, pinned) and scores the ZERO-FIT physics model (cost_terms.py): no weight is fitted to these timings.
usage: python validate_costs.py <probe_kernel_cost binary> <descriptors.json> <machine.conf> <out.csv> [core]
       python validate_costs.py --from-csv <timings.csv> <descriptors.json> <machine.conf> <out.csv>       re-score saved timings (columns kernel, params, ws_bytes, measured_ns)
Prints median / max relative error per kernel and per memory level, plus ablations: expected vs exact remainder-loop trips, 4 KiB vs 2 MiB page latency curve, and "no per-array footprints" (every array as large as the whole working set)."""
import csv, json, os, subprocess, sys
import os as _os, sys as _sys; _sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__))); import timing_core as tc
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import clockref
import numpy as np
from cost_terms import read_machine, terms

HERE = os.path.dirname(os.path.abspath(__file__))
if sys.argv[1] == '--from-csv': mode, timings, descf, machf, outf = 'csv', *sys.argv[2:6]; exe = None; core = tc.cpu()
else: mode, exe, descf, machf, outf = 'run', *sys.argv[1:5]; core = tc.cpu(sys.argv[5] if len(sys.argv) > 5 else None)
desc = json.load(open(descf)); m = read_machine(machf); roles = json.load(open(os.path.join(HERE, 'param_roles.json')))
by = {(d['file'], d['function']): d for d in desc}
WS = [32 << 10, 512 << 10, 8 << 20, 128 << 20]          # working-set targets: L1 / L2 / inside the L3 window / DRAM
BASE = {'dot_rows': 'dot_rows', 'dot_rows_rand': 'dot_rows', 'csc': 'csc', 'csc_shuf': 'csc', 'axpy': 'axpy'}
# fraction of each array's gathers that are random starts, from HOW THE DATA WERE GENERATED (a data property: in a pipeline it is measured from the index array's sortedness)
FRAC = {'dot_rows': {'A': 0.0, 'B': 1.0}, 'dot_rows_rand': {'A': 1.0, 'B': 1.0}, 'csc': {'G': 1.0, 'val': 0.0, 'out': 0.0}, 'csc_shuf': {'G': 1.0, 'val': 1.0, 'out': 0.0}}


def cases():
    out = []
    for n in (16, 64, 256, 1024):
        for ws in WS: out.append(('dot_rows', [20000, n, max(8, ws // (2 * n * 4))]))
    for n in (16, 64):
        for ws in WS: out.append(('dot_rows_rand', [20000, n, max(8, ws // (2 * n * 4)), 1]))
    for N in (64, 256, 1024):
        for rn in (4, 32):
            for ws in WS: out.append(('csc', [2000, rn, N, max(8, ws // (N * 4))]))
    for N in (64, 256):
        for rn in (4, 32):
            for ws in WS: out.append(('csc_shuf', [2000, rn, N, max(8, ws // (N * 4)), 1]))
    for N in (64, 256, 1024, 4096):
        for ws in (16 << 10, 256 << 10, 4 << 20): out.append(('axpy', [65536, N, max(4, ws // (2 * N * 4))]))
    return out


def predict(k, a, ws, **kw):
    b = BASE[k]
    if b == 'dot_rows':
        nnz, n, rows = a[:3]; ab = dict(A=rows * n * 4, B=rows * n * 4, offA=nnz * 8, offB=nnz * 8, out=nnz * 4)
        return terms(by[('sddmm/sddmm_simd.cpp', 'DotRows')], roles, m, dict(nnz=nnz, contract=n), ws, random_frac=FRAC[k], array_bytes=None if kw.get('flat') else ab, **{x: y for x, y in kw.items() if x != 'flat'})
    if b == 'csc':
        nrows, rn, N, grows = a[:4]; nnz = nrows * rn; ab = dict(G=grows * N * 4, val=nnz * 4, src=nnz * 4, grow=nnz * 4, optr=(nrows + 1) * 4, orow=nrows * 8, out=nrows * N * 4)
        return terms(by[('tspmm/tspmm_simd.cpp', 'Csc')], roles, m, dict(rows=nrows, row_nnz=rn, N=N), ws, random_frac=FRAC[k], array_bytes=None if kw.get('flat') else ab, **{x: y for x, y in kw.items() if x != 'flat'})
    R, N, C = a   # l1_workspace: R entries, each one Axpy of length N on a random G row and a random W row (Axpy is a call: not inlined by the extractor) -> scale = R calls, R random row starts per array
    ab = dict(x=C * N * 4, y=C * N * 4)
    return terms(by[('tspmm/tspmm_simd.cpp', 'Axpy')], roles, m, dict(N=N), ws, array_bytes=None if kw.get('flat') else ab, scale=R, extra_gathers=dict(x=R, y=R), **{x: y for x, y in kw.items() if x != 'flat'})


rows = []
if mode == 'run':
    import reprofile; reprofile.ensure_profile(exe, core); MACH = reprofile.machine_id(exe, core)
    for k, a in cases():
        fs = []      # PROBE_REPS separate processes (default 3), median: the page placement of a fresh process moves a case by up to +-20-35%; each is bracketed by the clock reference and, for cache-resident cases, rescaled to the profile's clock state (clockref.py)
        for _ in range(int(os.environ.get('PROBE_REPS', '3'))):
            c0 = clockref.clock(exe, core); r = subprocess.run([*tc.prefix(core), exe, BASE[k]] + [str(x) for x in a], capture_output=True, text=True); c1 = clockref.clock(exe, core)
            if r.returncode: print('FAILED', k, a, r.stderr.strip()); break
            fs.append((r.stdout.strip().split(','), 0.5 * (c0 + c1), clockref.stable(c0, c1)))
        else:
            good = [x for x in fs if x[2]] or fs; sc = sorted((float(f[-3]) * clockref.scale(m, c, float(f[-1])), float(f[-3]), c, float(f[-1])) for f, c, _ in good); nsn, raw, c, wsb = sc[len(sc) // 2]
            rows.append(dict(kernel=k, params=' '.join(map(str, a)), ws_bytes=wsb, measured_ns=nsn, raw_ns=raw, clock_ref=c, machine=MACH))
else:
    rows = [dict(kernel=r['kernel'], params=r['params'], ws_bytes=float(r['ws_bytes']), measured_ns=float(r['measured_ns'])) for r in csv.DictReader(open(timings))]
K = np.array([r['kernel'] for r in rows]); y = np.array([r['measured_ns'] for r in rows]); ws = np.array([r['ws_bytes'] for r in rows])


def run(**kw): return [predict(r['kernel'], [int(x) for x in r['params'].split()], r['ws_bytes'], **kw) for r in rows]


def report(name, P):
    z = np.array([p['pred_ns'] for p in P]); e = np.abs(z / y - 1)
    per = '  '.join(f"{k} {100 * np.median(e[K == k]):.0f}%" for k in ('dot_rows', 'dot_rows_rand', 'csc', 'csc_shuf', 'axpy'))
    print(f'{name:44s} median {100 * np.median(e):4.0f}%  max {100 * e.max():5.0f}%  pred/meas {np.min(z / y):.2f}..{np.max(z / y):.2f} | {per}')
    return z


print(f'{len(rows)} timed cases.   Zero-fit model (p = 2, no fitted weight):')
P = run(); z = report('exact trips, 4 KiB-page curve, per-array W', P)
print('ablations (one change each):')
report('  expected (not exact) remainder trips', run(exact=False)); report('  2 MiB-page latency curve', run(pages='2m')); report('  every array as large as the working set', run(flat=True)); report('  per-array bandwidth', run(bw_mode='per_array')); report('  latency at the array span (TLB reach)', run(lat_span=True)); report('  per-array bandwidth + span latency', run(bw_mode='per_array', lat_span=True))
print('by memory level:')
for lo, hi, name in ((0, 64e3, 'L1 (<=64K)'), (64e3, 3e6, 'L2'), (3e6, 6e7, 'L3 window'), (6e7, 1e12, 'DRAM')):
    mk = (ws > lo) & (ws <= hi); e = np.abs(z[mk] / y[mk] - 1); print(f'  {name:12s} n={mk.sum():2d} median {100 * np.median(e):3.0f}%  max {100 * e.max():4.0f}%  median pred/meas {np.median(z[mk] / y[mk]):.2f}')
with open(outf, 'w', newline='') as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0]) + ['pred_ns', 'l1_ns', 't_mem_ns', 't_seq_ns', 't_row_ns']); w.writeheader()
    for r, p in zip(rows, P): w.writerow({**r, **{k: p[k] for k in ('pred_ns', 'l1_ns', 't_mem_ns', 't_seq_ns', 't_row_ns')}})
