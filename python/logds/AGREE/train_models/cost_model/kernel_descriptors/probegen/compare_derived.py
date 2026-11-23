#!/usr/bin/env python3
"""Regression gate: array footprints and random-start fractions DERIVED from the sources (spans.py: access patterns from tree-sitter + the C++ IndexSketch measured by probe_kernel_cost on its real index arrays + the machine's measured seq_w_* weights)
versus the HAND-FED ones of validate_costs.predict, on the 76 timed cases (DotRows, Csc, Axpy via L1Workspace).
usage: compare_derived.py <descriptors.json> <kernels dir> <machine.conf> <timings csv> [--probe <probe_kernel_cost binary>] [--verbose]
The machine.conf must carry the measured seq_w_<gap> weights (calibrate_window.py)."""
import csv, json, os, sys
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, HERE)
import numpy as np
import extract as X
from cost_terms import read_machine, terms
from probegen.callsites import extract_dir
from probegen.graph import Graph
from probegen.forward import forward
import subprocess
from probegen.spans import patterns, footprint, IndexSketch, SeqW, callee_ws

descf, kdir, machf, timf = sys.argv[1:5]; verbose = '--verbose' in sys.argv
probe = sys.argv[sys.argv.index('--probe') + 1] if '--probe' in sys.argv else '/tmp/cfg_new/probe_kernel_cost'
desc = json.load(open(descf)); m = read_machine(machf); roles = json.load(open(os.path.join(HERE, 'param_roles.json')))
g = Graph(desc, extract_dir(kdir)); nid = {v: k for k, v in g.name.items()}
nodes = {}
for sub, _, fs in os.walk(kdir):
    for f in fs:
        if f.endswith(('.cpp', '.hpp')):
            rel = os.path.relpath(os.path.join(sub, f), kdir); tree = X.PARSER.parse(X.preprocess(open(os.path.join(sub, f), encoding='utf-8', errors='replace').read()).encode())
            for fn in X.functions_in(tree.root_node): nodes.setdefault(f"{rel}::{X.txt(fn.child_by_field_name('declarator').child_by_field_name('declarator'))}", fn)
D = lambda k: g.node[nid[k]]
KEY = dict(dot='sddmm/sddmm_simd.cpp::DotRows', csc='tspmm/tspmm_simd.cpp::Csc', axpy='tspmm/tspmm_simd.cpp::Axpy', l1w='tspmm/tspmm_simd.cpp::L1Workspace')
PAT = {k: patterns(nodes[v], D(v)) for k, v in KEY.items() if v in nodes}
if verbose:
    for k, p in PAT.items(): print(k, {a: {x: y for x, y in v.items() if x != 'elem'} for a, v in p.items()})
NOSPLIT = '--no-split' in sys.argv; SW = SeqW(m); ROWCV = {}; FEAT = {}; BLOCKEQ = {}
BASEK = {'dot_rows': 'dot_rows', 'dot_rows_rand': 'dot_rows', 'csc': 'csc', 'csc_shuf': 'csc', 'axpy': 'axpy'}


def sketches(k, a):
    """the locality sketch of every index array, measured by the C++ probe on the REAL arrays it builds for this case (seeded recipe = the arrays of the timed runs)"""
    r = subprocess.run(['taskset', '-c', '1', probe, BASEK[k]] + [str(x) for x in a] + ['--sketch-only'], capture_output=True, text=True, check=True)
    for l in r.stderr.splitlines():
        if l.startswith('rowlen '): f = l.split(); ROWCV[(k, tuple(a))] = float(f[5]) / float(f[4]) if float(f[4]) > 0 else 0.0      # std / mean of the row lengths (sampled rows)
    for l in r.stderr.splitlines():
        if l.startswith('blockeq '): BLOCKEQ[(k, tuple(a))] = float(l.split()[3])
    return {l.split()[1]: IndexSketch.from_probe(l) for l in r.stderr.splitlines() if l.startswith('sketch ')}


FRAC = {'dot_rows': {'A': 0.0, 'B': 1.0}, 'dot_rows_rand': {'A': 1.0, 'B': 1.0}, 'csc': {'G': 1.0, 'val': 0.0, 'out': 0.0}, 'csc_shuf': {'G': 1.0, 'val': 1.0, 'out': 0.0}}


def hand(k, a, ws):
    if k.startswith('dot_rows'):
        nnz, n, rows = a[:3]; ab = dict(A=rows * n * 4, B=rows * n * 4, offA=nnz * 8, offB=nnz * 8, out=nnz * 4)
        return ab, FRAC[k], terms(D(KEY['dot']), roles, m, dict(nnz=nnz, contract=n), ws, random_frac=FRAC[k], array_bytes=ab)['pred_ns']
    if k.startswith('csc'):
        nrows, rn, N, grows = a[:4]; nnz = nrows * rn; ab = dict(G=grows * N * 4, val=nnz * 4, src=nnz * 4, grow=nnz * 4, optr=(nrows + 1) * 4, orow=nrows * 8, out=nrows * N * 4)
        return ab, FRAC[k], terms(D(KEY['csc']), roles, m, dict(rows=nrows, row_nnz=rn, N=N), ws, random_frac=FRAC[k], array_bytes=ab)['pred_ns']
    R, N, C = a; ab = dict(x=C * N * 4, y=C * N * 4)
    return ab, {}, terms(D(KEY['axpy']), roles, m, dict(N=N), ws, array_bytes=ab, scale=R, extra_gathers=dict(x=R, y=R))['pred_ns']


def feat(k, a, flops, ab, fr, pg, pats, touched):
    """per-case features of the residual layer: flops, footprint (span), bytes touched, share of random starts and of page-crossing starts over the INDEXED arrays, row-length skew (cv)"""
    ix = [p for p, v in pats.items() if v['kind'] != 'direct' and p in fr]
    FEAT[(k, tuple(a))] = dict(flops=flops, span=float(sum(ab.values())), touched=float(touched), random_jump_frac=float(np.mean([fr[p] for p in ix])) if ix else 0.0,
                              page_jump_frac=float(np.mean([pg[p] for p in ix])) if ix else 0.0, row_len_cv=ROWCV.get((k, tuple(a)), 0.0))


def derived(k, a, ws):
    if k.startswith('dot_rows'):
        nnz, n, rows = a[:3]; st = sketches(k, a)
        env = dict(nnz=nnz, contract=n); ab, fr, pg = footprint(D(KEY['dot']), roles, PAT['dot'], env, st, SW); T = terms(D(KEY['dot']), roles, m, env, ws, random_frac=fr, array_bytes=ab)
        feat(k, a, 2.0 * nnz * n, ab, fr, pg, PAT['dot'], T['touched_bytes']); return ab, fr, T['pred_ns']
    if k.startswith('csc'):
        nrows, rn, N, grows = a[:4]; nnz = nrows * rn; st = sketches(k, a)
        env = dict(rows=nrows, row_nnz=rn, N=N); ab, fr, pg = footprint(D(KEY['csc']), roles, PAT['csc'], env, st, SW); T = terms(D(KEY['csc']), roles, m, env, ws, random_frac=fr, array_bytes=ab)
        feat(k, a, 2.0 * nnz * N, ab, fr, pg, PAT['csc'], T['touched_bytes']); return ab, fr, T['pred_ns']
    R, N, C = a; st = sketches(k, a)
    env = dict(batch=1, row_nnz=R, N=N, rows=C); ab, fr, pg = footprint(D(KEY['l1w']), roles, PAT['l1w'], env, st, SW)
    ctx = forward(g, roles, None, nid[KEY['l1w']], {**env, 'lanes': m['lanes']}, array_bytes=ab, array_frac=fr)
    Ts = [terms(g.node[c], roles, m, x.env, ws, array_bytes=x.array_bytes, random_frac=x.array_frac, scale=x.scale, extra_gathers=x.gathers, array_ws=(None if NOSPLIT else callee_ws(g, nodes, c, x, roles, m['lanes'], SW))) for c, xs in ctx.items() for x in xs]; tot = sum(T['pred_ns'] for T in Ts)
    feat(k, a, 2.0 * R * N, ab, fr, pg, PAT['l1w'], sum(T['touched_bytes'] for T in Ts))
    return {p: v for c, xs in ctx.items() for x in xs for p, v in x.array_bytes.items()}, {p: v for c, xs in ctx.items() for x in xs for p, v in x.array_frac.items()}, tot


import reprofile as _rp; _rp.warn_if_foreign(timf)
rows = list(csv.DictReader(open(timf))); res = {}
for r in rows:
    k = r['kernel']; a = [int(x) for x in r['params'].split()]; ws = float(r['ws_bytes']); y = float(r['measured_ns'])
    import cost_terms as _ct; _ct.CASE[:] = ['hand', k, r['params']]; ha, hf, hp = hand(k, a, ws); _ct.CASE[:] = ['derived', k, r['params']]; da, df, dp = derived(k, a, ws)
    res.setdefault(k, []).append((y, hp, dp, ha, da, hf, df))
    if _ct.REC is not None: _ct.REC.append(dict(final=dp, y=y, case=['final', k, r['params']]))
    if '--cases' in sys.argv and k in ('dot_rows_rand', 'dot_rows'): print(f'{k:14s} {r["params"]:22s} ws {ws:11.0f} meas {y:9.0f} hand {hp:9.0f} ({100*(hp/y-1):+5.0f}%)  derived {dp:9.0f} ({100*(dp/y-1):+5.0f}%)  fracB hand {hf.get("B", 0):.2f} derived {df.get("B", 0):.2f}  fracA hand {hf.get("A", 0):.2f} derived {df.get("A", 0):.2f}')
    if verbose and len(res[k]) == 1: print(k, a, '\n  hand   ', ha, hf, '\n  derived', {p: int(v) for p, v in da.items()}, {p: round(v, 2) for p, v in df.items()})
if '--emit' in sys.argv:
    out = sys.argv[sys.argv.index('--emit') + 1]
    with open(out, 'w', newline='') as f:
        cols = ['kernel', 'params', 'ws_bytes', 'measured_ns', 'hand_pred_ns', 'pred_ns', 'flops', 'span', 'touched', 'random_jump_frac', 'page_jump_frac', 'row_len_cv']; w = csv.writer(f); w.writerow(cols)
        for k, v in res.items():
            kk = [r for r in rows if r['kernel'] == k]
            for r, x in zip(kk, v): ft = FEAT[(k, tuple(int(q) for q in r['params'].split()))]; w.writerow([k, r['params'], r['ws_bytes'], r['measured_ns'], f'{x[1]:.6g}', f'{x[2]:.6g}'] + [f'{ft[c]:.8g}' for c in cols[6:]])
print(f'{"kernel":14s} {"n":>3s}  {"hand med/max |err|":>20s}  {"derived med/max |err|":>22s}  {"derived/hand pred":>18s}  {"span derived/hand (med)":>24s}')
allh, alld = [], []
for k, v in res.items():
    y = np.array([x[0] for x in v]); h = np.array([x[1] for x in v]); d = np.array([x[2] for x in v]); eh, ed = abs(h / y - 1), abs(d / y - 1); allh += list(eh); alld += list(ed)
    sr = [da[p] / ha[p] for x in v for da, ha in ((x[4], x[3]),) for p in ha if p in da and ha[p] > 0]
    print(f'{k:14s} {len(y):3d}  {100*np.median(eh):7.1f}% /{100*eh.max():6.1f}%  {100*np.median(ed):9.1f}% /{100*ed.max():6.1f}%  {np.min(d/h):.3f}..{np.max(d/h):.3f}  {np.median(sr) if sr else float("nan"):24.3f}')
print(f'{"ALL":14s} {len(allh):3d}  {100*np.median(allh):7.1f}% /{100*max(allh):6.1f}%  {100*np.median(alld):9.1f}% /{100*max(alld):6.1f}%')
