#!/usr/bin/env python3
"""Regression gate: array footprints and random-start fractions DERIVED from the sources (spans.py: access patterns from tree-sitter + IndexSketch on the index arrays, generated with the probe's own recipe)
versus the HAND-FED ones of validate_costs.predict, on the 76 timed cases (DotRows, Csc, Axpy via L1Workspace).
usage: compare_derived.py <descriptors.json> <kernels dir> <machine.conf> <timings csv> [--window B] [--verbose]"""
import csv, json, os, sys
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, HERE)
import numpy as np
import extract as X
from cost_terms import read_machine, terms
from probegen.callsites import extract_dir
from probegen.graph import Graph
from probegen.forward import forward
from probegen.spans import patterns, footprint, IndexSketch

descf, kdir, machf, timf = sys.argv[1:5]; verbose = '--verbose' in sys.argv
window = int(sys.argv[sys.argv.index('--window') + 1]) if '--window' in sys.argv else None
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
rng = np.random.default_rng(7)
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


def derived(k, a, ws):
    if k.startswith('dot_rows'):
        nnz, n, rows = a[:3]; arand = len(a) > 3 and a[3] == 1; e = np.arange(nnz)
        st = dict(offA=IndexSketch((rng.integers(0, rows, nnz) if arand else e % rows) * n), offB=IndexSketch(rng.integers(0, rows, nnz) * n))
        env = dict(nnz=nnz, contract=n); ab, fr = footprint(D(KEY['dot']), roles, PAT['dot'], env, st, window)
        return ab, fr, terms(D(KEY['dot']), roles, m, env, ws, random_frac=fr, array_bytes=ab)['pred_ns']
    if k.startswith('csc'):
        nrows, rn, N, grows = a[:4]; nnz = nrows * rn; shuf = len(a) > 4 and a[4] == 1; src = rng.permutation(nnz) if shuf else np.arange(nnz)
        st = dict(grow=IndexSketch(rng.integers(0, grows, nnz)), src=IndexSketch(src), orow=IndexSketch(np.arange(nrows)))
        env = dict(rows=nrows, row_nnz=rn, N=N); ab, fr = footprint(D(KEY['csc']), roles, PAT['csc'], env, st, window)
        return ab, fr, terms(D(KEY['csc']), roles, m, env, ws, random_frac=fr, array_bytes=ab)['pred_ns']
    R, N, C = a; st = dict(grow=IndexSketch(rng.integers(0, C, R)), ccol=IndexSketch(rng.integers(0, C, R)))
    env = dict(batch=1, row_nnz=R, N=N, rows=C); ab, fr = footprint(D(KEY['l1w']), roles, PAT['l1w'], env, st, window)
    ctx = forward(g, roles, None, nid[KEY['l1w']], {**env, 'lanes': m['lanes']}, array_bytes=ab, array_frac=fr)
    tot = sum(terms(g.node[c], roles, m, x.env, ws, array_bytes=x.array_bytes, random_frac=x.array_frac, scale=x.scale, extra_gathers=x.gathers)['pred_ns'] for c, xs in ctx.items() for x in xs)
    return {p: v for c, xs in ctx.items() for x in xs for p, v in x.array_bytes.items()}, {p: v for c, xs in ctx.items() for x in xs for p, v in x.array_frac.items()}, tot


rows = list(csv.DictReader(open(timf))); res = {}
for r in rows:
    k = r['kernel']; a = [int(x) for x in r['params'].split()]; ws = float(r['ws_bytes']); y = float(r['measured_ns'])
    ha, hf, hp = hand(k, a, ws); da, df, dp = derived(k, a, ws); res.setdefault(k, []).append((y, hp, dp, ha, da, hf, df))
    if verbose and len(res[k]) == 1: print(k, a, '\n  hand   ', ha, hf, '\n  derived', {p: int(v) for p, v in da.items()}, {p: round(v, 2) for p, v in df.items()})
print(f'{"kernel":14s} {"n":>3s}  {"hand med/max |err|":>20s}  {"derived med/max |err|":>22s}  {"derived/hand pred":>18s}  {"span derived/hand (med)":>24s}')
allh, alld = [], []
for k, v in res.items():
    y = np.array([x[0] for x in v]); h = np.array([x[1] for x in v]); d = np.array([x[2] for x in v]); eh, ed = abs(h / y - 1), abs(d / y - 1); allh += list(eh); alld += list(ed)
    sr = [da[p] / ha[p] for x in v for da, ha in ((x[4], x[3]),) for p in ha if p in da and ha[p] > 0]
    print(f'{k:14s} {len(y):3d}  {100*np.median(eh):7.1f}% /{100*eh.max():6.1f}%  {100*np.median(ed):9.1f}% /{100*ed.max():6.1f}%  {np.min(d/h):.3f}..{np.max(d/h):.3f}  {np.median(sr) if sr else float("nan"):24.3f}')
print(f'{"ALL":14s} {len(allh):3d}  {100*np.median(allh):7.1f}% /{100*max(allh):6.1f}%  {100*np.median(alld):9.1f}% /{100*max(alld):6.1f}%')
