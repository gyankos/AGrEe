#!/usr/bin/env python3
"""Generated probes vs the hand-written ones, on the 76 timed cases. The old validator (validate_costs.py predict) feeds each case's context by hand (e.g. for `axpy`: Axpy priced with scale=R and extra_gathers=dict(x=R, y=R), array sizes x=y=C*N*4).
Here the same cases are run through the call graph: the ROOT kernel (L1Workspace for axpy) gets only its own shapes; the Axpy context (N, calls, random starts, array sizes) is derived by the forward pass.
usage: compare_old.py <descriptors.json> <kernels dir> <machine.conf> <timings csv> [--verbose]"""
import csv, json, os, sys
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, HERE)
import numpy as np
from cost_terms import read_machine, terms
from probegen.callsites import extract_dir
from probegen.graph import Graph
from probegen.forward import forward, Sketch

descf, kdir, machf, timf = sys.argv[1:5]
desc = json.load(open(descf)); m = read_machine(machf); roles = json.load(open(os.path.join(HERE, 'param_roles.json')))
g = Graph(desc, extract_dir(kdir))
nid = {v: k for k, v in g.name.items()}
rows = list(csv.DictReader(open(timf)))


def old_axpy(a, ws):
    R, N, C = a; return terms(g.node[nid['tspmm/tspmm_simd.cpp::Axpy']], roles, m, dict(N=N), ws, array_bytes=dict(x=C * N * 4, y=C * N * 4), scale=R, extra_gathers=dict(x=R, y=R))['pred_ns']


def new_axpy(a, ws, own_on=False):
    R, N, C = a; root = nid['tspmm/tspmm_simd.cpp::L1Workspace']
    # root shapes only: one batch of R entries into a C-row workspace; G and W are C x N float arrays (the same data facts the old case encodes)
    ctx = forward(g, roles, None, root, dict(batch=1, row_nnz=R, N=N, rows=C, lanes=m['lanes']), array_bytes=dict(G=C * N * 4, W=C * N * 4))
    own = terms(g.node[root], roles, m, dict(batch=1, row_nnz=R, N=N, rows=C), ws, array_bytes=dict(G=C * N * 4, W=C * N * 4))['pred_ns'] if own_on else 0.0
    tot = own
    for callee, cs in ctx.items():
        for c in cs: tot += terms(g.node[callee], roles, m, c.env, ws, array_bytes=c.array_bytes, scale=c.scale, extra_gathers=c.gathers)['pred_ns']
    return tot, ctx


meas, olds, news, full = [], [], [], []
for r in rows:
    if r['kernel'] != 'axpy': continue
    a = [int(x) for x in r['params'].split()]; ws = float(r['ws_bytes']); y = float(r['measured_ns'])
    o = old_axpy(a, ws); n, ctx = new_axpy(a, ws); n2, _ = new_axpy(a, ws, True); meas.append(y); olds.append(o); news.append(n); full.append(n2)
    if '--verbose' in sys.argv: print(r['params'], f'meas {y:10.0f}  old {o:10.0f}  new {n:10.0f}', {g.name[k]: [(c.env, c.scale, c.gathers, c.array_bytes) for c in v] for k, v in ctx.items()} if len(meas) == 1 else '')
y, o, n, f = map(np.array, (meas, olds, news, full))
print(f'axpy cases: {len(y)}')
print(f'old hand-fed context  median |err| {100*np.median(abs(o/y-1)):.1f}%  max {100*max(abs(o/y-1)):.1f}%')
print(f'derived by call graph median |err| {100*np.median(abs(n/y-1)):.1f}%  max {100*max(abs(n/y-1)):.1f}%')
print(f'  + root kernel own cost (memset/memcpy/loop; the timing includes them) median |err| {100*np.median(abs(f/y-1)):.1f}%  max {100*max(abs(f/y-1)):.1f}%  (pred/meas median {np.median(f/y):.2f})')
print(f'derived context == hand-fed context: new/old ratio {np.min(n/o):.4f}..{np.max(n/o):.4f}')
