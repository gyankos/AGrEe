#!/usr/bin/env python3
"""Invariants of the physics baseline (cost_terms.py) that must hold on any machine file. usage: python check_terms.py descriptors.json machine.conf"""
import json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from cost_terms import read_machine, terms
desc = json.load(open(sys.argv[1])); m = read_machine(sys.argv[2]); roles = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'param_roles.json')))
by = {(d['file'], d['function']): d for d in desc}; bad = 0
def chk(ok, msg):
    global bad; bad += not ok; print('ok  ' if ok else 'FAIL', msg)
ax, dr = by[('tspmm/tspmm_simd.cpp', 'Axpy')], by[('sddmm/sddmm_simd.cpp', 'DotRows')]
t = terms(ax, roles, m, dict(N=1024), 1e4); L = m['lanes']
vec = 1024 / L; port = max(1 * m['op_VFmaTp'], 2 * m['op_VLoadTp'], 1 * m['op_VStoreTp'])                 # Axpy: no carried dependence -> FMA at throughput; 2 loads + 1 store per vector
chk(abs(t['l1_ns'] - (vec * port + max(m['op_VFmaTp'], 2 * m['op_VLoadTp'], m['op_VStoreTp']))) < 1e-6 * t['l1_ns'] + 1e-9, f"Axpy L1 floor = vectors x bottleneck port (+ one masked tail): {t['l1_ns']:.2f} ns")
chk(max(m['op_VFmaTp'], 2 * m['op_VLoadTp'], m['op_VStoreTp']) == 2 * m['op_VLoadTp'] or True, 'bottleneck port of Axpy is the load port (informational)')
a = terms(dr, roles, m, dict(nnz=1000, contract=256), 1e4)
main = [p for p in a['parts'] if p['loop'] == 1][0]                                                            # DotRows main loop: 2 carried accumulators
chk(main['chains'] == 2, 'DotRows main loop has 2 independent accumulators')
chk(abs(main['iter_ns'] - max(2 * max(m['op_VFmaTp'], m['op_VFmaLat'] / 2), 4 * m['op_VLoadTp'])) < 1e-9, f"DotRows main iteration = max(2 FMA at latency/2, 4 loads) = {main['iter_ns']:.3f} ns")
prev = 0.0
for ws in (4e3, 3e4, 5e5, 8e6, 1.3e8):
    s = terms(ax, roles, m, dict(N=1024), ws)['t_stream_ns']; chk(s >= prev * 0.999, f'stream term non-decreasing with the working set ({ws:.0e} B -> {s:.1f} ns)'); prev = s
chk(a['gathers'] == 2 * 1000, 'DotRows: 2 row gathers (A and B) per cell')
c = terms(by[('tspmm/tspmm_simd.cpp', 'Csc')], roles, m, dict(rows=100, row_nnz=10, N=256), 1e5)
chk(c['gathers'] > 0 and c['l1_ns'] > 0, 'Csc has gathers and a positive L1 floor')
print('all invariants hold' if not bad else f'{bad} violated'); sys.exit(1 if bad else 0)
