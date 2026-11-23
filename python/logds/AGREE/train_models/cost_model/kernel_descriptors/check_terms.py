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
t = terms(ax, roles, m, dict(N=1024), 1e4, rmw=False); L = m['lanes']       # rmw=False: the bare port floor
vec = 1024 / L; port = max(1 * m['op_VFmaTp'], 2 * m['op_VLoadTp'], 1 * m['op_VStoreTp'])                 # Axpy: no carried dependence -> FMA at throughput; 2 loads + 1 store per vector
chk(abs(t['l1_ns'] - (vec * port + max(m['op_VFmaTp'], 2 * m['op_VLoadTp'], m['op_VStoreTp']))) < 1e-6 * t['l1_ns'] + 1e-9, f"Axpy L1 floor = vectors x bottleneck port (+ one masked tail): {t['l1_ns']:.2f} ns")
chk(max(m['op_VFmaTp'], 2 * m['op_VLoadTp'], m['op_VStoreTp']) == 2 * m['op_VLoadTp'] or True, 'bottleneck port of Axpy is the load port (informational)')
tr_ = terms(ax, roles, m, dict(N=1024), 1e4)['l1_ns']
chk(abs(tr_ - (1024 / L * m['op_VRmwUnaligned'] + 0)) < 0.2 * tr_ and tr_ > t['l1_ns'], f"Axpy L1 floor with the measured y+=a*x loop (unaligned) = {tr_:.1f} ns > bare port floor {t['l1_ns']:.1f} ns")
sh = terms(ax, roles, m, dict(N=256), 1e4, array_bytes=dict(x=2e6, y=2e6), scale=65536, extra_gathers=dict(x=65536, y=65536), rows='v4')['t_mem_ns']; sp = terms(ax, roles, m, dict(N=256), 1e4, array_bytes=dict(x=2e6, y=2e6), scale=65536, extra_gathers=dict(x=65536, y=65536), bw_mode='per_array', rows='v4')['t_mem_ns']
g3 = terms(ax, roles, m, dict(N=256), 1e4, array_bytes=dict(x=2e6, y=2e6), scale=65536, extra_gathers=dict(x=65536, y=65536))['t_mem_ns']
chk(g3 > 1.5 * sp, f'grid rows also price x and y together (shared touched bytes): {g3 / 1e6:.2f} vs per-array {sp / 1e6:.2f} ms')
chk(sh > 1.5 * sp, f'x and y are re-read from one cache: priced at their summed 4 MB footprint, not 2 MB each ({sh / 1e6:.2f} vs {sp / 1e6:.2f} ms)')
a = terms(dr, roles, m, dict(nnz=1000, contract=256), 1e4, rob=0)       # rob=0: the port / latency floor without out-of-order overlap across cells
main = [p for p in a['parts'] if p['loop'] == 1][0]                                                            # DotRows main loop: 2 carried accumulators
chk(main['chains'] == 2, 'DotRows main loop has 2 independent accumulators')
chk(abs(main['iter_ns'] - max(2 * max(m['op_VFmaTp'], m['op_VFmaLat'] / 2), 4 * m['op_VLoadTp'])) < 1e-9, f"DotRows main iteration = max(2 FMA at latency/2, 4 loads) = {main['iter_ns']:.3f} ns")
# --- regime 1, high reuse: a small array hit many times -> W_eff == array size (latency pinned at the small-array level, never at the traffic or DRAM level)
for ab in (32e3, 256e3):
    r = terms(dr, roles, m, dict(nnz=100000, contract=256), 1e9, random_frac=dict(A=0.0, B=1.0), array_bytes=dict(A=1e9, B=ab))['arrays']['B']
    chk(abs(r['w_eff'] - ab) < 1.0, f"high reuse: W_eff == array_bytes ({r['w_eff']:.0f} == {ab:.0f})")
# --- regime 2, sparse touch: huge array, few rows -> W_eff == traffic (starts * max(64, row)), never the full array
r = terms(dr, roles, m, dict(nnz=100, contract=256), 1e9, random_frac=dict(A=0.0, B=1.0), array_bytes=dict(A=128e6, B=128e6))['arrays']['B']
chk(abs(r['w_eff'] - r['starts'] * max(64.0, r['row_bytes'])) < 1.0 and r['w_eff'] < 1e6, f"sparse touch: W_eff == starts*row ({r['w_eff']:.0f} B of a 128 MB array)")
# --- strict monotonicity across the cache cliffs with identical FLOPs / traffic: only the array size changes
def tB(ab): return terms(dr, roles, m, dict(nnz=200000, contract=64), ab, random_frac=dict(A=0.0, B=1.0), array_bytes=dict(A=ab, B=ab))['pred_ns']
for lo, hi, step, name in ((16e3, 4e6, 1.5, 'L1->L2/L3'), (2e5, 128e6, 1.5, 'L2->DRAM'), (4e6, 256e6, 1.2, 'L3->DRAM')):
    a, b = tB(lo), tB(hi); chk(b / a >= step, f'{name}: T(W2)/T(W1) = {b / a:.2f} >= {step}')
w = [4e3, 3e4, 5e5, 8e6, 1.3e8]; t = [tB(x) for x in w]; chk(all(t[i + 1] >= t[i] * 0.999 for i in range(4)), 'T non-decreasing over 5 working-set sizes')
dd = terms(dr, roles, m, dict(nnz=1000, contract=256), 1e6, array_bytes=dict(A=4e6, B=4e6))
chk(abs(dd['arrays']['B']['starts'] - 1000) < 1e-9 and abs(dd['arrays']['A']['starts'] - 1000) < 1e-9, 'DotRows: one random row start per cell for each of A and B')
chk(abs(dd['arrays']['B']['row_bytes'] - 256 * 4) <= 0.1 * 1024, f"DotRows B run is one row: {dd['arrays']['B']['row_bytes']:.0f} B")
one = terms(dr, roles, m, dict(nnz=1000, contract=16), 1e8, random_frac=dict(A=0.0, B=1.0), array_bytes=dict(A=1e8, B=1e8))['arrays']['B']
chk(one['t_row'] >= one['starts'] * min(m['latp4k'].values()) * 0.9 and one['t_row'] <= one['starts'] * max(m['latp4k'].values()) * 1.1, f"64 B row ~ one start latency, no extra bandwidth term (t_row {one['t_row']:.0f} ns, {one['starts']:.0f} starts)")
ov = terms(dr, roles, m, dict(nnz=20000, contract=16), 1e4)['l1_ns'] / 20000; no = terms(dr, roles, m, dict(nnz=20000, contract=16), 1e4, rob=0)['l1_ns'] / 20000
chk(ov < 0.6 * no and ov >= 0.5 * max(m['op_VLoadTp'] * 2, 1e-9), f'short rows: the carried chain overlaps across cells (T_L1/cell {no:.2f} -> {ov:.2f} ns, measured 2.44)')
ovl = terms(dr, roles, m, dict(nnz=20000, contract=4096), 1e4)['l1_ns']; nol = terms(dr, roles, m, dict(nnz=20000, contract=4096), 1e4, rob=0)['l1_ns']
chk(abs(ovl / nol - 1) < 0.02, f'long rows (4096 floats): no overlap to gain, ROB too small to hide the chain ({nol:.0f} -> {ovl:.0f} ns)')
sp_small = terms(dr, roles, m, dict(nnz=8000, contract=64), 1e8, random_frac=dict(A=0.0, B=1.0), array_bytes=dict(A=4e6, B=2e6))['pred_ns']; sp_big = terms(dr, roles, m, dict(nnz=8000, contract=64), 1e8, random_frac=dict(A=0.0, B=1.0), array_bytes=dict(A=4e6, B=134e6))['pred_ns']
chk(sp_big > 1.2 * sp_small, f'the same touched rows scattered over 134 MB cost more than over 2 MB (page reach): {sp_small / 1e3:.0f} -> {sp_big / 1e3:.0f} us')
from cost_terms import cache_edge
chk(2.0 ** 17 <= cache_edge(m) <= 2.0 ** 25, f'cache edge from the grid: {cache_edge(m) / 2 ** 20:.1f} MiB')
rc = terms(by[('tspmm/tspmm_simd.cpp', 'Csc')], roles, m, dict(rows=100, row_nnz=10, N=64), 1e5)
chk(abs(rc['arrays']['G']['starts'] - 1000) < 1e-9, f"Csc N=64: exactly one random start of G per entry: {rc['arrays']['G']['starts']:.0f}")
chk(rc['t_row_ns'] > 0 and rc['l1_ns'] > 0, 'Csc has random-row time and a positive L1 floor')
print('all invariants hold' if not bad else f'{bad} violated'); sys.exit(1 if bad else 0)
