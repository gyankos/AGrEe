#!/usr/bin/env python3
"""Times kernels (probe_kernel_cost: one process per case, pinned to core 0) and compares with T_compute (cost_terms.py).
usage: python validate_costs.py <probe_kernel_cost binary> <descriptors.json> <machine.conf> <out.csv> [core]
Prints measured ns, T_compute ns, and measured / T_compute per case: the ratio is the memory / overhead factor the model has to learn (it should grow with the working set, not with the compute size)."""
import csv, json, os, subprocess, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from cost_terms import read_machine, t_compute_ns

exe, descf, machf, outf = sys.argv[1:5]; core = sys.argv[5] if len(sys.argv) > 5 else '0'
desc = json.load(open(descf)); m = read_machine(machf); roles = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'param_roles.json')))
by = {(d['file'], d['function']): d for d in desc}
WS = [32 << 10, 512 << 10, 8 << 20, 128 << 20]          # working-set targets: L1 / L2 / inside the L3 window / DRAM
cases = []
for n in (16, 64, 256, 1024):
    for ws in WS: cases.append(('dot_rows', [20000, n, max(8, ws // (2 * n * 4))]))
for N in (64, 256, 1024):
    for rn in (4, 32):
        for ws in WS: cases.append(('csc', [2000, rn, N, max(8, ws // (N * 4))]))
for N in (64, 256, 1024, 4096):
    for ws in (16 << 10, 256 << 10, 4 << 20): cases.append(('axpy', [65536, N, max(4, ws // (2 * N * 4))]))
rows = []
for k, a in cases:
    r = subprocess.run(['taskset', '-c', core, exe, k] + [str(x) for x in a], capture_output=True, text=True)
    if r.returncode: print('FAILED', k, a, r.stderr.strip()); continue
    f = r.stdout.strip().split(','); ns, flops, ws = float(f[-3]), float(f[-2]), float(f[-1])
    if k == 'dot_rows': t, _, u = t_compute_ns(by[('sddmm/sddmm_simd.cpp', 'DotRows')], roles, m, dict(nnz=a[0], contract=a[1]))
    elif k == 'csc': t, _, u = t_compute_ns(by[('tspmm/tspmm_simd.cpp', 'Csc')], roles, m, dict(rows=a[0], row_nnz=a[1], N=a[2]))
    else: t1, _, u = t_compute_ns(by[('tspmm/tspmm_simd.cpp', 'Axpy')], roles, m, dict(N=a[1])); t = t1 * a[0]
    rows.append(dict(kernel=k, params=' '.join(map(str, a)), ws_kib=ws / 1024, flops=flops, measured_ns=ns, t_compute_ns=t, ratio=ns / t))
    print(f"{k:8s} {' '.join(map(str, a)):26s} ws {ws / 1024:9.0f} KiB  measured {ns / 1e3:10.1f} us  T_compute {t / 1e3:9.1f} us  ratio {ns / t:6.2f}")
with open(outf, 'w', newline='') as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
