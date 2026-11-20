#!/usr/bin/env python3
"""Numeric sanity check of the extracted FLOP expressions against INDEPENDENT closed forms (what the kernel must do per element), evaluated in canonical symbols.
usage: python check_flops.py descriptors.json"""
import json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from features import canonical, evaluate
desc = json.load(open(sys.argv[1])); roles = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'param_roles.json')))
by = {(d['file'], d['function']): d for d in desc}
L = 16
CASES = [   # (file, function, env, closed form of the useful flops, relative tolerance)
    ('tspmm/tspmm_simd.cpp', 'Axpy', dict(N=1024, lanes=L), 2 * 1024, 0.05),                                           # y += v*x : 2 flops per element
    ('tspmm/tspmm_simd.cpp', 'Csc', dict(rows=100, N=256, row_nnz=20, lanes=L), 100 * 20 * 2 * 256, 0.10),            # every stored entry updates N cells with an FMA
    ('outer/outer_simd.cpp', 'Row', dict(len=1024, lanes=L), 1024, 0.05),                                                # out = v*b : 1 flop per element
    ('star/star_simd.cpp', 'RunSum', dict(run=4096, lanes=L), 4096, 0.05),                                               # one add per element
    ('sddmm/sddmm_simd.cpp', 'DotRows', dict(nnz=1000, contract=128, lanes=L), 1000 * (2 * 128 + 4 * L + L), 0.05),   # per cell: 2n flops + masked tail MulAdd (2L) + Add (L) + ReduceSum (L) + expected half-iteration of the L-step remainder loop (L)
    ('sddmm/sddmm_simd.cpp', 'DotOneBlk', dict(contract=128, lanes=L), 2 * 128 + 4 * L + L, 0.05),
    ('csf_simd.cpp', 'AxpyN', dict(len=4096, lanes=L), 4096 * 3, 0.05),                                                  # N=3 operands (compiled-in text): 2 mul + 1 add per element
]
bad = 0
for f, fn, env, want, tol in CASES:
    d = by[(f, fn)]; c = canonical(d, roles)
    try: got = evaluate(c['flops'], env)
    except Exception as e: print(f'FAIL {f}::{fn}: cannot evaluate {c["flops"]} ({e}); unresolved {c["unresolved"]}'); bad += 1; continue
    ok = abs(got - want) <= tol * want; bad += not ok
    print(f"{'ok  ' if ok else 'FAIL'} {f}::{fn}: extracted {got:.0f} vs closed form {want:.0f}  ({100 * (got / want - 1):+.1f}%)")
print('all within tolerance' if not bad else f'{bad} mismatches')
