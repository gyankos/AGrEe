"""Score the descriptor-priced plans of the EXISTING strided contraction ("bh,bk->kh") of einsum_at_pattern against results/sddmm_strided_v1.txt (probe_sddmm_strided.cpp: PatKernel::Dot = move_last + DotRows when ops sizes <= nnz*B, PatKernel::CellVec = DotCellsVec in place).
Plan A (CellVec) = terms(DotCellsVec); plan B (Dot) = 2 x copy_ns (the tiled transpose, calibrated clean / L1-conflict per-element cost) + terms(DotRows); both + the fresh dense output (cost_terms.fresh_output_ns).  usage: python3 check_sddmm_strided.py descriptors.json machine.conf"""
import json, math, os, re, sys
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import numpy as np, cost_terms as ct, lower as lw
desc = json.load(open(sys.argv[1])); m = ct.read_machine(sys.argv[2]); roles = json.load(open(os.path.join(HERE, 'param_roles.json')))
pick = lambda f, fn: next(x for x in desc if x['file'].endswith(f) and x['function'] == fn)
dA, dB, dM = pick('sddmm/sddmm_simd.cpp', 'DotCellsVec'), pick('sddmm/sddmm_simd.cpp', 'DotRows'), pick('sddmm/sddmm.cpp', 'move_last')
rows = []
for l in open(os.path.join(HERE, 'results', 'sddmm_strided_v1.txt')):
    g = re.match(r'(\d+) (\d+) (\d+) (\d+) (\d+) \| (\d+) (\d+)', l)
    if g: rows.append(tuple(map(int, g.groups())))
res = []
for B, H, K, ppm, nnz, dot, cv in rows:
    xb, gb = B * H * 4.0, B * K * 4.0; ws = xb + gb
    pa = ct.terms(dA, roles, m, dict(nnz=nnz, contract=B), ws)['pred_ns']
    if xb / 4 + gb / 4 <= nnz * B:        # the code's guard: both operands (cells) <= nnz*B -> one copy of each (label stride != 1), then the contiguous dot
        copy = ct.copy_ns(m, 1, B, H) + ct.copy_ns(m, 1, B, K)      # move_last of X[B,H] and G[B,K] (label b = axis 0: A=1, L=B)
        pb = copy + ct.terms(dB, roles, m, dict(nnz=nnz, contract=B), ws)['pred_ns']
    else:                                # fall-through: the odometer loop of einsum_at_pattern_impl: per cell a scalar strided walk of length B over both operands (strides 4H and 4K bytes), no copy
        fs = lambda st, tb: lw.strided2_ns(m, ct.interp, nnz * B, B, st, tb, ct.bw2(m, False, tb, 65536), m['l1_ways'])
        pb = max(fs(H * 4, xb), fs(K * 4, gb))
    host = ct.fresh_output_ns(m, H * K * 4.0, nnz); pa += host; pb += host
    res.append((B, H, K, ppm, nnz, dot, cv, pb, pa, xb / 4 + gb / 4 <= nnz * B))
    print(f'B={B:5d} H=K={H:4d} dens={ppm:6d}ppm nnz={nnz:7d} | Dot meas {dot / 1e3:9.1f} pred {pb / 1e3:9.1f} ({pb / dot:5.2f}) | CellVec meas {cv / 1e3:9.1f} pred {pa / 1e3:9.1f} ({pa / cv:5.2f}) | best meas {"Dot" if dot < cv else "CellVec"} pred {"Dot" if pb < pa else "CellVec"}')
r = np.array([[x[7] / x[5], x[8] / x[6]] for x in res]); ok = sum((x[5] < x[6]) == (x[7] < x[8]) for x in res)
reg = [(x[5] if x[7] < x[8] else x[6]) / min(x[5], x[6]) for x in res]
fc = [x for x in res if not x[9]]; cp = [x for x in res if x[9]]
for nm, g in (('copy path', cp), ('fall-through', fc)): r_ = np.array([x[7] / x[5] for x in g]); print('Dot, %-12s %d cases: median |err| %.0f%%, within 0.8..1.25: %d, range %.2f..%.2f' % (nm, len(g), 100 * np.median(abs(r_ - 1)), ((r_ >= .8) & (r_ <= 1.25)).sum(), r_.min(), r_.max()))
print('plan choice %d/%d, worst regret %.2fx, mean regret %.3fx' % (ok, len(res), max(reg), np.mean(reg)))
for i, n in enumerate(('Dot (move_last + DotRows)', 'CellVec (DotCellsVec)')): print('%-26s median |err| %.0f%%, within 0.8..1.25: %d/%d, range %.2f..%.2f' % (n, 100 * np.median(abs(r[:, i] - 1)), ((r[:, i] >= .8) & (r[:, i] <= 1.25)).sum(), len(r), r[:, i].min(), r[:, i].max()))
