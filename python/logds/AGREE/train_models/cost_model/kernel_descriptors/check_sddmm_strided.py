"""Score the descriptor-priced plans of the EXISTING strided contraction ("bh,bk->kh") of einsum_at_pattern against results/sddmm_strided_v1.txt (probe_sddmm_strided.cpp: PatKernel::Dot = move_last + DotRows when ops sizes <= nnz*B, PatKernel::CellVec = DotCellsVec in place).
Plan A (CellVec) = terms(DotCellsVec); plan B (Dot) = 2 x terms(move_last) (the tiled transpose) + terms(DotRows); both + the fresh dense output (cost_terms.fresh_output_ns).  usage: python3 check_sddmm_strided.py descriptors.json machine.conf"""
import json, os, re, sys
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import numpy as np, cost_terms as ct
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
    # move_last of X[B,H] (label b = axis 0: A=1, L=B, Bq=H) and G[B,K]; NOTE the local `L` of move_last is named like the Highway lane count, so it is passed as `lanes`
    mv = lambda Lx, Bq: ct.terms(dM, roles, m, dict(A=1, lanes=Lx, Bq=Bq, T=16, pos=0, r=2, l0=0, l1=16, q0=0, q1=16), Lx * Bq * 4.0)['pred_ns']
    copy = mv(B, H) + mv(B, K)
    pb = copy + ct.terms(dB, roles, m, dict(nnz=nnz, contract=B), ws)['pred_ns']
    host = ct.fresh_output_ns(m, H * K * 4.0, nnz); pa += host; pb += host
    res.append((B, H, K, ppm, nnz, dot, cv, pb, pa))
    print(f'B={B:5d} H=K={H:4d} dens={ppm:6d}ppm nnz={nnz:7d} | Dot meas {dot / 1e3:9.1f} pred {pb / 1e3:9.1f} ({pb / dot:5.2f}) | CellVec meas {cv / 1e3:9.1f} pred {pa / 1e3:9.1f} ({pa / cv:5.2f}) | best meas {"Dot" if dot < cv else "CellVec"} pred {"Dot" if pb < pa else "CellVec"}')
r = np.array([[x[7] / x[5], x[8] / x[6]] for x in res]); ok = sum((x[5] < x[6]) == (x[7] < x[8]) for x in res)
reg = [(x[5] if x[7] < x[8] else x[6]) / min(x[5], x[6]) for x in res]
print('plan choice %d/%d, worst regret %.2fx, mean regret %.3fx' % (ok, len(res), max(reg), np.mean(reg)))
for i, n in enumerate(('Dot (move_last + DotRows)', 'CellVec (DotCellsVec)')): print('%-26s median |err| %.0f%%, within 0.8..1.25: %d/%d, range %.2f..%.2f' % (n, 100 * np.median(abs(r[:, i] - 1)), ((r[:, i] >= .8) & (r[:, i] <= 1.25)).sum(), len(r), r[:, i].min(), r[:, i].max()))
