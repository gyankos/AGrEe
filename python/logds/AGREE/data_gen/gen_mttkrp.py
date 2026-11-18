#!/usr/bin/env python3
"""Adds the third workload to a gen_cases.py directory: MTTKRP  out[a,z] = sum_{b,c,..} A[a,b,c,..] F1[b,z] F2[c,z] ..  (rank >= 3), reusing the ttm cases' A tensors
(manifest column a_case) and writing one dense factor n x R per contracted mode. Usage: gen_mttkrp.py <dir>"""
import sys, os, csv, numpy as np
d = sys.argv[1]; rows = list(csv.DictReader(open(os.path.join(d, 'manifest.csv'))))
for r in rows: r.setdefault('a_case', r['case'])
new = []
LET = 'abcdefghij'
for r in rows:
    if r['family'] != 'ttm' or int(r['rank']) < 3: continue
    rk, n, R = int(r['rank']), int(r['n']), int(r['R']); name = r['case'].replace('ttm_', 'mttkrp_')
    rng = np.random.default_rng(abs(hash(name)) % 1000 if False else sum(map(ord, name)))
    for i in range(1, rk): np.save(os.path.join(d, f'{name}.F{i}.npy'), rng.uniform(-1, 1, (n, R)).astype(np.float32))
    lab = LET[:rk]; eq = lab + ',' + ','.join(f'{c}z' for c in lab[1:]) + '->az'
    new.append(dict(r, case=name, family='mttkrp', eq=eq, a_case=r['case'], b_nnz=(rk - 1) * n * R))
rows += new
with open(os.path.join(d, 'manifest.csv'), 'w', newline='') as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0].keys()), lineterminator='\n'); w.writeheader(); w.writerows(rows)
print(len(new), 'mttkrp cases added;', len(rows), 'total')
