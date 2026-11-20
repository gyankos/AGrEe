"""Score lower.time_ns against timed dense n-D reductions (results/ndreduce_v1.txt, probe_ndreduce.cpp: y[rest]=sum_axis X, natural loop nest, reduction innermost).  usage: python3 check_lower.py machine.conf"""
import os, re, sys
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import numpy as np, cost_terms as ct, lower as lw
m = ct.read_machine(sys.argv[1]); m['l2_bytes'] = m['l2_bytes']  # l2_bytes is stored in MB in the profile
rows = []
for l in open(os.path.join(HERE, 'results', 'ndreduce_v1.txt')):
    g = re.match(r'(\d+) (\d+) (\d+) (\d+) (\d) \| (\d+)', l)
    if g: rows.append(tuple(map(int, g.groups())))
res = {k: [] for k in ('mem', 'loop', 'loop+chain', 'mem+chain')}
for d0, d1, d2, d3, ax, ns in rows:
    d = [d0, d1, d2, d3]; st = [d1 * d2 * d3, d2 * d3, d3, 1]; op = dict(elem=4, modes={i: (d[i], st[i]) for i in range(4)}); loops = [i for i in range(4) if i != ax] + [ax]
    line = f'{d} ax{ax} meas {ns / 1e6:8.2f} ms |'
    for k in res:
        mode = k.split('+')[0]; ch = m['op_SAddLat'] if k.endswith('chain') else None
        p = lw.time_ns(op, loops, m, ct.bw2, mode, ch); res[k].append(p / ns); line += f' {k} {p / ns:5.2f}'
    print(line)
for k, v in res.items():
    v = np.array(v); print(f'{k:11s} median |err| {100 * np.median(abs(v - 1)):4.0f}%  within 0.8..1.25: {((v >= .8) & (v <= 1.25)).sum()}/{len(v)}  range {v.min():.2f}..{v.max():.2f}')
