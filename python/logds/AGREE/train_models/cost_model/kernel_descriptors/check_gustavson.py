"""Score cost_terms.gustavson (bitmap and list rows) (every constant measured on THIS machine by calibrate_gustavson.py) against all timings in results/gustavson_*.txt.
These timings were never seen by the calibrator (it runs its own designed grid with B resident), so the score is out of sample.   usage: python check_gustavson.py machine.conf"""
import os, re, sys
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import numpy as np, cost_terms as ct
m = ct.read_machine(sys.argv[1]); pts = []
for f in ('gustavson_corners_v1.txt', 'gustavson_heldout_v1.txt', 'gustavson_controlled_v1.txt'):
    for l in open(os.path.join(HERE, 'results', f)):
        g = re.match(r'M=(\d+) K=(\d+) N=(\d+) ra=(\d+) rb=(\d+) \| nnzA=(\d+) nnzB=(\d+) flops=(\d+) nnzC=(\d+) \| numeric (\d+) ns', l)
        if g: pts.append(tuple(map(int, g.groups())))
bm = pts; r = []
for M, K, N, ra, rb, nA, nB, fl, nC, ns in bm:
    p = ct.gustavson(m, M, K, N, nA, nB, fl, nC); r.append(p / ns); print(f'{"bitmap" if N / 64 < 8 * fl / M else "list  "} M={M:6d} K={K:8d} N={N:8d} fl/row={fl // M:5d} meas {ns:9d} pred {p:10.0f} ratio {p / ns:5.2f}')
r = np.array(r); isb = np.array([p[2] / 64 < 8 * p[7] / p[0] for p in bm]); print('bitmap: %d points, within 0.8..1.25: %d | list: %d points, within: %d' % (isb.sum(), ((r >= .8) & (r <= 1.25))[isb].sum(), (~isb).sum(), ((r >= .8) & (r <= 1.25))[~isb].sum())); print('%d points (both paths): median |err| %.0f%%, within 0.8..1.25: %d, range %.2f..%.2f' % (len(r), 100 * np.median(abs(r - 1)), ((r >= .8) & (r <= 1.25)).sum(), r.min(), r.max()))
