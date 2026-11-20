#!/usr/bin/env python3
"""Calibrate the Gustavson (spgemm::multiply) bitmap-path constants ON THE MACHINE THIS RUNS ON: no constant below is a literal of one machine.
usage: calibrate_gustavson.py <machine.conf> <probe_gustavson binary> <out machine.conf> [core]
Designed grid: N ladder 2^11..2^22 x three flops-per-row values (all bitmap rows, B resident in L2) -> one joint non-negative least-squares fit (relative error) of
   t = c_row*M + c_word*M*W + c_flop*flops + c_s1*flops*s1(acc) + c_s2*flops*s2(acc) + c_out*nnzC          W = ceil(N/64), acc = 4 N bytes,
   s1 = max(0, 1 - L1/acc), s2 = max(0, 1 - L2/acc)   (L1, L2 = machine.conf l1_bytes / l2_bytes: measured by the profile, not assumed)
plus the dependent-B-start overlap fraction from a B-span sweep: extra ns per A non-zero / (serial_latency(big B) - serial_latency(small B)).
Writes `param gust_<name> <value>` lines into <out>; the cost model (cost_terms.gustavson_bitmap) refuses to price Gustavson without them."""
import math, os, re, subprocess, sys
import numpy as np
from scipy.optimize import nnls
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cost_terms as ct
conf, exe, out = sys.argv[1:4]; core = sys.argv[4] if len(sys.argv) > 4 else '0'
m = ct.read_machine(conf); L1, L2 = m['l1_bytes'], m['l2_bytes']
def run(M, K, N, ra, rb):
    r = subprocess.run(['taskset', '-c', core, exe, str(M), str(K), str(N), str(ra), str(rb)], capture_output=True, text=True, check=True).stdout
    g = re.search(r'nnzA=(\d+) nnzB=(\d+) flops=(\d+) nnzC=(\d+) \| numeric (\d+) ns', r); return tuple(map(int, g.groups()))
def feats(M, N, fl, nC):
    W = (N + 63) // 64; acc = 4.0 * N
    return [M, M * W, fl, fl * max(0, 1 - L1 / acc), fl * max(0, 1 - L2 / acc), nC]
X = []; y = []
for lg in (11, 13, 15, 17, 19, 21, 22):
    N = 1 << lg; RB, K = (64, 512) if lg <= 19 else (256, 256); fmin = RB * math.ceil((2 * N / 512 + 32) / RB)
    for mult in (1, 2, 4):
        f = fmin * mult; ra = min(f // RB, K)
        if ra * RB < N / 512 * 1.2: continue
        M = max(32, int(4e6 / (ra * RB))); r = run(M, K, N, ra, RB); X.append(feats(M, N, r[2], r[3])); y.append(r[4])
    print(f'N=2^{lg} done', flush=True)
X = np.array(X, float); y = np.array(y, float); names = ['row_ns', 'word_ns', 'flop_ns', 'spill1_ns', 'spill2_ns', 'out_ns']
w, _ = nnls(X / y[:, None], np.ones(len(y))); e = (X @ w) / y
print('fit:', {n: round(v, 3) for n, v in zip(names, w)}, '| in-sample median |err| %.0f%%, range %.2f..%.2f (%d runs)' % (100 * np.median(abs(e - 1)), e.min(), e.max(), len(y)))
small = run(2000, 4096, 4096, 8, 8); big = run(2000, 1 << 21, 4096, 8, 8)
span = lambda r, k: r[1] * 8 + 4 * k; dl = ct.interp(m['lat'], span(big, 1 << 21)) - ct.interp(m['lat'], span(small, 4096))
overlap = (big[4] - small[4]) / small[0] / dl; print(f'start overlap {overlap:.2f} x (serial(B big) - serial(B small) = {dl:.0f} ns)')
lines = [l for l in open(conf) if not re.match(r'param gust_', l)] + [f'param gust_{n} {v:.5f}\n' for n, v in zip(names, w)] + [f'param gust_start_overlap {overlap:.5f}\n']
open(out, 'w').writelines(lines); print('wrote', out)
