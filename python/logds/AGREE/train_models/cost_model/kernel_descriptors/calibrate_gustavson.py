#!/usr/bin/env python3
"""Calibrate the Gustavson (spgemm::multiply) bitmap-path constants ON THE MACHINE THIS RUNS ON: no constant below is a literal of one machine.
usage: calibrate_gustavson.py <machine.conf> <probe_gustavson binary> <out machine.conf> [core]
Designed grid: N ladder 2^11..2^22 x three flops-per-row values (all bitmap rows, B resident in L2) -> one joint non-negative least-squares fit (relative error) of
   t = c_row*M + c_word*M*W + c_flop*flops + c_s1*flops*s1(acc) + c_s2*flops*s2(acc) + c_out*nnzC          W = ceil(N/64), acc = 4 N bytes,
   s1 = max(0, 1 - L1/acc), s2 = max(0, 1 - L2/acc)   (L1, L2 = machine.conf l1_bytes / l2_bytes: measured by the profile, not assumed)
and the same for list rows (features rows, flops, flops beyond L1/L2 of the 8N-byte acc+mark workspace, nnzC*log2(1+row nnz) for the per-row std::sort, nnzC), plus the dependent-B-start overlap fraction from a B-span sweep: extra ns per A non-zero / (serial_latency(big B) - serial_latency(small B)).
Writes `param gust_<name> <value>` lines into <out>; the cost model (cost_terms.gustavson_bitmap) refuses to price Gustavson without them."""
import math, os, re, subprocess, sys
import os as _os, sys as _sys; _sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__))); import timing_core as tc
import numpy as np
from scipy.optimize import nnls
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cost_terms as ct
def rnnls(X, y, lam=0.02):
    """Relative-error non-negative least squares with column scaling and a small ridge: the features (rows, rows x words, flops, nnzC, ...) are strongly collinear, so a plain NNLS picks a different
    decomposition on every run for the same predictions. Scaling each column by its mean contribution and adding lam*|w|^2 makes the split unique and repeatable."""
    A = X / y[:, None]; sc = np.maximum(A.mean(axis=0), 1e-12); A = A / sc
    A2 = np.vstack([A, np.sqrt(lam) * np.eye(A.shape[1])]); b2 = np.concatenate([np.ones(len(y)), np.zeros(A.shape[1])])
    return nnls(A2, b2)[0] / sc, None


conf, exe, out = sys.argv[1:4]; core = tc.cpu(sys.argv[4] if len(sys.argv) > 4 else None)
m = ct.read_machine(conf); L1, L2 = m['l1_bytes'], m['l2_bytes']
# ---- orthogonal micro-probes (results/probe_orth.cpp): each varies ONE dimension at zero other work. Used for LIST rows (acc2 curve); the bitmap rows keep the grid regression (the orthogonal bitmap model scored worse out of sample)
HERE = os.path.dirname(os.path.abspath(__file__)); ox = os.path.join(os.path.dirname(os.path.abspath(out)), 'probe_orth.bin')
subprocess.run(['g++', '-O2', '-std=c++23', '-march=native', os.path.join(HERE, 'results', 'probe_orth.cpp'), '-o', ox], check=True)
orth = {'rowword': {}, 'acc': {}, 'acc2': {}, 'mispred': {}}
for kind in orth:
    for l in subprocess.run([*tc.prefix(core), ox, kind], capture_output=True, text=True, check=True).stdout.strip().splitlines():
        a, b, c = l.split(); orth[a][int(b)] = float(c)
def crv(kind, x):
    pts = sorted(orth[kind].items()); xs = [math.log2(max(1, p)) for p, _ in pts]; ys = [math.log2(max(1e-3, v)) for _, v in pts]; lx = math.log2(max(1, x))
    if lx <= xs[0]: return 2 ** ys[0]
    if lx >= xs[-1]: return 2 ** ys[-1]
    for i in range(len(xs) - 1):
        if xs[i] <= lx <= xs[i + 1]: return 2 ** (ys[i] + (ys[i + 1] - ys[i]) * (lx - xs[i]) / (xs[i + 1] - xs[i]))
def run(M, K, N, ra, rb, reps=3):
    """one grid point: median over `reps` independent processes of the probe's own median-of-7 (the grid points are the calibration data: their noise decides the fit)"""
    res = []
    for _ in range(reps):
        r = subprocess.run([*tc.prefix(core), exe, str(M), str(K), str(N), str(ra), str(rb)], capture_output=True, text=True, check=True).stdout
        g = re.search(r'nnzA=(\d+) nnzB=(\d+) flops=(\d+) nnzC=(\d+) \| numeric (\d+) ns', r); res.append(tuple(map(int, g.groups())))
    res.sort(key=lambda t: t[4]); return res[len(res) // 2]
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
w, _ = rnnls(X, y); e = (X @ w) / y
print('fit:', {n: round(v, 3) for n, v in zip(names, w)}, '| in-sample median |err| %.0f%%, range %.2f..%.2f (%d runs)' % (100 * np.median(abs(e - 1)), e.min(), e.max(), len(y)))
# ---- std::sort curve of one list row: native probe (results/probe_sort.cpp, compiled with the system g++), a 2D grid over run length rb x run count ra
sp = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'results', 'probe_sort.cpp'); sx = os.path.join(os.path.dirname(os.path.abspath(out)), 'probe_sort.bin')
subprocess.run(['g++', '-O2', '-std=c++23', '-march=native', sp, '-o', sx], check=True)
sortcurve = {}
for l in subprocess.run([*tc.prefix(core), sx], capture_output=True, text=True, check=True).stdout.strip().splitlines():
    rb_, ra_, ns_ = l.split(); sortcurve[(int(rb_), int(ra_))] = float(ns_)
# ---- list rows (N/64 >= 8 flops per row). The NUMERIC pass (Stats::numeric_ms, what is timed) always std::sort()s the row's touched column list (introsort on uint32; spgemm.cpp numeric_row);
#      the sort-or-scan-mark[] choice of emit_cols belongs to the SYMBOLIC pass and is not part of the numeric time.
def lfeats(M, N, fl, nC):
    return [M, nC]
XL = []; yL = []
for lg in (14, 16, 18, 20, 22, 23):
    N = 1 << lg; K, RB = 512, 8
    for f in (8, 16, 32, 64, 128, 256):
        ra = f // RB
        if N / 64 < 8 * f * 1.2: continue
        M = max(64, int(4e5 / f)); r = run(M, K, N, ra, RB); XL.append(lfeats(M, N, r[2], r[3])); yL.append(r[4] - M * sortcurve[(RB, ra)] - r[2] * crv('acc2', N))   # the sort is measured, not fitted: only the remainder is regressed
    print(f'list N=2^{lg} done', flush=True)
XL = np.array(XL, float); yL = np.array(yL, float); lnames = ['l_row_ns', 'l_out_ns']
wl, _ = rnnls(XL, yL); el = (XL @ wl) / yL
print('list fit:', {n: round(v, 3) for n, v in zip(lnames, wl)}, '| in-sample median |err| %.0f%%, range %.2f..%.2f (%d runs)' % (100 * np.median(abs(el - 1)), el.min(), el.max(), len(yL)))
small = run(2000, 4096, 4096, 8, 8); big = run(2000, 1 << 21, 4096, 8, 8)
span = lambda r, k: r[1] * 8 + 4 * k; dl = ct.interp(m['lat'], span(big, 1 << 21)) - ct.interp(m['lat'], span(small, 4096))
overlap = (big[4] - small[4]) / small[0] / dl; print(f'start overlap {overlap:.2f} x (serial(B big) - serial(B small) = {dl:.0f} ns)')
lines = [l for l in open(conf) if not re.match(r'param gust_', l)] + [f'param gust_{n} {v:.5f}\n' for n, v in zip(names, w)] + [f'param gust_{n} {v:.5f}\n' for n, v in zip(lnames, wl)] + [f'param gust_sort_{a}_{b} {v:.2f}\n' for (a, b), v in sorted(sortcurve.items())] + [f'param gust_{k}_{x} {v:.4f}\n' for k in orth if k != 'mispred' for x, v in sorted(orth[k].items())] + [f'param gust_mispred_ns {orth["mispred"][1]:.4f}\n'] + [f'param gust_start_overlap {overlap:.5f}\n']
open(out, 'w').writelines(lines); print('wrote', out)
