#!/usr/bin/env python3
"""Ranking-based metrics for a cost model: what the decision needs is the ORDER of the alternatives, so a misprediction that is even (a uniform scale error) is harmless.
  spearman / kendall : rank correlation of predicted vs measured time
  concord            : share of pairs, whose measured times differ by more than TOL (closer pairs are inside the timing noise), that the prediction orders the same way
  close pairs        : the same share restricted to pairs within a factor of 2 (the zone where a route choice is actually decided)
  logsd, slope       : spread of log(pred/meas), and its slope against log(meas): slope 0 and a small spread = a uniform scale error that preserves the ordering; a slope means the error grows with size (it re-orders)
usage: ranking.py <features csv from compare_derived.py --emit> <machine.conf>      (second part: Gustavson exact vs worst-case nnz_C)"""
import math, os, re, sys
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, 'probegen'))
import numpy as np
from scipy.stats import kendalltau, spearmanr
TOL = 0.10


def metrics(meas, pred, tol=TOL):
    meas, pred = np.asarray(meas, float), np.asarray(pred, float); lm, lp = np.log(meas), np.log(pred); n = len(meas)
    ok = tot = okc = totc = 0
    for i in range(n):
        for j in range(i + 1, n):
            d = abs(lm[i] - lm[j]); hit = (lm[i] - lm[j]) * (lp[i] - lp[j]) > 0
            if d > math.log(1 + tol): tot += 1; ok += hit
            if math.log(1 + tol) < d <= math.log(2.0): totc += 1; okc += hit            # the discriminating zone: times within a factor of 2
    r = lp - lm
    return dict(n=n, spearman=float(spearmanr(meas, pred)[0]), kendall=float(kendalltau(meas, pred)[0]), concord=ok / tot if tot else float('nan'), close=okc / totc if totc else float('nan'), nclose=totc, logsd=float(r.std()), slope=float(np.polyfit(lm, r, 1)[0]) if n > 2 else float('nan'), bias=float(math.exp(np.median(r))))


def line(name, d): return f'{name:34s} n={d["n"]:3d}  spearman {d["spearman"]:5.3f}  kendall {d["kendall"]:5.3f}  concordant {100*d["concord"]:5.1f}%  within-2x pairs {100*d["close"]:5.1f}% (n={d["nclose"]})  logsd {d["logsd"]:5.3f}  slope {d["slope"]:+6.3f}  median pred/meas {d["bias"]:4.2f}'


if __name__ == '__main__':
    import residual as R
    rows = R.load(sys.argv[1]); y = np.array([r['measured_ns'] for r in rows]); hand = np.array([r['hand_pred_ns'] for r in rows]); der = np.array([r['pred_ns'] for r in rows])
    cols = R.SETS['+ size (flops, span, touched)']; corr = np.exp(R.oof(rows, cols, R.loo(rows))); fam = np.array([r['fam'] for r in rows])
    print('=== 76 timed cases (DotRows, Csc, L1Workspace); the residual is out-of-sample (leave-one-out, size features)')
    for name, p in (('hand-fed context', hand), ('derived context', der), ('derived + residual (LOO)', der * corr)):
        print(line(name + '  all', metrics(y, p)))
    for f in sorted(set(fam)):
        k = fam == f; print(f'--- {f}'); [print('   ' + line(name, metrics(y[k], p[k]))) for name, p in (('hand-fed', hand), ('derived', der), ('derived + residual (LOO)', der * corr))]
    import cost_terms as ct
    m = ct.read_machine(sys.argv[2]); pts = []
    for f in ('gustavson_corners_v1.txt', 'gustavson_heldout_v1.txt', 'gustavson_controlled_v1.txt'):
        for l in open(os.path.join(HERE, 'results', f)):
            g = re.match(r'M=(\d+) K=(\d+) N=(\d+) ra=(\d+) rb=(\d+) \| nnzA=(\d+) nnzB=(\d+) flops=(\d+) nnzC=(\d+) \| numeric (\d+) ns', l)
            if g: pts.append(tuple(map(int, g.groups())))
    ms = [p[9] for p in pts]; ex = [ct.gustavson(m, M, K, N, nA, nB, fl, nC) for M, K, N, ra, rb, nA, nB, fl, nC, ns in pts]; ub = [ct.gustavson(m, M, K, N, nA, nB, fl, min(fl, M * N)) for M, K, N, ra, rb, nA, nB, fl, nC, ns in pts]
    print('\n=== Gustavson, 33 held-out / corner / controlled timings')
    print(line('exact nnz_C', metrics(ms, ex))); print(line('worst-case nnz_C = min(flops, M*N)', metrics(ms, ub)))
