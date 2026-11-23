#!/usr/bin/env python3
"""Gustavson (spgemm::multiply) scored on the legacy cases + the skew grid, with the SAME model code (cost_terms.gustavson_bitmap / gustavson_list, constants measured on this machine) fed three ways:
  exact   : nnz_A, nnz_B, flops, nnz_C measured on the result (what the legacy check feeds; mean-based path choice N/64 < 8 flops/M)
  sketch  : nnz_A, nnz_B exact (known at load); flops = join sketch estimate (entry sample); nnz_C = WORST CASE (sum over sampled rows of min(f_i, N)); mean-based path choice
  rows    : as 'sketch', but the kernel's own PER-ROW choice (bitmap when N/64 < 8 f_i, else list) applied to the sampled rows: each part priced by its own model with its own row count / flops / A entries / worst-case nnz_C
usage: spgemm_score.py <machine.conf> <cases.jsonl>"""
import json, os, re, sys
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, 'probegen'))
import numpy as np, cost_terms as ct
from ranking import metrics, line
m = ct.read_machine(sys.argv[1]); R = []
for l in open(sys.argv[2]):
    d = json.loads(l); g = re.search(r'M=(\d+) K=(\d+) N=(\d+) ra=(\d+) rb=(\d+) \| nnzA=(\d+) nnzB=(\d+) flops=(\d+) nnzC=(\d+) \| numeric (\d+) ns', d['stdout'])
    M, K, N, ra, rb, nA, nB, fl, nC, _ = map(int, g.groups()); jl = next(x for x in d['stderr'].splitlines() if x.startswith('join ')).split(); np_ = int(jl[3]); fent = float(jl[4]); v = np.array(jl[5:5 + 2 * np_], float)
    R.append(dict(case=tuple(d['case']), M=M, K=K, N=N, nA=nA, nB=nB, fl=fl, nC=nC, a=v[0::2], f=v[1::2], fent=fent, t=d['numeric_ns'], spread=(max(d['all_ns']) - min(d['all_ns'])) / d['numeric_ns'], skew=d['case'][5] > 0 or d['case'][6] > 0))


def bitmap_row(f, N): return (N >> 6) < 8 * f


def p_exact(r): return ct.gustavson(m, r['M'], r['K'], r['N'], r['nA'], r['nB'], r['fl'], r['nC'])


def scaled(r):
    """the row sample rescaled to the entry-sampled flops (join sketch) and the exact nnz_A: a_i, f_i of the sampled rows keep their SHAPE (the distribution), their totals are corrected for the heavy rows the sample missed"""
    w = r['M'] / len(r['f']); ca = r['nA'] / (w * r['a'].sum()) if r['a'].sum() else 1.0; cf = r['fent'] / (w * r['f'].sum()) if r['f'].sum() else 1.0; return w, r['a'] * ca, r['f'] * cf


def sk_inputs(r): w, a, f = scaled(r); return w * f.sum(), w * np.minimum(f, r['N']).sum()


def p_sketch(r): fl, nc = sk_inputs(r); return ct.gustavson(m, r['M'], r['K'], r['N'], r['nA'], r['nB'], fl, nc)


def p_rows(r):
    w, A_, F_ = scaled(r); bm = np.array([bitmap_row(f, r['N']) for f in F_]); tot = 0.0
    for sel, fn in ((bm, ct.gustavson_bitmap), (~bm, ct.gustavson_list)):
        if not sel.any(): continue
        Mp, fl, na, nc = w * sel.sum(), w * F_[sel].sum(), w * A_[sel].sum(), w * np.minimum(F_[sel], r['N']).sum()
        tot += fn(m, Mp, r['K'], r['N'], max(1.0, na), r['nB'], max(1.0, fl), max(1.0, nc))
    return tot


def report(name, rows):
    y = np.array([r['t'] for r in rows], float); print(f'--- {name}: {len(rows)} cases; run-to-run spread of the 3 timings: median {100*np.median([r["spread"] for r in rows]):.0f}%  max {100*max(r["spread"] for r in rows):.0f}%')
    for lab, fn in (('exact inputs, mean path choice', p_exact), ('sketch inputs, mean path choice', p_sketch), ('sketch inputs, per-row path choice', p_rows)):
        p = np.array([fn(r) for r in rows]); e = np.abs(p / y - 1); d = metrics(y, p); print(f'  {lab:36s} median |err| {100*np.median(e):5.1f}%  max {100*e.max():6.1f}%  pred/meas {np.min(p/y):.2f}..{np.max(p/y):.2f} | spearman {d["spearman"]:.3f} within-2x pairs {100*d["close"]:5.1f}% (n={d["nclose"]}) slope {d["slope"]:+.3f}')


if __name__ == '__main__':
    fe = [abs(sk_inputs(r)[0] / r['fl'] - 1) for r in R]; print(f'join-sketch flops vs exact flops: median |err| {100*np.median(fe):.2f}%  max {100*max(fe):.2f}%;  worst-case nnz_C / exact nnz_C: median {np.median([sk_inputs(r)[1] / r["nC"] for r in R]):.3f}  max {max(sk_inputs(r)[1] / r["nC"] for r in R):.3f}\n')
    report('all', R); report('legacy, uniform rows', [r for r in R if not r['skew']]); report('skewed rows (log-normal sigma 1..2)', [r for r in R if r['skew']])
    print('\nper-case, skewed rows:')
    for r in R:
        if r['skew']: print(f'  {str(r["case"]):44s} meas {r["t"]:9d}  exact {p_exact(r)/r["t"]:5.2f}  sketch-mean {p_sketch(r)/r["t"]:5.2f}  sketch-rows {p_rows(r)/r["t"]:5.2f}  (pred/meas)  rows on bitmap path: {100*np.mean([bitmap_row(f, r["N"]) for f in scaled(r)[2]]):3.0f}%')
