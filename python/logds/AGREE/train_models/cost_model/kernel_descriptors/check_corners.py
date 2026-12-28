"""3-point corner check of the composed structural tuples (compose.py) against measured times: L1 (16 KB), DRAM long rows, DRAM short rows.
usage: python check_corners.py descriptors.json machine.conf results/closed_corners_v1.csv     (timings from results/probe_closed.cpp)
A point passes when 0.8 <= pred/meas <= 1.25. Exit code 0 always: this is a report; failing points name the term to fix."""
import sys as _sys
_sys.path.insert(0, __file__.rsplit("/", 1)[0])
import route_table
import json, os, sys
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import compose as c, cost_terms as ct
d = json.load(open(sys.argv[1])); m = ct.read_machine(sys.argv[2]); r = json.load(open(os.path.join(HERE, 'param_roles.json'))); t = route_table.load()
by = {f"{x['file']}::{x['function']}": x for x in d}
T, O, D, S = 'tspmm/tspmm_simd.cpp::L1Workspace', 'outer/outer_simd.cpp::OuterRows', 'star/star_simd.cpp::DenseReduce', 'star/star_simd.cpp::SumRun'
def price(key, env, ws, ab, **kw): return ct.terms(c.compose(by, r, t, key), r, m, env, ws, array_bytes=ab, **kw)
ok = 0; n = 0
for l in open(sys.argv[3]):
    k, p, ns, ws = l.strip().split(','); a = [int(v) for v in p.split()]; ns = float(ns); ws = float(ws)
    if k == 'outer': q = price(O, dict(rows=a[0], len=a[1]), ws, dict(out=a[0] * a[1] * 4, b=a[1] * 4, a=a[0] * 4))
    elif k == 'dense_reduce': q = price(D, dict(groups=a[0], run=a[1]), ws, dict(v=a[0] * a[1] * 4, out=a[0] * 8))
    elif k == 'sum_run': q = price(S, dict(len=a[0]), ws, dict(v=a[0] * 4))
    else: R, N, C = a; q = price(T, dict(batch=1, row_nnz=R, N=N, rows=C), ws, dict(G=C * N * 4, W=C * N * 4, val=R * 4, grow=R * 4, ccol=R * 4), aligned=(N * 4) % 64 == 0)
    x = q['pred_ns'] / ns; good = 0.8 <= x <= 1.25; ok += good; n += 1
    print(f"{'ok  ' if good else 'FAIL'} {k:13s} {p:16s} meas {ns:12.0f} pred {q['pred_ns']:12.0f} ratio {x:5.2f}")
print(f'{ok}/{n} corner points within 0.8..1.25')
