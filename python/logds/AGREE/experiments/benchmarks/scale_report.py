#!/usr/bin/env python3
"""Builds the scalability tables from bench_scale.csv (ours) and scale_python.csv (PyTorch/SciPy) on the same manifest.
One section per WORKLOAD (ttm, ss, mttkrp); in each, one table per metric whose rows are (tensor rank, dimension size n) and whose columns are the density.
Metrics:  auto_ms        warm median of `auto` (+ strategy letter: J join, D dense, M mkl, G gemm)
          regret         auto_ms / min over ours (auto, forced join / dense / mkl / gemm): 1.00 = auto picked the best
          vs_python      best Python route ms / auto_ms  (>1 = ours faster)
          vs_python_nomkl  the same for auto without the MKL route (what a build without MKL would do)
          err            worst sampled err_u of auto (units of u*sum|terms|)
Writes <out>.md and <out>.json (the HTML page is made from the json). Usage: scale_report.py ours.csv python.csv out_prefix"""
import csv, sys, json, collections, math
ours = list(csv.DictReader(open(sys.argv[1]))); py = {r['case']: r for r in csv.DictReader(open(sys.argv[2]))} if len(sys.argv) > 2 and sys.argv[2] != '-' else {}
out = sys.argv[3]
LETTER = {'sparse_join': 'J', 'dense_full': 'D', 'dense_tiled': 'T', 'mkl_spmm': 'M', 'gemm': 'G'}
def f(x):
    try: return float(x)
    except: return None
def best_python(r):
    p = py.get(r['case']); 
    if not p: return None
    v = [f(p[k + '_ms']) for k in ('torch_csr', 'torch_dense', 'scipy_csr') if p.get(k + '_status') == 'ok' and f(p[k + '_ms']) and f(p[k + '_ms']) > 0]
    return min(v) if v else None
routes = ['auto', 'auto_nomkl', 'join', 'dense', 'mkl', 'gemm']
data = collections.defaultdict(dict)   # workload -> (rank, n, density) -> metrics
for r in ours:
    ms = {k: (f(r[k + '_ms']) if r[k + '_status'] == 'ok' else None) for k in routes}
    st = {k: r[k + '_status'] for k in routes}
    if ms['auto'] is None: m = dict(status=st['auto'])
    else:
        cand = [v for v in (ms['auto'], ms['join'], ms['dense'], ms['mkl'], ms['gemm']) if v]
        bp = best_python(r)
        m = dict(auto=ms['auto'], strat=LETTER.get(r['auto_strategy'], '?'), regret=ms['auto'] / min(cand), oracle=min(cand),
                 vs_py=(bp / ms['auto']) if bp else None, vs_py_nomkl=(bp / ms['auto_nomkl']) if bp and ms['auto_nomkl'] else None, py_ms=bp,
                 err=f(r['auto_err_u']), nomkl=ms['auto_nomkl'], status='ok', nnz=int(r['nnz']),
                 join=ms['join'], dense=ms['dense'], st_dense=st['dense'], st_join=st['join'])
    data[r['family']][(int(r['rank']), int(r['n']), float(r['density']))] = m
json.dump({fam: [dict(rank=k[0], n=k[1], density=k[2], **v) for k, v in d.items()] for fam, d in data.items()}, open(out + '.json', 'w'))
dens = sorted({k[2] for d in data.values() for k in d})
md = []
def table(fam, title, cell):
    keys = sorted({(k[0], k[1]) for k in data[fam]})
    md.append(f"\n**{fam} - {title}**\n\n| rank | n | " + " | ".join(f"{d:g}" for d in dens) + " |\n|---|---|" + "---|" * len(dens))
    for (rk, n) in keys:
        md.append(f"| {rk} | {n} | " + " | ".join(cell(data[fam].get((rk, n, d))) for d in dens) + " |")
def fmt(x, p=3): return '' if x is None else (f"{x:.{p}g}")
for fam in data:
    md.append(f"\n## workload: {fam}")
    table(fam, 'auto, warm ms (strategy)', lambda m: '' if m is None else (m['status'] if m['status'] != 'ok' else f"{fmt(m['auto'])} {m['strat']}"))
    table(fam, 'regret = auto / best of ours', lambda m: '' if m is None or m['status'] != 'ok' else f"{m['regret']:.2f}")
    table(fam, 'speedup vs best Python route', lambda m: '' if m is None or m.get('vs_py') is None else f"{m['vs_py']:.2f}")
    table(fam, 'speedup vs best Python route, auto without MKL', lambda m: '' if m is None or m.get('vs_py_nomkl') is None else f"{m['vs_py_nomkl']:.2f}")
    table(fam, 'auto err_u (sampled)', lambda m: '' if m is None or m['status'] != 'ok' or m['err'] is None else f"{m['err']:.2f}")
# summary
def geo(v): v = [x for x in v if x and x > 0]; return math.exp(sum(map(math.log, v)) / len(v)) if v else None
md.append("\n## summary\n\n| workload | cases | auto regret geo-mean | worst regret | share regret<=1.10 | speedup vs Python geo-mean | share faster than Python | without MKL: geo-mean | share faster |\n|---|---|---|---|---|---|---|---|---|")
for fam, d in data.items():
    ok = [m for m in d.values() if m['status'] == 'ok']
    rg = [m['regret'] for m in ok]; sp = [m['vs_py'] for m in ok if m.get('vs_py')]; sn = [m['vs_py_nomkl'] for m in ok if m.get('vs_py_nomkl')]
    md.append(f"| {fam} | {len(d)} ({len(ok)} ok) | {geo(rg):.3f} | {max(rg):.2f} | {sum(x <= 1.10 for x in rg)/len(rg):.0%} | {geo(sp) or 0:.2f} | {sum(x > 1 for x in sp)/max(1,len(sp)):.0%} | {geo(sn) or 0:.2f} | {sum(x > 1 for x in sn)/max(1,len(sn)):.0%} |")
open(out + '.md', 'w').write("\n".join(md) + "\n")
print("\n".join(md[-6:]))
