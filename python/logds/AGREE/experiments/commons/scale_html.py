#!/usr/bin/env python3
"""Builds the scalability report page from scale_report.py's json: one section per workload, each with the tables
   auto time (+ chosen strategy), regret vs the best of our routes, speedup vs the best Python route, sampled error;
   rows = (tensor rank, dimension size n), columns = density.   Usage: scale_html.py rep.json out.html"""
import json, sys, math, html
d = json.load(open(sys.argv[1])); out = sys.argv[2]
ORDER = ['ttm', 'ss', 'mttkrp', 'batched', 'chain3', 'star', 'triangle', 'outer2']
EQ = {'ttm': 'S[a..,k] x D[k,r] (sparse tensor times dense matrix, SpMM shape)', 'ss': 'S x S (sparse by sparse)', 'mttkrp': 'mode-0 MTTKRP: S[i,j,k] x D[j,r] x D[k,r]',
      'batched': 'batched matmul: S[b..,i,k] x D[b..,k,j]', 'chain3': 'S[a..,g] x D[g,y] x D[y,z]', 'star': 'three sparse tensors sharing s and e.. , summed to s',
      'triangle': 'ij.., jk.., ki.. -> (triangle count over a block-diagonal)', 'outer2': 'outer products of sparse vectors / matrices'}
def geo(v):
    v = [x for x in v if x and x > 0]; return math.exp(sum(map(math.log, v)) / len(v)) if v else None
def fmt_ms(x):
    return f"{x:.3g}"
def cls_regret(r):
    return 'g0' if r <= 1.10 else 'g1' if r <= 1.5 else 'g2' if r <= 2.5 else 'g3'
def cls_speed(s):
    return 's3' if s >= 2 else 's2' if s >= 1.1 else 's1' if s >= 0.9 else 'b1' if s >= 0.5 else 'b2'
dens = sorted({m['density'] for l in d.values() for m in l})
def table(fam, title, note, cell):
    rows = sorted({(m['rank'], m['n']) for m in d[fam]}); idx = {(m['rank'], m['n'], m['density']): m for m in d[fam]}
    h = f'<div class="tw"><table><caption>{html.escape(title)}<span>{html.escape(note)}</span></caption><thead><tr><th>rank</th><th>n</th>' + ''.join(f'<th>{x:g}</th>' for x in dens) + '</tr></thead><tbody>'
    last = None
    for rk, n in rows:
        h += f'<tr class="{"first" if rk != last else ""}"><th>{rk if rk != last else ""}</th><th>{n}</th>'; last = rk
        for x in dens:
            m = idx.get((rk, n, x)); c, k = cell(m) if m else ('', '')
            h += f'<td class="{k}">{c}</td>'
        h += '</tr>'
    return h + '</tbody></table></div>'
sections = []; summary = []
for fam in [f for f in ORDER if f in d]:
    L = d[fam]; ok = [m for m in L if m['status'] == 'ok']
    rg = [m['regret'] for m in ok]; sp = [m['vs_py'] for m in ok if m.get('vs_py')]; sn = [m['vs_py_nomkl'] for m in ok if m.get('vs_py_nomkl')]
    summary.append((fam, len(L), geo(rg), max(rg), sum(x <= 1.10 for x in rg) / len(rg), geo(sp), sum(x > 1 for x in sp) / max(1, len(sp)), geo(sn)))
    t1 = table(fam, 'auto time, ms', 'letter = route chosen: J join, D dense, M MKL SpMM, G GEMM, T tiled', lambda m: ('', '') if m['status'] != 'ok' else (f"{fmt_ms(m['auto'])} <b>{m['strat']}</b>", ''))
    t2 = table(fam, 'regret', 'auto time / best time among our routes (1.00 = auto picked the best)', lambda m: ('', '') if m['status'] != 'ok' else (f"{m['regret']:.2f}", cls_regret(m['regret'])))
    t3 = table(fam, 'speed vs best Python route', 'best of torch CSR / torch dense / scipy CSR, divided by auto; above 1 = ours faster', lambda m: ('', '') if m.get('vs_py') is None else (f"{m['vs_py']:.2f}", cls_speed(m['vs_py'])))
    t4 = table(fam, 'error of auto', 'worst sampled error, units of u times the sum of absolute terms (u = 6e-8)', lambda m: ('', '') if m['status'] != 'ok' or m.get('err') is None else (f"{m['err']:.2f}", ''))
    sections.append(f'<section id="{fam}"><h2>{fam}</h2><p class="eq">{html.escape(EQ.get(fam, ""))}</p><div class="grid">{t1}{t2}{t3}{t4}</div></section>')
srows = ''.join(f'<tr><th>{f}</th><td>{n}</td><td>{g:.2f}</td><td>{w:.1f}</td><td>{p:.0%}</td><td class="{cls_speed(s)}">{s:.2f}</td><td>{fa:.0%}</td><td class="{cls_speed(sn) if sn else ''}">{f"{sn:.2f}" if sn else "n/a"}</td></tr>' for f, n, g, w, p, s, fa, sn in summary)
page = open(sys.argv[3]).read() if len(sys.argv) > 3 else ''
doc = TEMPLATE = None
tpl = open(__file__.replace('scale_html.py', 'scale_html_template.html')).read()
open(out, 'w').write(tpl.replace('@@SUMMARY@@', srows).replace('@@SECTIONS@@', '\n'.join(sections)).replace('@@NAV@@', ''.join(f'<a href="#{f}">{f}</a>' for f in ORDER if f in d)))
print('wrote', out)
