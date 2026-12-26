#!/usr/bin/env python3
"""fit_gateway.py TABLE.csv OUT_PREFIX [--train CASES.csv ...] [--test CASES.csv] [--small 1e7]
Piecewise-linear gateway for SMALL instances (the cases where the ~17 us ForeSum decision costs more than the computation).
Per query class (family prefix of the case: batched chain3 outer2 star triangle) and per route, a regression of log(ms) on
    1, d, relu(d-1) .. relu(d-8), de, oc, ns, nd          d = log10 dflops, de = log10 density (sparse nnz / anumel), oc = log10 out_cells, ns / nd = number of sparse / dense operands
fitted by ridge on the small cases of the TRAIN split only (dflops <= --small).  The d part is piecewise linear with knots 1..8, so it is exported as 9 segments (slope, intercept) of unit width:
    score_r(x) = slope_r[seg]*d + icpt_r[seg] + wde_r*de + woc_r*oc + wns_r*ns + wnd_r*nd,   seg = clamp(int(d), 0, 8)         (the C++ gateway evaluates this over all routes of the class in one SIMD pass)
The pick is the route with the smallest score among the routes that apply.  Output file (read by experts::Gateway::load):
    gateway 1
    class <outer2|batched|chain3|star|triangle> <nroutes>
    route <name> <slope0> <icpt0> ... <slope8> <icpt8> <wde> <woc> <wns> <wnd>
With --test the script also scores the held-out cases of that split (table time of the pick / best table time) and writes OUT_PREFIX.picks.csv (case, class, pick, score vector of the routes)."""
import sys, math, collections, argparse
import numpy as np, pandas as pd
ap = argparse.ArgumentParser(); ap.add_argument('table'); ap.add_argument('out'); ap.add_argument('--train'); ap.add_argument('--test'); ap.add_argument('--small', type=float, default=1e7); ap.add_argument('--dump-scores')
ap.add_argument('--phase', choices=['fwd', 'bwd'], default='fwd', help='fit the gateway of ONE direction only: its rows, its classes (backward einsums are a different query population, not paired with the forward ones)')
ap.add_argument('--classes', help='TSV case<TAB>class<TAB>nin written by `tune_routes classes <cases_dir>`: the query class the decision sees (needed for --phase bwd; the family prefix of the case name is not the class of its gradient)')
a = ap.parse_args()
t = pd.read_csv(a.table, low_memory=False)
t = t[(t.status == 'ok') & (~t.case.str.startswith('cover.')) & (t.bwd == (1 if a.phase == 'bwd' else 0)) & (t.opat == 0) & (~t.route.str.contains('stream'))]   # opat: pattern-output requests do not use the gateway
t = t[(t.want == 'dense') | ((t.want == 'any') & (t['r.native'] == 1))]
t = t.sort_values('ms').drop_duplicates(['case', 'route'])
FAM = {'batched', 'chain3', 'star', 'triangle', 'outer2'}
if a.classes:
    cl = pd.read_csv(a.classes, sep='\t', names=['case', 'cls', 'nin']).drop_duplicates('case').set_index('cls' if False else 'case').cls
    t['fam'] = t.case.map(cl).fillna('other')
else:
    t['fam'] = t.case.str.split('_').str[0]
t = t[t.fam.isin(FAM)]
t['base'] = t.case.str.split(':').str[0].str.split('@').str[0]   # a gradient case (X:bwdN) belongs to the base case of its forward query
KN = list(range(1, 9)); NSEG = 9
def feats(r):   # r: a row (or Series) with dflops anumel out_cells nnz nsp nde
    d = math.log10(max(r['dflops'], 1.0)); nnzs = r['nnz'] if r['nsp'] > 0 else 0.0
    de = math.log10(max(nnzs / max(r['anumel'], 1.0), 1e-6)); oc = math.log10(max(r['out_cells'], 1.0))
    return d, de, oc, float(r['nsp']), float(r['nde'])
cf = t.groupby('case').first()[['dflops', 'anumel', 'out_cells', 'nnz', 'nsp', 'nde', 'fam', 'base']]
F = {c: feats(r) for c, r in cf.iterrows()}
def basis(c):
    d, de, oc, ns, nd = F[c]; return [1.0, d] + [max(0.0, d - k) for k in KN] + [de, oc, ns, nd]
times = collections.defaultdict(dict)
for c, r, m in zip(t.case, t.route, t.ms): times[c][r] = m
def load_cases(p): return {c.split(':')[0].split('@')[0] for c in pd.read_csv(p, usecols=['case']).case} if p else None      # the base cases of a split (cf.base)
def fit(train_bases):
    tr = [c for c in times if cf.base[c] in train_bases and cf.dflops[c] <= a.small]
    byf = collections.defaultdict(list)
    for c in tr: byf[cf.fam[c]].append(c)
    model = {}
    for f, cs in byf.items():
        routes = {r for c in cs for r in times[c]}
        for r in sorted(routes):
            pts = [c for c in cs if r in times[c]]
            if len(pts) < 6: continue
            A = np.array([basis(c) for c in pts]); y = np.log(np.array([times[c][r] for c in pts]))
            lam = 1e-2 * np.eye(A.shape[1]); lam[0, 0] = 0
            model[(f, r)] = np.linalg.solve(A.T @ A + lam, A.T @ y)
    return model
def export(model, path):
    cls = collections.defaultdict(list)
    for (f, r), w in sorted(model.items()): cls[f].append((r, w))
    with open(path, 'w') as o:
        o.write('gateway 1\n')
        for f, rs in cls.items():
            o.write(f'class {f} {len(rs)}\n')
            for r, w in rs:
                hing = w[2:2 + len(KN)]; seg = []
                for s in range(NSEG):
                    act = [i for i, k in enumerate(KN) if k <= s]      # hinges active in segment s (d >= knot)
                    seg.append((w[1] + sum(hing[i] for i in act), w[0] - sum(hing[i] * KN[i] for i in act)))
                o.write(f'route {r} ' + ' '.join(f'{x:.9g} {y:.9g}' for x, y in seg) + ' ' + ' '.join(f'{x:.9g}' for x in w[2 + len(KN):]) + '\n')
def score(model, c):
    d, de, oc, ns, nd = F[c]; b = basis(c); f = cf.fam[c]
    return {r: float(np.dot(w, b)) for (f2, r), w in model.items() if f2 == f and r in times[c]}
if a.train:
    model = fit(load_cases(a.train))
else:
    model = fit(set(cf.base))
export(model, a.out + '.txt')
print('exported', len({f for f, _ in model}), 'classes,', len(model), 'routes ->', a.out + '.txt')
if a.test:
    te = load_cases(a.test); rows = []; ratios = []
    for c in times:
        if cf.base[c] not in te or cf.dflops[c] > a.small: continue
        sc = score(model, c)
        if not sc: continue
        pick = min(sc, key=sc.get); ratios.append(times[c][pick] / min(times[c].values())); rows.append((c, cf.fam[c], pick, sc[pick]))
    v = np.array(ratios); print('held-out small cases %d: geomean pick/best %.3f  >2x %.1f%%' % (len(v), math.exp(np.log(v).mean()), 100 * (v > 2).mean()))
    pd.DataFrame(rows, columns=['case', 'class', 'pick', 'score']).to_csv(a.out + '.picks.csv', index=False)
    if a.dump_scores:   # every (case, route) score of the held-out small cases: what `tune_routes gateway-scores` must reproduce
        pd.DataFrame([(c, r, v) for c in times if cf.base[c] in te and cf.dflops[c] <= a.small for r, v in score(model, c).items()], columns=['case', 'route', 'score']).to_csv(a.dump_scores, index=False)
