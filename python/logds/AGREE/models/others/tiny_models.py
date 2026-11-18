"""Tiny, constant-time route pickers trained on the SMALL instances only, scored on held-out splits 7/8/9 (by base case).
  ODT   : oblivious lookup table (perfect-hash style): key = (class, half-decade of dflops, decade of density) -> route counts; nearest filled cell of the class if empty.
  INT8  : multinomial linear model on 7 macro features, weights and inputs quantised to int8, int32 dot products (what an AVX2 maddubs kernel computes).
  PLG   : piecewise-linear gateway: per (class, route) a hinge-basis regression of log(time) on log10(dflops) (+ density, out_cells), argmin over the available routes.
Labels/targets are MEASURED times (table), inputs structural features. Score = table time of the pick / best table time; ForeSum = the B3 pick on the same cases."""
import csv, math, sys, collections
import numpy as np
from sklearn.linear_model import LogisticRegression

SMALL = float(sys.argv[1]) if len(sys.argv) > 1 else 1e7
TABLE = sys.argv[2] if len(sys.argv) > 2 else 'table_thin_v3.csv'
FAMS = ['batched', 'chain3', 'star', 'triangle', 'outer2']
feat = {}; times = collections.defaultdict(dict)
for r in csv.DictReader(open(TABLE)):
    c = r['case']
    if r['status'] != 'ok' or c.startswith('cover.') or ':bwd' in c: continue
    if not (r['want'] == 'dense' or (r['want'] == 'any' and r['r.native'] == '1')) or 'stream' in r['route']: continue
    t = float(r['ms']); d = times[c]
    if r['route'] not in d or t < d[r['route']]: d[r['route']] = t
    if c not in feat:
        try: feat[c] = {k: float(r[k]) for k in ('dflops', 'anumel', 'out_cells', 'nnz', 'q.nops', 'q.ncontr', 'q.nbatch')}
        except ValueError: pass
def fam(c): return c.split('_')[0]
def lg(x, lo=1.0): return math.log10(max(x, lo))
def macro(c):
    f = feat[c]; dens = f['nnz'] / max(f['anumel'], 1.0)
    return lg(f['dflops']), lg(dens, 1e-6), lg(f['out_cells']), lg(f['nnz'])
def cases(p): return list(dict.fromkeys(r['case'] for r in csv.DictReader(open(p))))
fs = {}
for s in (7, 8, 9):
    for r in csv.DictReader(open(f'abl1c_B3/ab_studentok_class_{s}.csv')):
        try: fs[(s, r['case'])] = float(r['table_pick_ms'])
        except ValueError: pass

class ODT:
    def fit(self, tr):
        self.cell = collections.defaultdict(collections.Counter)
        for c in tr:
            self.cell[self.key(c)][min(times[c], key=times[c].get)] += 1
        self.byclass = collections.defaultdict(collections.Counter)
        for k, cnt in self.cell.items(): self.byclass[k[0]].update(cnt)
        return self
    def key(self, c):
        d, de, _, _ = macro(c); return (fam(c), int(round(2 * d)), int(round(de)))
    def pick(self, c):
        k = self.key(c); av = times[c]
        cnt = self.cell.get(k)
        if not cnt:   # nearest filled cell of the class (L1 over the bucket coordinates)
            cand = [(abs(k2[1] - k[1]) + abs(k2[2] - k[2]), k2) for k2 in self.cell if k2[0] == k[0]]
            cnt = self.cell[min(cand)[1]] if cand else self.byclass.get(k[0], collections.Counter())
        best = [(n, r) for r, n in cnt.items() if r in av]
        if best: return max(best)[1]
        return max(((self.byclass[k[0]].get(r, 0), r) for r in av))[1]

class Int8Lin:
    def vec(self, c): return [1.0 if fam(c) == F else 0.0 for F in FAMS] + list(macro(c))
    def fit(self, tr):
        X = np.array([self.vec(c) for c in tr]); y = [min(times[c], key=times[c].get) for c in tr]
        self.mu = X.mean(0); self.sd = X.std(0) + 1e-9
        m = LogisticRegression(max_iter=3000, C=10).fit((X - self.mu) / self.sd, y)
        self.cls = list(m.classes_); W = np.vstack([m.coef_, ]) if len(self.cls) > 2 else np.vstack([-m.coef_, m.coef_])
        b = m.intercept_ if len(self.cls) > 2 else np.array([-m.intercept_[0], m.intercept_[0]])
        self.sw = 127.0 / np.abs(W).max(); self.W = np.round(W * self.sw).astype(np.int32); self.sx = 127.0 / 4.0   # inputs clipped to +-4 sigma
        self.b = np.round(b * self.sw * self.sx).astype(np.int32)
        return self
    def pick(self, c):
        x = np.clip(np.round(((np.array(self.vec(c)) - self.mu) / self.sd) * self.sx), -127, 127).astype(np.int32)
        s = self.W @ x + self.b; av = times[c]
        cand = [(s[i], r) for i, r in enumerate(self.cls) if r in av]
        return max(cand)[1] if cand else min(av, key=av.get)

KNOTS = [1, 2, 3, 4, 5, 6, 7, 8]
class PLG:
    def basis(self, c):
        d, de, oc, _ = macro(c); return [1.0, d, de, oc] + [max(0.0, d - k) for k in KNOTS]
    def fit(self, tr):
        self.m = {}; self.default = {}
        byc = collections.defaultdict(list)
        for c in tr: byc[fam(c)].append(c)
        for F, cs in byc.items():
            self.default[F] = collections.Counter(min(times[c], key=times[c].get) for c in cs).most_common(1)[0][0]
            routes = {r for c in cs for r in times[c]}
            for r in routes:
                pts = [c for c in cs if r in times[c]]
                if len(pts) < 6: continue
                A = np.array([self.basis(c) for c in pts]); y = np.log(np.array([times[c][r] for c in pts]))
                lam = 1e-2 * np.eye(A.shape[1]); lam[0, 0] = 0
                self.m[(F, r)] = np.linalg.solve(A.T @ A + lam, A.T @ y)
        return self
    def pick(self, c):
        F = fam(c); av = times[c]; b = self.basis(c)
        cand = [(float(np.dot(w, b)), r) for (F2, r), w in self.m.items() if F2 == F and r in av]
        return min(cand)[1] if cand else (self.default.get(F) if self.default.get(F) in av else min(av, key=av.get))

models = {'ODT (lookup)': ODT, 'INT8 linear': Int8Lin, 'PLG (piecewise-linear)': PLG}
res = collections.defaultdict(list); fsr = []; per = collections.defaultdict(lambda: collections.defaultdict(list))
for S in (7, 8, 9):
    tr = [c for c in cases(f'splitsB/abl_train_{S}.csv') if c in feat and c in times and feat[c]['dflops'] <= SMALL]
    te = [c for c in cases(f'splitsB/abl_test_{S}.csv') if c in feat and c in times and feat[c]['dflops'] <= SMALL]
    for n, M in models.items():
        m = M().fit(tr)
        for c in te:
            p = m.pick(c); v = times[c][p] / min(times[c].values()); res[n].append(v); per[n][fam(c)].append(v)
    for c in te:
        if (S, c) in fs and fs[(S, c)] > 0:
            v = fs[(S, c)] / min(times[c].values()); fsr.append(v); per['ForeSum'][fam(c)].append(v)
def rep(n, v):
    v = np.array(v); return '%-24s n=%3d  geomean pick/best %.3f | within 1.25x %3.0f%% | >2x %4.1f%% | worst x%.1f' % (n, len(v), math.exp(np.mean(np.log(v))), 100 * np.mean(v <= 1.25), 100 * np.mean(v > 2), v.max())
print('small = dflops <= %g, table %s' % (SMALL, TABLE))
print(rep('ForeSum (B3)', fsr))
for n in models: print(rep(n, res[n]))
print('per class geomean pick/best:  ' + '  '.join('%s' % F for F in FAMS))
for n in ['ForeSum'] + list(models):
    print('  %-24s' % n + '  '.join('%.2f' % math.exp(np.mean(np.log(per[n][F]))) if per[n][F] else ' -- ' for F in FAMS))
