#!/usr/bin/env python
"""Basis-function calibration of the cost model on a small replay suite.

T(x) = a0 + sum over loop calls [ ((a1*T_core)^PO + (a2*T_stream + a3*T_gather)^PO)^(1/PO) + a4*T_start ]

 * the physical terms T_* are the model's own (measured-profile) terms; the alphas are what one
   machine's state adds on top: a0 fixed dispatch / timer floor (ns), a1 port contention + clock,
   a2 stream sharing / prefetch, a3 MLP / page walks, a4 start-latency exposure.
 * alphas >= 0, shrunk toward 1 (a0 toward 0): with few points the fit stays near the physical model.
 * regimes: the knees of the machine's own latency curve (steepest log-log jumps) give tier boundaries,
   smooth logistic gates blend the per-tier alphas (partition of unity, no hardcoded sizes).
 * kernel mode switches / cliffs the gates miss: depth-2 model tree on (log2 ws, log2 core/memory ratio),
   each leaf a shrunk 5-alpha fit.
Usage: calibrate_replay.py <rec_a.json,...> <rec_b.json,...> [--n 18]   (recordings from LOGDS_DUMP_TERMS)
"""
import json, math, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from scipy.optimize import least_squares
import cost_terms as ct

PO = ct.P_OVERLAP
LAM, LAM0, A_MAX = float(os.environ.get("REP_LAM", 0.05)), float(os.environ.get("REP_LAM0", 0.02)), 8.0          # shrinkage toward alpha = 1 (a0 -> 0); upper bound keeps a bad point from running away


def load(paths):
    cases = {}
    for p in paths:
        for r in json.load(open(p)):
            k = (p.split('rec2_')[-1].split('_')[0],) + tuple(r['case'][1:]); d = cases.setdefault(k, dict(calls=[]))
            if r['case'][0] == 'derived': d['calls'].append((r['l1'], r['seq'], r['row'], r['st'], r['pred'], r['ws']))
            elif r['case'][0] == 'final': d['final'] = r['final']; d['y'] = r['y']
    out = {}
    for k, d in cases.items():
        if 'final' in d and d['calls'] and d['final'] > 0 and d['y'] > 0:
            c = np.array(d['calls']); den = c[:, 4].sum() or 1.0
            out[k] = dict(c=c[:, :4], scale=d['final'] / den, y=d['y'], ws=max(1.0, c[:, 5].max()), base=d['final'])
    return out


def knees(curve, k=2, sep=3):
    """tier boundaries from the machine's own latency curve: steepest d log L / d log span (centred over 2 grid steps)."""
    xs = sorted(curve); lx = np.array(xs, float) if max(xs) < 100 else np.log2(xs); ly = np.log2([curve[x] for x in xs]); g = []
    for i in range(1, len(xs) - 1): g.append((abs((ly[i + 1] - ly[i - 1]) / (lx[i + 1] - lx[i - 1])), lx[i]))
    g.sort(reverse=True); pick = []
    for s, x in g:
        if all(abs(x - p) >= sep for p in pick): pick.append(x)
        if len(pick) == k: break
    return sorted(pick)


def gates(x, ks, w=0.6):
    """partition-of-unity logistic weights over len(ks)+1 tiers at log2 span x."""
    s = [1 / (1 + math.exp(-(x - kk) / w)) for kk in ks]; g = [1 - s[0]] + [s[i - 1] - s[i] for i in range(1, len(s))] + [s[-1]]
    return np.array(g)


def predict(d, a):
    a0, a1, a2, a3, a4 = a; t = a0 * 1e3
    for l1, seq, row, st in d['c']: t += math.sqrt((a1 * l1) ** 2 + (a2 * seq + a3 * row) ** 2) if PO == 2 else ((a1 * l1) ** PO + (a2 * seq + a3 * row) ** PO) ** (1 / PO)
    for l1, seq, row, st in d['c']: t += a4 * st
    base = sum(math.sqrt(l ** 2 + (s + r) ** 2) + st for l, s, r, st in d['c'])
    return d['scale'] * t if base > 0 else d['base']


def fit_alphas(ds, ntier=1, ks=None, lam=LAM):
    """ds: list of cases; returns (ntier,5) alphas minimising the log-ratio error + shrinkage."""
    G = np.array([gates(math.log2(d['ws']), ks) if ntier > 1 else np.ones(1) for d in ds]); y = np.array([d['y'] for d in ds])
    x0 = np.tile([0, 1, 1, 1, 1.0], ntier)

    def res(x):
        A = x.reshape(ntier, 5); r = [math.log(max(predict(d, G[i] @ A), 1e-6) / d['y']) for i, d in enumerate(ds)]
        pri = np.concatenate([[math.sqrt(LAM0) * A[t, 0]] + list(math.sqrt(lam) * (A[t, 1:] - 1)) for t in range(ntier)])
        return np.concatenate([r, pri])
    lo = np.zeros(5 * ntier); hi = np.tile([20, A_MAX, A_MAX, A_MAX, A_MAX], ntier)
    return least_squares(res, x0, bounds=(lo, hi), loss='soft_l1', f_scale=0.3, max_nfev=200).x.reshape(ntier, 5)


class Model:
    def __init__(self, kind, ds, ks=None, depth=2, min_leaf=6):
        self.kind, self.ks = kind, ks
        if kind == 'base': self.A = np.array([[0, 1, 1, 1, 1.0]])
        elif kind == 'global': self.A = fit_alphas(ds)
        elif kind == 'gated': self.A = fit_alphas(ds, len(ks) + 1, ks)
        elif kind == 'tree': self.tree = self._grow(ds, depth, min_leaf)

    def feat(self, d):
        l1 = d['c'][:, 0].sum(); m = (d['c'][:, 1] + d['c'][:, 2]).sum() + 1e-9
        return (math.log2(d['ws']), math.log2((l1 + 1e-9) / m))

    def _grow(self, ds, depth, min_leaf):
        A = fit_alphas(ds); err = lambda D, a: sum(abs(math.log(predict(d, a[0]) / d['y'])) for d in D)
        node = dict(A=A, loss=err(ds, A))
        if depth == 0 or len(ds) < 2 * min_leaf: return node
        F = np.array([self.feat(d) for d in ds]); best = None
        for f in (0, 1):
            for q in np.quantile(F[:, f], [.2, .35, .5, .65, .8]):
                L = [d for d, v in zip(ds, F[:, f]) if v <= q]; R = [d for d, v in zip(ds, F[:, f]) if v > q]
                if len(L) < min_leaf or len(R) < min_leaf: continue
                aL, aR = fit_alphas(L), fit_alphas(R); loss = err(L, aL) + err(R, aR)
                if best is None or loss < best[0]: best = (loss, f, q, L, R)
        if best is None or best[0] > 0.9 * node['loss']: return node       # a split must earn its extra alphas
        _, f, q, L, R = best; node.update(f=f, q=q, lo=self._grow(L, depth - 1, min_leaf), hi=self._grow(R, depth - 1, min_leaf)); return node

    def __call__(self, d):
        if self.kind == 'tree':
            n = self.tree
            while 'f' in n: n = n['lo'] if self.feat(d)[n['f']] <= n['q'] else n['hi']
            return predict(d, n['A'][0])
        g = gates(math.log2(d['ws']), self.ks) if self.kind == 'gated' else np.ones(1)
        return predict(d, g @ self.A)


def suite(cases, n):
    """n replay points by farthest-point sampling in (log ws, core share, gather share): spans the regimes of this machine."""
    keys = sorted(cases)

    def f(k):
        d = cases[k]; l1 = d['c'][:, 0].sum(); s = d['c'][:, 1].sum(); r = d['c'][:, 2].sum(); t = l1 + s + r + 1e-9
        return np.array([math.log2(d['ws']) / 4, 2 * l1 / t, 2 * r / t, math.log2(d['base']) / 4])
    F = np.array([f(k) for k in keys]); pick = [int(np.argmax(F[:, 0]))]
    dist = np.linalg.norm(F - F[pick[0]], axis=1)
    while len(pick) < min(n, len(keys)): i = int(np.argmax(dist)); pick.append(i); dist = np.minimum(dist, np.linalg.norm(F - F[i], axis=1))
    return [keys[i] for i in pick]


def stats(model, cases, keys):
    e = np.array([abs(model(cases[k]) / cases[k]['y'] - 1) for k in keys]); return 100 * np.median(e), 100 * e.max(), int((e > .25).sum()), len(e)


if __name__ == '__main__':
    args = [a for a in sys.argv[1:] if not a.startswith('--')]; n = int(sys.argv[sys.argv.index('--n') + 1]) if '--n' in sys.argv else 18
    if '--n' in sys.argv: args.remove(str(n))
    conf = sys.argv[sys.argv.index('--conf') + 1] if '--conf' in sys.argv else '/home/claude/agree/config/machine.conf'
    if '--conf' in sys.argv: args.remove(conf)
    m = ct.read_machine(conf); ks = knees(m['latp4k'] or m['lat'], 2)
    print('knees from the latency curve: %s' % ', '.join('%.0f KiB' % (2 ** k / 1024) for k in ks))
    A, B = load(args[0].split(',')), load(args[1].split(',')); common = sorted(set(A) & set(B)); A = {k: A[k] for k in common}; B = {k: B[k] for k in common}
    print('cases:', len(common), ' replay suite:', n)
    for tn, tr, te in (('session 1 -> 2', A, B), ('session 2 -> 1', B, A)):
        S = suite(tr, n); rest = [k for k in common if k not in S]; ds = [tr[k] for k in S]
        print('== replay suite from', tn)
        for kind in ('base', 'global', 'gated', 'tree'):
            mod = Model(kind, ds, ks); a = stats(mod, tr, S); b = stats(mod, te, rest)
            print('  %-7s train %5.1f%% / %6.1f%% (>25%%: %2d)   held-out other session %5.1f%% / %6.1f%% (>25%%: %2d of %d)' % ((kind,) + a[:3] + b))
            if kind == 'global': print('          alphas', np.round(mod.A[0], 2))
            if kind == 'gated': print('          alphas per tier', [list(np.round(r, 2)) for r in mod.A])
