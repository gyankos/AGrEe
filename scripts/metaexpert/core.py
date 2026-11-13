"""Dual-head runtime expert f(x, a) -> (m, b): log-median and positive Laplace scale of the log-time y = ln t.

Formulation (adjusted from the proposal, every adjustment is deliberate):
  * y = ln t (t in ms). f returns m (log-median) and b > 0, the Laplace scale of y:  p(y|x,a) = exp(-|y-m|/b) / (2b).
    NLL(y) = ln(2b) + |y-m|/b  (the minimiser of E|y-m|/b + ln b is b = E|y-m|).
  * MAD of y is  q = ln2 * b  (not b: for a Laplace law median(|y-m|) = b ln 2).  Time-space quantities follow from the central half-interval
    [X e^-q, X e^q], X = exp(m):   MAD_t ~ X sinh(q),  sigma = 1.4826 * X * sinh(q)  (the project's robust sigma, bench_common.SCALE_MAD).
  * Estimate  T_hat = X + k * sigma,  k in [0, 1] (k=0: expected runtime).  Conservative bound U = X + sqrt(2) * sigma (only for rank='upper' / policy='conservative').
  * SPEED-FIRST (default): the pick is always the fastest predicted median among the candidates whose relative jitter sigma/X <= eta_max; the ranking loss acts on the MEDIANS (rank='median'); the 4-state verdict only reports confidence.
  * Ranking loss on the ground-truth winning pairs W (verdict(): effect size >= 2 AND |dX| > AT + RT * min X):
        hinge( log(U_l + AT) - log(U_w + AT) - log(1 + RT) )  -- the margin AT + RT*min is RELATIVE (log space), so it is invariant to the unit of t except through the absolute floor AT.
  * Conservative policy (policy='conservative'): rank candidates by U; a1, a2 = best two.  consistent = effect size(a1, a2) >= ES (pooled sigma); big = |dX| > AT + RT*min X.
        consistent & big      -> CLEAR_WINNER, a1                  (consistency implies U-order == median-order, see tests)
        not big               -> COMPARABLE, the most stable (argmin sigma) of {a1, a2}  (tie='set': of every candidate indistinguishable from a1)
        big & not consistent  -> INCONCLUSIVE, fallback a2 (inconclusive='a2' | 'a1' | 'median')
  * ONLY the measured distribution matters: nothing here is tied to CART; `Model` is any object with fit(ds) / predict(X, a) -> (m, b).
"""
from __future__ import annotations
import math
import numpy as np

SCALE_MAD = 1.4826
SQRT2 = math.sqrt(2.0)
LN2 = math.log(2.0)
CLEAR_WINNER, COMPARABLE_NEGLIGIBLE, COMPARABLE_NOISE, INCONCLUSIVE, SINGLE_VALID, FALLBACK_ALL_NOISY = 0, 1, 2, 3, 4, 5      # same order as the C++ enum experts::DhStatus
COMPARABLE = COMPARABLE_NOISE
STATUS_NAMES = ('clear_winner', 'comparable_negligible', 'comparable_noise', 'inconclusive_high_variance', 'single_valid', 'fallback_all_noisy')
__all__ = ['SCALE_MAD', 'CLEAR_WINNER', 'COMPARABLE', 'COMPARABLE_NEGLIGIBLE', 'COMPARABLE_NOISE', 'SINGLE_VALID', 'FALLBACK_ALL_NOISY', 'INCONCLUSIVE', 'STATUS_NAMES', 'laplace_nll_np', 'stats_from_head', 'decide', 'decide_stats', 'truth_verdict',
           'build_pairs', 'TorchDualHead', 'TwoStageModel', 'FunctionModel', 'evaluate']


# ----------------------------------------------------------------------------------------------------------------------------------------------- statistics
def laplace_nll_np(y, m, b):
    return np.log(2.0 * b) + np.abs(y - m) / b


def stats_from_head(m, b):
    """(median X, sigma, U) in time space from the head outputs (log-median m, Laplace scale b)."""
    m = np.asarray(m, float); b = np.asarray(b, float)
    X = np.exp(np.minimum(m, 50.0)); q = np.minimum(LN2 * b, 20.0)
    sigma = SCALE_MAD * X * np.sinh(q)
    return X, sigma, X + SQRT2 * sigma


def truth_verdict(med_a, mad_a, med_b, mad_b, at_ms=0.002, rt=0.05, es_thr=2.0):
    """Identical to scripts/bench_common.verdict (kept local so this package has no import side effects; a test asserts equality). Returns 'A' | 'B' | 'comparable-noise' | 'comparable-negligible' | 'inconclusive'."""
    sa, sb = SCALE_MAD * mad_a, SCALE_MAD * mad_b
    sp = math.sqrt((sa * sa + sb * sb) / 2)
    d = abs(med_a - med_b)
    consistent = (d > 0) if sp == 0 else d / sp >= es_thr
    big = d > at_ms + rt * min(med_a, med_b)
    if consistent and big: return 'A' if med_a < med_b else 'B'
    if consistent: return 'comparable-negligible'
    return 'inconclusive' if big else 'comparable-noise'


def decide_stats(X, sigma, at=0.002, rt=0.05, es=2.0, k=0.0, policy='speed', eta_max=0.5, tie='pair', inconclusive='a2'):
    """Policy on time-space statistics of ONE query's candidates (arrays of length K). Returns (pick index, status, t_hat, (a1, a2)).
    policy='speed' (default, speed-first): drop candidates with relative jitter sigma/X > eta_max (none left -> the least jittery one); a1 = argmin X, a2 = next fastest valid; ALWAYS commit to a1;
        the 4-state verdict on (a1, a2) only reports confidence:  effect size >= es & |dX| > T_prac -> CLEAR_WINNER | effect size >= es only -> COMPARABLE_NEGLIGIBLE | neither -> COMPARABLE_NOISE | |dX| > T_prac only -> INCONCLUSIVE.
    policy='conservative': rank by U = X + sqrt2 sigma; clear -> a1; not big -> the most stable of {a1, a2} (tie='set': of all candidates indistinguishable from a1); big & noisy -> a2 / a1 / lowest median (`inconclusive`)."""
    X = np.asarray(X, float); sigma = np.asarray(sigma, float); K = len(X)
    def verdict(i, j):
        d = abs(X[i] - X[j]); sp = math.sqrt((sigma[i] ** 2 + sigma[j] ** 2) / 2); cons = (d > 0) if sp == 0 else d / sp >= es; big = d > at + rt * min(X[i], X[j]); return cons, big
    if policy == 'speed':
        rel = sigma / np.maximum(X, 1e-300); valid = np.flatnonzero(rel <= eta_max)
        if len(valid) == 0:
            a1 = int(np.argmin(rel)); rest = np.array([i for i in range(K) if i != a1], int); valid = np.append(rest, a1)
        a1 = int(valid[np.argmin(X[valid])]) if len(valid) else 0
        fallback = bool(rel[a1] > eta_max)
        if fallback: a1 = int(np.argmin(rel)); rest = np.array([i for i in range(K) if i != a1], int)    # fallback: a1 is the least jittery, a2 the fastest of the others
        else: rest = valid[valid != a1]
        t_hat = float(X[a1] + k * sigma[a1])
        if fallback or len(rest) == 0: return a1, (FALLBACK_ALL_NOISY if fallback else SINGLE_VALID), t_hat, (a1, int(rest[np.argmin(X[rest])]) if len(rest) else a1)
        a2 = int(rest[np.argmin(X[rest])]); cons, big = verdict(a1, a2)
        st = CLEAR_WINNER if cons and big else COMPARABLE_NEGLIGIBLE if cons else INCONCLUSIVE if big else COMPARABLE_NOISE
        return a1, st, t_hat, (a1, a2)
    U = X + SQRT2 * sigma; order = np.argsort(U, kind='stable'); a1 = int(order[0])
    if K == 1: return a1, SINGLE_VALID, float(X[a1] + k * sigma[a1]), (a1, a1)
    a2 = int(order[1]); cons, big = verdict(a1, a2)
    if cons and big: pick, st = a1, CLEAR_WINNER
    elif not big:
        st = COMPARABLE_NEGLIGIBLE if cons else COMPARABLE_NOISE
        cand = [c for c in range(K) if not _separated(X, sigma, a1, c, at, rt, es)] if tie == 'set' else [a1, a2]
        pick = min(cand, key=lambda c: (sigma[c], U[c]))
    else:
        st = INCONCLUSIVE; pick = a2 if inconclusive == 'a2' else a1 if inconclusive == 'a1' else int(np.argmin(X))
    return int(pick), st, float(X[pick] + k * sigma[pick]), (a1, a2)


def _separated(X, sigma, i, j, at, rt, es):
    if i == j: return False
    d = abs(X[i] - X[j]); sp = math.sqrt((sigma[i] ** 2 + sigma[j] ** 2) / 2)
    return ((d > 0) if sp == 0 else d / sp >= es) and d > at + rt * min(X[i], X[j])


def decide(m, b, **kw):
    X, sigma, _ = stats_from_head(m, b); return decide_stats(X, sigma, **kw)


# ----------------------------------------------------------------------------------------------------------------------------------------------- ground truth pairs
def build_pairs(ds, at=0.002, rt=0.05, es=2.0, max_per_group=200, seed=0):
    """Winning pairs W_k of every query: (cell_w, cell_l) with verdict(w, l) == w faster. Uses the per-cell median and raw MAD of the repeats (cnt==1 -> MAD 0, i.e. only the practical threshold + d>0 apply)."""
    rng = np.random.default_rng(seed); cells = ds.cells(); W, L = [], []
    for g, idx in ds.cells_by_group().items():
        med = cells['med'][idx]; mad = cells['mad'][idx]; K = len(idx)
        if K < 2: continue
        i, j = np.triu_indices(K, 1)
        d = np.abs(med[i] - med[j]); sp = SCALE_MAD * np.sqrt((mad[i] ** 2 + mad[j] ** 2) / 2)
        cons = np.where(sp == 0, d > 0, d / np.where(sp == 0, 1, sp) >= es); big = d > at + rt * np.minimum(med[i], med[j])
        w = cons & big; i, j = i[w], j[w]
        if len(i) > max_per_group: s = rng.choice(len(i), max_per_group, replace=False); i, j = i[s], j[s]
        fast = med[i] < med[j]; W.append(np.where(fast, idx[i], idx[j])); L.append(np.where(fast, idx[j], idx[i]))
    if not W: return np.zeros(0, int), np.zeros(0, int)
    return np.concatenate(W), np.concatenate(L)


# ----------------------------------------------------------------------------------------------------------------------------------------------- models
class FunctionModel:
    """Any callable f(X, a) -> (m, b) (e.g. an already trained network, an analytic model, an oracle): evaluation only."""
    def __init__(self, fn): self.fn = fn
    def fit(self, ds, **kw): return self
    def predict(self, X, a): return self.fn(X, a)


def _xform(X): return np.sign(X) * np.log1p(np.abs(X))


class TorchDualHead:
    """MLP with an action embedding and two heads (m, b); loss = Laplace NLL + beta * ranking hinge. Any torch nn.Module with forward(x, a) -> (m_raw, b_raw) can replace the default trunk via `net_factory(d, n_actions)`."""
    def __init__(self, hidden=(128, 128), emb=8, beta=1.0, rank='median', arch='embed', act='silu', epochs=60, batch=512, pair_batch=256, lr=2e-3, wd=1e-5, at=0.002, rt=0.05, es=2.0, seed=0, x_log=True, net_factory=None, verbose=False):
        self.__dict__.update(locals()); del self.__dict__['self']; self.net = None; self.history = []

    def _build(self, d, K):
        import torch.nn as nn
        if self.net_factory is not None: return self.net_factory(d, K)
        Act = {'silu': nn.SiLU, 'relu': nn.ReLU, 'tanh': nn.Tanh}[self.act]
        if self.arch == 'multihead':      # x -> shared trunk -> 2K outputs (K medians, K scales): ONE pass evaluates every action (the layout of the C++ speed-first sample)
            class Multi(nn.Module):
                def __init__(s, hidden):
                    super().__init__(); layers = []; w = d
                    for h in hidden: layers += [nn.Linear(w, h), Act()]; w = h
                    s.trunk = nn.Sequential(*layers); s.hm = nn.Linear(w, K); s.hb = nn.Linear(w, K)
                def forward(s, x, a):
                    z = s.trunk(x); i = a.unsqueeze(1); return s.hm(z).gather(1, i)[:, 0], s.hb(z).gather(1, i)[:, 0]
            return Multi(self.hidden)
        class Net(nn.Module):
            def __init__(s, hidden, emb):
                super().__init__(); s.emb = nn.Embedding(K + 1, emb); layers = []; w = d + emb
                for h in hidden: layers += [nn.Linear(w, h), Act()]; w = h
                s.trunk = nn.Sequential(*layers); s.hm = nn.Linear(w, 1); s.hb = nn.Linear(w, 1)
            def forward(s, x, a):
                import torch
                z = s.trunk(torch.cat([x, s.emb(a + 1)], 1)); return s.hm(z)[:, 0], s.hb(z)[:, 0]
        return Net(self.hidden, self.emb)

    def _prep(self, X): 
        Z = _xform(X) if self.x_log else np.asarray(X, float)
        return ((Z - self.mu) / self.sd).astype(np.float32)

    def _heads(self, x, a):
        import torch, torch.nn.functional as F
        mr, br = self.net(x, a); return self.ym + self.ys * mr, F.softplus(br) + 1e-3

    def fit(self, ds, **kw):
        import torch, torch.nn.functional as F
        torch.manual_seed(self.seed); rng = np.random.default_rng(self.seed)
        Z = _xform(ds.Xg) if self.x_log else ds.Xg; self.mu = Z.mean(0); self.sd = Z.std(0) + 1e-6
        Xg = torch.from_numpy(self._prep(ds.Xg)); y = np.log(np.maximum(ds.t, 1e-9)); self.ym = float(y.mean()); self.ys = float(y.std() + 1e-6)
        yt = torch.from_numpy(y.astype(np.float32)); rg = torch.from_numpy(ds.g.astype(np.int64)); ra = torch.from_numpy(ds.a.astype(np.int64))
        self.net = self._build(ds.Xg.shape[1], ds.n_actions); opt = torch.optim.AdamW(self.net.parameters(), lr=self.lr, weight_decay=self.wd)
        n = len(y); steps = self.epochs * max(1, math.ceil(n / self.batch)); sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=self.lr, total_steps=steps)
        cells = ds.cells(); Wc, Lc = build_pairs(ds, self.at, self.rt, self.es, seed=self.seed) if self.beta > 0 else (np.zeros(0, int), np.zeros(0, int))
        cg = torch.from_numpy(cells['g'].astype(np.int64)); ca = torch.from_numpy(cells['a'].astype(np.int64)); log_at = math.log(self.at); lm = math.log1p(self.rt); c = SQRT2 * SCALE_MAD
        def logU(x, a):      # rank='median': the log-median itself (speed-first, no jitter penalty); rank='upper': log of the conservative bound U
            m, b = self._heads(x, a)
            if self.rank == 'median': return m
            q = torch.clamp(LN2 * b, max=20.0); return m + torch.log1p(c * torch.sinh(q))
        self.net.train(); self.history = []
        for st in range(steps):
            idx = torch.from_numpy(rng.integers(0, n, min(self.batch, n)))
            m, b = self._heads(Xg[rg[idx]], ra[idx]); nll = (torch.log(2 * b) + (yt[idx] - m).abs() / b).mean(); loss = nll; rk = torch.zeros(())
            if len(Wc) and self.beta > 0:
                p = torch.from_numpy(rng.integers(0, len(Wc), min(self.pair_batch, len(Wc)))); w, l = torch.from_numpy(Wc)[p], torch.from_numpy(Lc)[p]
                uw = logU(Xg[cg[w]], ca[w]); ul = logU(Xg[cg[l]], ca[l])
                gap = torch.logaddexp(ul, torch.tensor(log_at)) - torch.logaddexp(uw, torch.tensor(log_at)); rk = F.relu(lm - gap).mean(); loss = nll + self.beta * rk
            opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(self.net.parameters(), 5.0); opt.step(); sched.step()
            if st % max(1, steps // 10) == 0: self.history.append((st, float(nll.detach()), float(rk.detach())))
            if self.verbose and st % max(1, steps // 10) == 0: print(f'  step {st}/{steps} nll {float(nll.detach()):.4f} rank {float(rk.detach()):.4f}', flush=True)
        self.net.eval(); return self

    def predict(self, X, a):
        import torch
        with torch.no_grad():
            m, b = self._heads(torch.from_numpy(self._prep(np.asarray(X))), torch.from_numpy(np.asarray(a, np.int64)))
        return m.numpy().astype(float), b.numpy().astype(float)

    def state(self): import torch; return {'net': self.net.state_dict(), 'mu': self.mu, 'sd': self.sd, 'ym': self.ym, 'ys': self.ys}
    def load_state(self, s, d, K): self.net = self._build(d, K); self.net.load_state_dict(s['net']); self.net.eval(); self.mu, self.sd, self.ym, self.ys = s['mu'], s['sd'], s['ym'], s['ys']; return self


def _default_forest(seed):
    from sklearn.ensemble import RandomForestRegressor
    return RandomForestRegressor(n_estimators=60, min_samples_leaf=3, n_jobs=1, random_state=seed)


class TwoStageModel:
    """Any sklearn-style regressor (RandomForest, GBDT, CART, ...) as dual head, NO ranking loss: stage 1 regresses y on (x, action) (optionally on the per-cell medians);
    stage 2 regresses the OUT-OF-FOLD absolute residual |y - m_oof| (grouped by query, so leaves do not see their own residual) = the Laplace scale b.
    per_action=True fits one regressor pair per action (the CART experts' layout)."""
    def __init__(self, make=None, per_action=False, folds=5, use_cell_median=False, b_min=1e-3, seed=0):
        import functools
        self.make = make or functools.partial(_default_forest, seed)
        self.per_action, self.folds, self.use_cell_median, self.b_min, self.seed = per_action, folds, use_cell_median, b_min, seed

    def _feat(self, X, a):
        X = _xform(np.asarray(X, float))
        if self.per_action: return X
        oh = np.zeros((len(X), self.K)); oh[np.arange(len(X)), np.asarray(a)] = 1.0; return np.hstack([X, oh])

    def fit(self, ds, **kw):
        from sklearn.model_selection import GroupKFold
        self.K = ds.n_actions
        if self.use_cell_median: c = ds.cells(); X, a, g, y = ds.Xg[c['g']], c['a'], c['g'], np.log(np.maximum(c['med'], 1e-9))
        else: X, a, g, y = ds.Xg[ds.g], ds.a, ds.g, np.log(np.maximum(ds.t, 1e-9))
        F = self._feat(X, a); r = np.zeros(len(y)); acts = range(self.K) if self.per_action else [None]
        self.med, self.sc = {}, {}
        for act in acts:
            s = np.ones(len(y), bool) if act is None else a == act
            if s.sum() < 2: continue
            self.med[act] = self.make().fit(F[s], y[s]); oof = np.zeros(s.sum()); ng = len(np.unique(g[s])); idx = np.flatnonzero(s)
            if ng >= 2:
                for tr, te in GroupKFold(min(self.folds, ng)).split(F[idx], groups=g[idx]): oof[te] = self.make().fit(F[idx][tr], y[idx][tr]).predict(F[idx][te])
            else: oof = self.med[act].predict(F[idx])
            self.sc[act] = self.make().fit(F[idx], np.abs(y[idx] - oof))
        return self

    def predict(self, X, a):
        a = np.asarray(a); F = self._feat(X, a); m = np.zeros(len(F)); b = np.ones(len(F))
        for act in ([None] if not self.per_action else list(self.med)):
            s = np.ones(len(F), bool) if act is None else a == act
            if s.any(): m[s] = self.med[act].predict(F[s]); b[s] = np.maximum(self.sc[act].predict(F[s]), self.b_min)
        return m, b


# ----------------------------------------------------------------------------------------------------------------------------------------------- evaluation (non-distilled)
def evaluate(model, ds, at=0.002, rt=0.05, es=2.0, k=0.0, policy='speed', eta_max=0.5, tie='pair', inconclusive='a2', policies=('dual', 'median'), cand_of=None):
    """Held-out evaluation of f itself (no student / gateway / distillation): per query, f scores every measured candidate in one batch, the policy picks, the pick is compared with the measured medians.
    policies: 'dual' = the verdict policy (`policy`); 'median' = argmin of the predicted median (what a mean-only expert does). cand_of(g, cell_idx) -> subset of cells (e.g. mask-applicable ones); default all measured ok cells.
    Returns (summary dict, per-query DataFrame)."""
    import pandas as pd
    cells = ds.cells(); m, b = model.predict(ds.Xg[cells['g']], cells['a']); X, sig, U = stats_from_head(m, b); by_g = ds.cells_by_group(); recs = []
    for g, idx in by_g.items():
        if cand_of is not None: idx = cand_of(g, idx)
        if len(idx) == 0: continue
        med = cells['med'][idx]; mad = cells['mad'][idx]; best = int(np.argmin(med)); r = {'group': g, 'K': len(idx), 'best_ms': med[best]}
        pick, st, that, (a1, a2) = decide_stats(X[idx], sig[idx], at, rt, es, k, policy, eta_max, tie, inconclusive)
        for pol, p in (('dual', pick), ('median', int(np.argmin(X[idx])))):
            if pol not in policies: continue
            v = truth_verdict(med[best], mad[best], med[p], mad[p], at, rt, es) if p != best else 'same'
            r.update({f'{pol}_ms': med[p], f'{pol}_ratio': med[p] / med[best], f'{pol}_best': p == best, f'{pol}_tie_ok': v != 'A'})
        r.update({'status': st, 't_hat': that, 'pick_median_ms': med[pick], 'pick_X': X[idx][pick],
                  'true_ab': truth_verdict(med[a1], mad[a1], med[a2], mad[a2], at, rt, es) if a1 != a2 else 'same'})
        recs.append(r)
    df = pd.DataFrame(recs); S = {'queries': len(df)}
    for pol in policies:
        rr = df[f'{pol}_ratio']
        S[pol] = {'regret_mean_pct': 100 * float(rr.mean() - 1), 'regret_median_pct': 100 * float(rr.median() - 1), 'regret_p90_pct': 100 * float(rr.quantile(.9) - 1), 'best_pick_pct': 100 * float(df[f'{pol}_best'].mean()),
                  'within5_pct': 100 * float((rr <= 1.05).mean()), 'tie_aware_ok_pct': 100 * float(df[f'{pol}_tie_ok'].mean())}
    S['status_pct'] = {STATUS_NAMES[i]: 100 * float((df.status == i).mean()) for i in range(len(STATUS_NAMES))}
    cl = df[df.status == CLEAR_WINNER]; S['clear_precision_pct'] = 100 * float((cl.true_ab == 'A').mean()) if len(cl) else float('nan')
    # calibration over every measured row: central 50 % and 90 % Laplace intervals in log space
    yr = np.log(np.maximum(ds.t, 1e-9)); cm, cb = model.predict(ds.Xg[ds.g], ds.a)
    S['coverage50'] = float(np.mean(np.abs(yr - cm) <= LN2 * cb)); S['coverage90'] = float(np.mean(np.abs(yr - cm) <= math.log(10) * cb))
    S['log_mae_median'] = float(np.mean(np.abs(np.log(np.maximum(cells['med'], 1e-9)) - m)))
    ok = cells['cnt'] >= 3
    if ok.any():
        emp = cells['madlog'][ok]; pred = LN2 * b[ok]; S['mad_log_pred_over_emp_median'] = float(np.median(pred / np.maximum(emp, 1e-6)))
    # pairwise accuracy on winning pairs: U order vs median order
    Wc, Lc = build_pairs(ds, at, rt, es, seed=1)
    if len(Wc): S['pair_acc_U'] = float(np.mean(U[Wc] < U[Lc])); S['pair_acc_median'] = float(np.mean(X[Wc] < X[Lc])); S['pairs'] = int(len(Wc))
    return S, df
