"""Stage-1 teacher of the multi-task meta-expert (the "improved formulation"): per action a, from the (clamped) features x
    validity logit l_a | 3 component log-residuals (kernel, bind, conversion; training-only) | 3 non-crossing quantiles of ln(T / est_a(x)) at 0.25 / 0.5 / 0.75
M ensemble members (architecture 'shared' = one trunk + M heads, 'independent' = M separate nets), bootstrap-weighted.
Loss: BCE(valid) + alpha*L1(components, OK rows) + pinball(OK) + censored pinball (TIMEOUT: tau*max(0, r_lim - q)) + beta*bounded rank terms.
Post-hoc: out-of-fold conformalised quantile shifts (CQR, shrunk toward the global shift for rare actions) and a hierarchical Platt scaling (one shared temperature + L2-shrunk per-action offsets).
Inference: ensemble medians; sigma_ale = (Q75-Q25)/1.349; sigma_epi = range of member medians / d2(M); S_OOD from the unclamped features; the policy (decide_meta) has the 8 statuses
(the 6 of core.py + EXTRAPOLATION_WARNING + HIGH_FAILURE_RISK). Every threshold (eta_max, p_min, tau_ood, eps_max), the spread estimator (IQR vs MAD) and the number of repeats are MINED from data (mine_* / spread_reliability / repeat_curve), not hardcoded.
Observation states: OK (times), TIMEOUT (right-censored at `limit`), FAIL (crash / OOM kill: no timing). Declined routes are NOT observations (the gate mask removes them)."""
from __future__ import annotations
import math
from dataclasses import dataclass, field, replace
import numpy as np

OK, TIMEOUT, FAIL = 0, 1, 2
# status codes: the first six are core.STATUS_NAMES, the C++ enum follows the same order
(CLEAR_WINNER, COMPARABLE_NEGLIGIBLE, COMPARABLE_NOISE, INCONCLUSIVE, SINGLE_VALID, FALLBACK_ALL_NOISY, EXTRAPOLATION_WARNING, HIGH_FAILURE_RISK) = range(8)
META_STATUS_NAMES = ('clear_winner', 'comparable_negligible', 'comparable_noise', 'inconclusive_high_variance', 'single_valid', 'fallback_all_noisy', 'extrapolation_warning', 'high_failure_risk')
D2 = {2: 1.128, 3: 1.693, 4: 2.059, 5: 2.326, 6: 2.534, 7: 2.704, 8: 2.847}
TAUS = (0.25, 0.5, 0.75)      # + cfg.q_tail (4th, high-tail quantile head)
NOUT = 9       # per (query, action) outputs: 0 validity logit | 1-3 component log-residuals | 4 median z | 5,6 spreads of Q25 / Q75 | 7 cliff (blow-up) logit | 8 spread of the high-tail quantile
IQR_TO_SIGMA = 1.349
MAD_TO_SIGMA = 1.4826


# ------------------------------------------------------------------------------------------------------------------------------------------------------------- data
class Obs:
    """Xg (G,d) features of each query; rows: g, a, status, t (ms, OK rows), limit (ms, TIMEOUT rows), comps (n,3) (OK rows, optional); est (G,K) analytical cost-model ms (NaN allowed -> per-action median)."""
    def __init__(self, Xg, g, a, status, t, est, comps=None, limit=None, action_names=None, feature_names=None, session=None):
        self.Xg = np.asarray(Xg, float); self.g = np.asarray(g, np.int64); self.a = np.asarray(a, np.int64); self.status = np.asarray(status, np.int8)
        self.t = np.asarray(t, float); self.est = np.asarray(est, float); self.K = self.est.shape[1]; self.comps = None if comps is None else np.asarray(comps, float)
        self.limit = np.full(len(self.g), np.nan) if limit is None else np.asarray(limit, float); self.action_names = action_names or [f'a{i}' for i in range(self.K)]; self.feature_names = feature_names; self._cells = None
        self.session = np.zeros(len(self.g), np.int32) if session is None else np.asarray(session, np.int32)      # measurement session of each row (between-session jitter)

    def est_filled(self):
        e = self.est.copy(); ok = self.status == OK
        for k in range(self.K):
            bad = ~np.isfinite(e[:, k]) | (e[:, k] <= 0)
            if bad.any():
                m = self.t[ok & (self.a == k)]; e[bad, k] = np.median(m) if len(m) else 1.0
        return e

    def subset(self, groups):
        groups = np.asarray(sorted(set(int(x) for x in groups))); remap = -np.ones(self.Xg.shape[0], np.int64); remap[groups] = np.arange(len(groups)); keep = remap[self.g] >= 0
        return Obs(self.Xg[groups], remap[self.g[keep]], self.a[keep], self.status[keep], self.t[keep], self.est[groups], None if self.comps is None else self.comps[keep], self.limit[keep], self.action_names, self.feature_names, self.session[keep])

    def cells(self):
        """per (query, action): n rows, n_ok, n_fail, n_timeout, ok-times median / q25 / q75 / mad (NaN without OK rows)."""
        if self._cells is None:
            key = self.g * self.K + self.a; order = np.argsort(key, kind='stable'); ks = key[order]; first = np.r_[0, np.flatnonzero(np.diff(ks)) + 1]; last = np.r_[first[1:], len(ks)]
            C = {k: [] for k in ('n', 'n_ok', 'n_fail', 'n_to', 'med', 'q25', 'q75', 'mad')}
            for f, l in zip(first, last):
                idx = order[f:l]; st = self.status[idx]; v = self.t[idx][st == OK]
                C['n'].append(len(idx)); C['n_ok'].append(len(v)); C['n_fail'].append(int((st == FAIL).sum())); C['n_to'].append(int((st == TIMEOUT).sum()))
                if len(v): m = np.median(v); C['med'].append(m); C['q25'].append(np.quantile(v, .25)); C['q75'].append(np.quantile(v, .75)); C['mad'].append(np.median(np.abs(v - m)))
                else: C['med'].append(np.nan); C['q25'].append(np.nan); C['q75'].append(np.nan); C['mad'].append(np.nan)
            kk = ks[first]; self._cells = {k: np.array(v) for k, v in C.items()}; self._cells['g'] = kk // self.K; self._cells['a'] = kk % self.K
        return self._cells

    def cells_by_group(self):
        g = self.cells()['g']; order = np.argsort(g, kind='stable'); gs = g[order]; cut = np.r_[0, np.flatnonzero(np.diff(gs)) + 1, len(gs)]
        return {int(gs[cut[i]]): order[cut[i]:cut[i + 1]] for i in range(len(cut) - 1)}

    def cell_sigma(self, spread='iqr'):
        c = self.cells(); s = (c['q75'] - c['q25']) / IQR_TO_SIGMA if spread == 'iqr' else MAD_TO_SIGMA * c['mad']
        return np.where(c['n_ok'] >= 2, s, 0.0)


def verdict_sigma(med_a, sig_a, med_b, sig_b, at, rt, es):
    """the project's verdict on robust sigmas directly: 'A' | 'B' | 'negligible' | 'inconclusive' | 'noise'"""
    sp = math.sqrt((sig_a ** 2 + sig_b ** 2) / 2); d = abs(med_a - med_b); cons = (d > 0) if sp == 0 else d / sp >= es; big = d > at + rt * min(med_a, med_b)
    if cons and big: return 'A' if med_a < med_b else 'B'
    return 'negligible' if cons else 'inconclusive' if big else 'noise'


def build_pairs_meta(obs, at, rt, es, spread='iqr', max_per_group=200, seed=0):
    """valid-vs-valid winning pairs (cell_w, cell_l) and valid-vs-failed pairs (cell_ok, cell_fail) of every query."""
    rng = np.random.default_rng(seed); c = obs.cells(); sg = obs.cell_sigma(spread); W, L, O, F = [], [], [], []
    for g, idx in obs.cells_by_group().items():
        okc = idx[c['n_ok'][idx] >= 1]; failc = idx[(c['n_ok'][idx] == 0) & (c['n_fail'][idx] > 0)]
        if len(okc) >= 2:
            i, j = np.triu_indices(len(okc), 1); med = c['med'][okc]; s = sg[okc]; d = np.abs(med[i] - med[j]); sp = np.sqrt((s[i] ** 2 + s[j] ** 2) / 2)
            cons = np.where(sp == 0, d > 0, d / np.where(sp == 0, 1, sp) >= es); big = d > at + rt * np.minimum(med[i], med[j]); w = cons & big; i, j = i[w], j[w]
            if len(i) > max_per_group: s_ = rng.choice(len(i), max_per_group, replace=False); i, j = i[s_], j[s_]
            fast = med[i] < med[j]; W.append(np.where(fast, okc[i], okc[j])); L.append(np.where(fast, okc[j], okc[i]))
        for f in failc:
            sel = okc if len(okc) <= 8 else rng.choice(okc, 8, replace=False)
            O.append(sel); F.append(np.full(len(sel), f))
    cat = lambda v: np.concatenate(v) if v else np.zeros(0, int)
    return cat(W), cat(L), cat(O), cat(F)


# ------------------------------------------------------------------------------------------------------------------------------------------------------------- model
@dataclass
class MetaCfg:
    M: int = 4; arch: str = 'shared'; hidden: tuple = (64, 64); epochs: int = 40; batch: int = 512; pair_batch: int = 256; lr: float = 2e-3; wd: float = 1e-5
    alpha_comp: float = 0.3; beta: float = 1.0; gamma: float = 0.05; margin_cap: float = 0.25; delta_prob: float = 1.0
    at: float = 0.002; rt: float = 0.05; es: float = 2.0; spread: str = 'iqr'
    q_tail: float = 0.9; w_cliff: float = 1.0; cliff_kappa: float = 1.5; rank_pow: float = 0.0; rank_w_cap: float = 10.0
    use_est: bool = True; clamp: bool = True; bootstrap: bool = True; cqr_folds: int = 5; kappa_cal: float = 50.0; lam_cal: float = 1.0; censored: bool = True; seed: int = 0; verbose: bool = False


def _xf(X): return np.sign(X) * np.log1p(np.abs(X))


def _build_net(d, K, cfg):
    import torch, torch.nn as nn
    def trunk(h):
        L = []; w = d
        for u in h: L += [nn.Linear(w, u), nn.SiLU()]; w = u
        return nn.Sequential(*L), w
    class Ens(nn.Module):
        def __init__(s):
            super().__init__(); s.shared = cfg.arch == 'shared'; n = 1 if s.shared else cfg.M
            ts = [trunk(cfg.hidden) for _ in range(n)]; s.trunks = nn.ModuleList(t for t, _ in ts); w = ts[0][1]; s.heads = nn.ModuleList(nn.Linear(w, K * NOUT) for _ in range(cfg.M))
        def forward(s, x):    # (B,d) -> (M,B,K,7)
            if s.shared: z = s.trunks[0](x); return torch.stack([h(z) for h in s.heads]).reshape(cfg.M, x.shape[0], K, NOUT)
            return torch.stack([h(t(x)) for t, h in zip(s.trunks, s.heads)]).reshape(cfg.M, x.shape[0], K, NOUT)
    return Ens()


def _quantiles(o):   # o (...,NOUT) -> (...,4) non-crossing residual quantiles Q25 < Q50 < Q75 < Q_tail
    import torch, torch.nn.functional as F
    z = o[..., 4]; hi = z + F.softplus(o[..., 6]); return torch.stack([z - F.softplus(o[..., 5]), z, hi, hi + F.softplus(o[..., 8])], -1)


def cliff_labels(obs, kappa=1.5):
    """y_cliff per row = status != OK  OR  T > kappa * (best measured median of the query): the blow-ups a regressor under-weights (cache / memory cliffs)."""
    c = obs.cells(); best = np.full(obs.Xg.shape[0], np.inf); np.fmin.at(best, c['g'], np.where(np.isfinite(c['med']), c['med'], np.inf)); ok = obs.status == OK
    return ((~ok) | (np.where(ok, obs.t, 0.0) > kappa * best[obs.g])).astype(np.float32)


def censor_at_reference(obs, ref_ms):
    """Treat a per-query REFERENCE time (e.g. the best Python / PyTorch variant of that query) as a timeout: every OK row slower than ref_ms[g] becomes TIMEOUT censored at ref_ms[g] (the route is not worth running); failures stay failures."""
    ref = np.asarray(ref_ms, float)[obs.g]; slow = (obs.status == OK) & (obs.t > ref); st = obs.status.copy(); st[slow] = TIMEOUT; t = np.where(slow, np.nan, obs.t)
    lim = np.where(st == TIMEOUT, np.where(np.isfinite(obs.limit), obs.limit, ref), np.nan); lim = np.where(slow, ref, lim); comps = None if obs.comps is None else np.where(slow[:, None], np.nan, obs.comps)
    return Obs(obs.Xg, obs.g, obs.a, st, t, obs.est, comps, lim, obs.action_names, obs.feature_names, obs.session)


class MetaTeacher:
    def __init__(self, cfg: MetaCfg | None = None, **kw): self.cfg = replace(cfg or MetaCfg(), **kw); self.net = None; self.delta = None; self.alpha = 1.0; self.beta_a = None; self.oof_raw = None

    # ---- feature handling
    def _fit_scaler(self, Xg):
        Z = _xf(Xg); self.mu = Z.mean(0); self.sd = Z.std(0) + 1e-6; self.lo = Z.min(0); self.hi = Z.max(0); q = np.quantile(Z, [.25, .75], axis=0); self.iqr = q[1] - q[0]

    def _z(self, Xg, clamp=None):
        Z = _xf(np.asarray(Xg, float)); Z = np.clip(Z, self.lo, self.hi) if (self.cfg.clamp if clamp is None else clamp) else Z; return ((Z - self.mu) / self.sd).astype(np.float32)

    def s_ood(self, Xg):
        """continuous out-of-range severity: RMS over features of the distance beyond the training box in IQRs (0 inside the box)."""
        Z = _xf(np.asarray(Xg, float)); out = np.maximum(0, Z - self.hi) + np.maximum(0, self.lo - Z); return np.sqrt(np.mean((out / (self.iqr + 1e-6)) ** 2, axis=1))

    # ---- training of ONE network (also used by the out-of-fold folds)
    def _train(self, obs, seed):
        import torch, torch.nn.functional as F
        cfg = self.cfg; torch.manual_seed(seed); rng = np.random.default_rng(seed); K = obs.K; est = obs.est_filled() if cfg.use_est else np.ones_like(obs.est)
        Xz = torch.from_numpy(self._z(obs.Xg)); lest_g = torch.from_numpy(np.log(est).astype(np.float32)); n = len(obs.g)
        g = torch.from_numpy(obs.g); a = torch.from_numpy(obs.a); ok = torch.from_numpy(obs.status == OK); to = torch.from_numpy(obs.status == TIMEOUT); valid = torch.from_numpy((obs.status != FAIL).astype(np.float32))
        lest = lest_g[g, a]; r = torch.from_numpy(np.where(obs.status == OK, np.log(np.maximum(obs.t, 1e-12)), 0.0).astype(np.float32)) - lest
        rlim = torch.from_numpy(np.where(obs.status == TIMEOUT, np.log(np.maximum(obs.limit, 1e-12)), 0.0).astype(np.float32)) - lest
        has_c = obs.comps is not None; rc = torch.from_numpy((np.log(np.maximum(obs.comps, 1e-12)).astype(np.float32) if has_c else np.zeros((n, 3), np.float32))) - lest[:, None]
        Wc, Lc, Oc, Fc = build_pairs_meta(obs, cfg.at, cfg.rt, cfg.es, cfg.spread, seed=seed) if cfg.beta > 0 else (np.zeros(0, int),) * 4
        cells = obs.cells(); cg = torch.from_numpy(cells['g']); ca = torch.from_numpy(cells['a']); clest = lest_g[cg, ca]
        ycl = torch.from_numpy(cliff_labels(obs, cfg.cliff_kappa)); med_c = cells['med']
        pw = np.ones(len(Wc)) if (cfg.rank_pow <= 0 or len(Wc) == 0) else np.clip((med_c[Lc] / med_c[Wc]) ** cfg.rank_pow, 1.0, cfg.rank_w_cap); pw = torch.from_numpy((pw / max(pw.mean(), 1e-12)).astype(np.float32)) if len(Wc) else torch.zeros(0)       # regret-ratio weights of the ranking pairs (mean 1: redistribution, not rescaling)
        net = _build_net(Xz.shape[1], K, cfg); opt = torch.optim.AdamW(net.parameters(), lr=cfg.lr, weight_decay=cfg.wd)
        steps = cfg.epochs * max(1, math.ceil(n / cfg.batch)); sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=cfg.lr, total_steps=steps)
        tau = torch.tensor(TAUS + (cfg.q_tail,)); M = cfg.M; lm = math.log1p(cfg.rt); la = math.log(cfg.at); net.train(); self.history = []
        for st in range(steps):
            idx = torch.from_numpy(rng.integers(0, n, min(cfg.batch, n))); B = len(idx); o = net(Xz[g[idx]])[:, torch.arange(B), a[idx], :]    # (M,B,NOUT)
            w = torch.from_numpy(rng.poisson(1.0, (M, B)).astype(np.float32)) if cfg.bootstrap else torch.ones(M, B)
            Lv = (F.binary_cross_entropy_with_logits(o[..., 0], valid[idx].expand(M, B), reduction='none') * w).mean()
            okb = ok[idx].float(); nok = okb.sum().clamp(min=1.0)
            Lc_ = (((o[..., 1:4] - rc[idx]).abs().sum(-1) * okb * w).sum() / (nok * M)) if has_c else torch.zeros(())
            q = _quantiles(o); rr = r[idx][None, :, None]; e = rr - q; pin = torch.maximum(tau * e, (tau - 1) * e).sum(-1)          # (M,B)
            Lq = (pin * okb * w).sum() / (nok * M)
            if cfg.censored:
                tob = to[idx].float(); cens = (tau * F.relu(rlim[idx][None, :, None] - q)).sum(-1); Lq = Lq + (cens * tob * w).sum() / (tob.sum().clamp(min=1.0) * M)
            Lcl = (F.binary_cross_entropy_with_logits(o[..., 7], ycl[idx].expand(M, B), reduction='none') * w).mean() if cfg.w_cliff > 0 else torch.zeros(())
            loss = Lv + cfg.alpha_comp * Lc_ + Lq + cfg.w_cliff * Lcl; rk = torch.zeros(())
            if cfg.beta > 0 and len(Wc):
                p = torch.from_numpy(rng.integers(0, len(Wc), min(cfg.pair_batch, len(Wc)))); wi, li = torch.from_numpy(Wc)[p], torch.from_numpy(Lc)[p]; P = len(p)
                xw = net(Xz[cg[wi]])[:, torch.arange(P), ca[wi], :]; xl = net(Xz[cg[li]])[:, torch.arange(P), ca[li], :]
                lXw = clest[wi][None] + _quantiles(xw)[..., 1]; lXl = clest[li][None] + _quantiles(xl)[..., 1]          # log of the predicted medians (ms)
                rk = (F.relu(lm - (torch.logaddexp(lXl, torch.tensor(la)) - torch.logaddexp(lXw, torch.tensor(la)))) * pw[p][None]).mean(); loss = loss + cfg.beta * rk
                if len(Oc) and cfg.gamma > 0:
                    p2 = torch.from_numpy(rng.integers(0, len(Oc), min(cfg.pair_batch, len(Oc)))); oi, fi = torch.from_numpy(Oc)[p2], torch.from_numpy(Fc)[p2]; P2 = len(p2)
                    lo_ = net(Xz[cg[oi]])[:, torch.arange(P2), ca[oi], 0]; lf_ = net(Xz[cg[fi]])[:, torch.arange(P2), ca[fi], 0]
                    rf = torch.clamp(F.relu(cfg.delta_prob - (lo_ - lf_)), max=cfg.margin_cap).mean(); loss = loss + cfg.gamma * rf
            opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(net.parameters(), 5.0); opt.step(); sched.step()
            if st % max(1, steps // 8) == 0: self.history.append((st, float(loss.detach()), float(Lv.detach()), float(Lq.detach()), float(rk.detach())))
        net.eval(); return net

    def _raw(self, net, Xg):
        import torch
        with torch.no_grad(): return net(torch.from_numpy(self._z(Xg))).numpy()      # (M,G,K,7)

    # ---- fit with out-of-fold calibration
    def fit(self, obs):
        cfg = self.cfg; self.K = obs.K; self.action_names = obs.action_names; self._fit_scaler(obs.Xg); G = obs.Xg.shape[0]; est = obs.est_filled() if cfg.use_est else np.ones_like(obs.est); self.n_rows_a = np.bincount(obs.a, minlength=obs.K)
        self.delta = np.zeros((obs.K, 4)); self.alpha = 1.0; self.beta_a = np.zeros(obs.K); self.alpha_c = 1.0; self.beta_c = np.zeros(obs.K)
        if cfg.cqr_folds > 1 and G >= 2 * cfg.cqr_folds:
            rng = np.random.default_rng(cfg.seed + 1); perm = rng.permutation(G); folds = np.array_split(perm, cfg.cqr_folds); raw = np.zeros((cfg.M, G, obs.K, NOUT), np.float32)
            for fi, te in enumerate(folds):
                tr = np.setdiff1d(perm, te); sub = obs.subset(tr); keep = {int(x): i for i, x in enumerate(sorted(tr))}; net = self._train(sub, cfg.seed + 10 + fi); raw[:, te] = self._raw(net, obs.Xg[te])
            self.oof_raw = raw; self._calibrate(obs, raw, est)
        self.net = self._train(obs, cfg.seed); return self

    def _calibrate(self, obs, raw, est):
        import torch
        cfg = self.cfg; K = obs.K; ok = obs.status == OK;         qm = np.median(self._q_np(raw), axis=0)        # (G,K,3) OOF median-over-members residual quantiles
        lest = np.log(est)[obs.g, obs.a]; r = np.log(np.maximum(obs.t, 1e-12)) - lest; res = np.stack([r[ok] - qm[obs.g[ok], obs.a[ok], i] for i in range(4)], 1); aa = obs.a[ok]
        for i, tau in enumerate(TAUS + (cfg.q_tail,)):
            gl = np.quantile(res[:, i], tau) if len(res) else 0.0
            for k in range(K):
                sel = res[aa == k, i]; w = len(sel) / (len(sel) + cfg.kappa_cal); self.delta[k, i] = w * (np.quantile(sel, tau) if len(sel) else gl) + (1 - w) * gl
        lg = np.median(raw[..., 0], axis=0)[obs.g, obs.a]; v = (obs.status != FAIL).astype(np.float32)
        if v.min() < 1: self.alpha, self.beta_a = self._platt(lg, v, obs.a, K)
        lc = np.median(raw[..., 7], axis=0)[obs.g, obs.a]; yc = cliff_labels(obs, cfg.cliff_kappa)
        if 0 < yc.mean() < 1: self.alpha_c, self.beta_c = self._platt(lc, yc, obs.a, K)

    def _platt(self, lg, v, a, K):
        """hierarchical Platt: one shared temperature, L2-shrunk per-action offsets, minimised by LBFGS"""
        import torch
        cfg = self.cfg; la = torch.zeros((), requires_grad=True); be = torch.zeros(K, requires_grad=True); L = torch.from_numpy(np.asarray(lg, np.float32)); A = torch.from_numpy(a); V = torch.from_numpy(np.asarray(v, np.float32)); opt = torch.optim.LBFGS([la, be], lr=0.5, max_iter=60)
        def closure():
            opt.zero_grad(); z = torch.exp(la) * L + be[A]; loss = torch.nn.functional.binary_cross_entropy_with_logits(z, V, reduction='sum') + cfg.lam_cal * (be ** 2).sum(); loss.backward(); return loss
        opt.step(closure); return float(torch.exp(la.detach())), be.detach().numpy().astype(float)

    @staticmethod
    def _q_np(raw):
        z = raw[..., 4]; sp = lambda x: np.logaddexp(0, x); hi = z + sp(raw[..., 6]); return np.stack([z - sp(raw[..., 5]), z, hi, hi + sp(raw[..., 8])], -1)

    # ---- inference
    def aggregate(self, raw, Xg, est):
        """raw (M,G,K,7) -> dict of (G,K) arrays: p (calibrated validity), X (median ms), Q25, Q75, sig_ale, sig_epi, and s_ood (G,)."""
        cfg = self.cfg; est = est if cfg.use_est else np.ones_like(est); lest = np.log(est)[None]; q = self._q_np(raw) + self.delta[None, None]      # (M,G,K,3)
        qm = np.median(q, axis=0); X = np.exp(lest[0] + qm[..., 1]); Q25 = np.exp(lest[0] + qm[..., 0]); Q75 = np.exp(lest[0] + qm[..., 2]); Qh = np.exp(lest[0] + qm[..., 3])
        Xm = np.exp(lest + q[..., 1]); sig_epi = (Xm.max(0) - Xm.min(0)) / D2.get(cfg.M, 3.0); lg = np.median(raw[..., 0], axis=0); p = 1 / (1 + np.exp(-(self.alpha * lg + self.beta_a[None])))
        pc = 1 / (1 + np.exp(-(self.alpha_c * np.median(raw[..., 7], axis=0) + self.beta_c[None])))
        return {'p': p, 'p_cliff': pc, 'Q_hi': Qh, 'tail_ratio': Qh / np.maximum(X, 1e-300), 'X': X, 'Q25': Q25, 'Q75': Q75, 'sig_ale': (Q75 - Q25) / IQR_TO_SIGMA, 'sig_epi': sig_epi, 's_ood': self.s_ood(Xg)}

    def predict_all(self, Xg, est):
        est = np.asarray(est, float); fill = np.where(np.isfinite(est) & (est > 0), est, 1.0); return self.aggregate(self._raw(self.net, Xg), Xg, fill)

    def oof_pred(self, obs):
        est = obs.est_filled(); return self.aggregate(self.oof_raw, obs.Xg, est) if self.oof_raw is not None else None


# ------------------------------------------------------------------------------------------------------------------------------------------------------------- policy
@dataclass
class Policy:
    p_min: float = 0.85; eta_max: float = 0.5; eps_max: float = float('inf'); tau_ood: float = float('inf'); at: float = 0.002; rt: float = 0.05; es: float = 2.0; k: float = 0.0; ood_action: str = 'a1'; cliff_max: float = float('inf'); tail_max: float = float('inf')


def decide_meta(p, X, sig_ale, sig_epi, s_ood, pol: Policy, est=None, avail=None, p_cliff=None, tail=None):
    """one query. Arrays over the K actions; avail = bool mask (the gate mask). Returns (pick, status, T_hat, (a1, a2)). Order: validity gate -> aleatoric spike filter -> speed-first top two -> OOD flag -> 4-state matrix."""
    K = len(X); idx = np.flatnonzero(np.ones(K, bool) if avail is None else avail)
    if len(idx) == 0: return -1, HIGH_FAILURE_RISK, float('nan'), (-1, -1)
    good = idx[p[idx] >= pol.p_min]
    if len(good) and ((p_cliff is not None and np.isfinite(pol.cliff_max)) or (tail is not None and np.isfinite(pol.tail_max))):      # blow-up gates: calibrated cliff probability and tail-spike ratio Q_hi / median
        keep = np.ones(len(good), bool)
        if p_cliff is not None and np.isfinite(pol.cliff_max): keep &= np.asarray(p_cliff)[good] <= pol.cliff_max
        if tail is not None and np.isfinite(pol.tail_max): keep &= np.asarray(tail)[good] <= pol.tail_max
        if not keep.any(): a = int(good[np.argmin(np.asarray(p_cliff)[good] if p_cliff is not None else np.asarray(tail)[good])]); return a, HIGH_FAILURE_RISK, float(X[a] + pol.k * sig_ale[a]), (a, a)
        good = good[keep]
    if len(good) == 0: a = int(idx[np.argmax(p[idx])]); return a, HIGH_FAILURE_RISK, float(X[a] + pol.k * sig_ale[a]), (a, a)
    rel = sig_ale[good] / np.maximum(X[good], 1e-300); surv = good[rel <= pol.eta_max]; fallback = len(surv) == 0
    if fallback: a1 = int(good[np.argmin(rel)]); rest = good[good != a1]
    else: a1 = int(surv[np.argmin(X[surv])]); rest = surv[surv != a1]
    t_hat = float(X[a1] + pol.k * sig_ale[a1]); a2 = int(rest[np.argmin(X[rest])]) if len(rest) else a1
    if s_ood > pol.tau_ood or sig_epi[a1] / max(X[a1], 1e-300) > pol.eps_max:
        pick = a1
        if pol.ood_action == 'est' and est is not None: pick = int(good[np.argmin(np.asarray(est)[good])])
        return pick, EXTRAPOLATION_WARNING, float(X[pick] + pol.k * sig_ale[pick]), (a1, a2)
    if fallback: return a1, FALLBACK_ALL_NOISY, t_hat, (a1, a2)
    if len(rest) == 0: return a1, SINGLE_VALID, t_hat, (a1, a1)
    d = abs(X[a1] - X[a2]); sp = math.sqrt((sig_ale[a1] ** 2 + sig_ale[a2] ** 2) / 2); cons = (d > 0) if sp == 0 else d / sp >= pol.es; big = d > pol.at + pol.rt * min(X[a1], X[a2])
    st = CLEAR_WINNER if cons and big else COMPARABLE_NEGLIGIBLE if cons else INCONCLUSIVE if big else COMPARABLE_NOISE
    return a1, st, t_hat, (a1, a2)


def normalized_gain(model_ratio, base_ratio):
    """scale-free improvement of a regret quantile over a baseline's: 1 - (model - 1) / (base - 1) (1 = oracle, 0 = baseline, < 0 worse); stable across mock revisions"""
    return float(1 - (model_ratio - 1) / max(base_ratio - 1, 1e-12))


def evaluate_meta(res, obs, pol: Policy, spread='iqr'):
    """Held-out evaluation against the measured cells of `obs` (res = aggregate/predict_all output for obs.Xg): per query the pick, its regret vs the best measured OK cell, failures of the pick (reported
    SEPARATELY from picks that ran), status distribution, quantile coverage on the OK rows, calibration of p. Returns (summary, per-query DataFrame)."""
    import pandas as pd
    c = obs.cells(); rows = []; by = obs.cells_by_group(); cellpos = {(int(g), int(a)): i for i, (g, a) in enumerate(zip(c['g'], c['a']))}
    for g, idx in by.items():
        acts = c['a'][idx]; avail = np.zeros(obs.K, bool); avail[acts] = True; okc = idx[c['n_ok'][idx] > 0]
        if len(okc) == 0: continue
        pick, st, th, (a1, a2) = decide_meta(res['p'][g], res['X'][g], res['sig_ale'][g], res['sig_epi'][g], res['s_ood'][g], pol, avail=avail, p_cliff=res['p_cliff'][g] if 'p_cliff' in res else None, tail=res['tail_ratio'][g] if 'tail_ratio' in res else None)
        best = c['med'][okc].min(); ci = cellpos.get((g, pick)); ran = ci is not None and c['n_ok'][ci] > 0 and c['n_fail'][ci] == 0
        rows.append({'group': g, 'status': st, 'pick': pick, 'best_ms': best, 'pick_ms': c['med'][ci] if ran else np.nan, 'ratio': c['med'][ci] / best if ran else np.nan,
                     'pick_failed': bool(ci is not None and c['n_fail'][ci] > 0 and c['n_ok'][ci] == 0), 'that': th, 's_ood': res['s_ood'][g]})
    df = pd.DataFrame(rows); S = {'queries': len(df)}; ran = df.ratio.notna()
    S['pick_failed_pct'] = 100 * float(df.pick_failed.mean()); S['regret_mean_pct_of_ran'] = 100 * float(df.ratio[ran].mean() - 1) if ran.any() else float('nan')
    S['regret_p90_pct_of_ran'] = 100 * float(df.ratio[ran].quantile(.9) - 1) if ran.any() else float('nan'); S['best_pick_pct'] = 100 * float((df.ratio[ran] <= 1.0 + 1e-12).sum() / max(1, len(df)))
    if ran.any():     # tail-aware: the mean ratio of a heavy-tailed regret is dominated by the tail, so report the distribution (and CVaR = mean of the worst 5%) for tuning / checkpoint selection
        r_ = df.ratio[ran].values; S['ratio_p50'] = float(np.quantile(r_, .5)); S['ratio_p95'] = float(np.quantile(r_, .95)); S['ratio_p99'] = float(np.quantile(r_, .99)); S['ratio_cvar95'] = float(np.sort(r_)[int(np.floor(.95 * len(r_))):].mean()); S['within5_pct'] = 100 * float((r_ <= 1.05).sum() / max(1, len(df)))
    S['status_pct'] = {META_STATUS_NAMES[i]: 100 * float((df.status == i).mean()) for i in range(8)}
    ok = obs.status == OK; q = {}
    for i, key in enumerate(('Q25', 'X', 'Q75', 'Q_hi')): q[key] = float(np.mean(obs.t[ok] <= res[key][obs.g[ok], obs.a[ok]]))
    S['coverage'] = q; v = (obs.status != FAIL); p = res['p'][obs.g, obs.a]; S['ece_validity'] = _ece(p, v.astype(float)); S['brier_validity'] = float(np.mean((p - v) ** 2)); return S, df


def _ece(p, y, bins=10):
    e = 0.0; edges = np.quantile(p, np.linspace(0, 1, bins + 1)); edges[-1] += 1e-9
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (p >= lo) & (p < hi)
        if m.any(): e += m.mean() * abs(p[m].mean() - y[m].mean())
    return float(e)


# ------------------------------------------------------------------------------------------------------------------------------------------------------------- mining (no hardcoded thresholds)
def _group_cost(res, obs, pol):
    """mean cost of the policy over the queries: regret of a pick that ran; a failed pick costs the regret of the SLOWEST valid alternative of that query (the re-run on the slow path)."""
    c = obs.cells(); by = obs.cells_by_group(); pos = {(int(g), int(a)): i for i, (g, a) in enumerate(zip(c['g'], c['a']))}; tot = []; nfail = 0
    for g, idx in by.items():
        okc = idx[c['n_ok'][idx] > 0]
        if len(okc) == 0: continue
        avail = np.zeros(obs.K, bool); avail[c['a'][idx]] = True; pick = decide_meta(res['p'][g], res['X'][g], res['sig_ale'][g], res['sig_epi'][g], res['s_ood'][g], pol, avail=avail, p_cliff=res['p_cliff'][g] if 'p_cliff' in res else None, tail=res['tail_ratio'][g] if 'tail_ratio' in res else None)[0]
        best = c['med'][okc].min(); ci = pos.get((g, pick))
        if ci is not None and c['n_ok'][ci] > 0 and c['n_fail'][ci] == 0: tot.append(c['med'][ci] / best - 1)
        else: tot.append(c['med'][okc].max() / best - 1); nfail += 1
    return float(np.mean(tot)) if tot else float('inf'), nfail


def mine_policy(res, obs, base: Policy | None = None, n_grid=15):
    """eta_max and p_min from the data: grid = quantiles of their own empirical distributions over the observed cells; objective = mean cost on out-of-fold predictions (see _group_cost). Returns (Policy, report)."""
    base = base or Policy(); c = obs.cells(); gi, ai = c['g'], c['a']; rel = (res['sig_ale'][gi, ai] / np.maximum(res['X'][gi, ai], 1e-300)); pp = res['p'][gi, ai]
    etas = np.unique(np.r_[np.quantile(rel, np.linspace(0.3, 1.0, n_grid)), np.inf]); pmins = np.unique(np.r_[0.0, np.quantile(pp, np.linspace(0.0, 0.95, n_grid))]); best = None; rep = []
    for e in etas:
        for pm in pmins:
            cost, nf = _group_cost(res, obs, replace(base, eta_max=float(e), p_min=float(pm))); rep.append((float(e), float(pm), cost, nf))
            if best is None or cost < best[0] - 1e-12: best = (cost, float(e), float(pm))
    pol = replace(base, eta_max=best[1], p_min=best[2]); cost_default = _group_cost(res, obs, base)[0]; cur = best[0]; gates = []
    for key, arr in (('cliff_max', res.get('p_cliff')), ('tail_max', res.get('tail_ratio'))):      # blow-up gates: coordinate search over the empirical quantiles of the gated quantity (+ off), objective = the same mean cost
        if arr is None: continue
        v = arr[gi, ai]; v = v[np.isfinite(v)]
        for thr in np.unique(np.r_[np.quantile(v, np.linspace(0.05, 0.95, n_grid)), np.inf]):
            cost, nf = _group_cost(res, obs, replace(pol, **{key: float(thr)})); gates.append((key, float(thr), cost, nf))
            if cost < cur - 1e-12: cur = cost; pol = replace(pol, **{key: float(thr)})
    return pol, {'cost': cur, 'cost_before_gates': best[0], 'grid': rep, 'gates': gates, 'cost_default': cost_default}


def audit_epistemic(model, obs, truth_cells=True):
    """per query at the policy-independent fastest-median pick: D_epi, S_OOD, relative error of X at the pick vs the measured median, and 'harmful' (regret > RT of the project). Returns a DataFrame."""
    import pandas as pd
    res = model.predict_all(obs.Xg, obs.est); c = obs.cells(); rows = []
    for g, idx in obs.cells_by_group().items():
        okc = idx[c['n_ok'][idx] > 0]
        if len(okc) == 0: continue
        acts = c['a'][okc]; k = acts[np.argmin(res['X'][g, acts])]; ci = okc[acts == k][0]; best = c['med'][okc].min()
        rows.append({'group': g, 'D_epi': res['sig_epi'][g, k] / res['X'][g, k], 'S_ood': res['s_ood'][g], 'E_true': abs(res['X'][g, k] - c['med'][ci]) / c['med'][ci], 'regret': c['med'][ci] / best - 1})
    df = pd.DataFrame(rows, columns=['group', 'D_epi', 'S_ood', 'E_true', 'regret']); df['harmful'] = df.regret > model.cfg.rt; return df


def audit_scores(df, B=300, seed=0):
    """Spearman rho and AUROC (harmful decision) of D_epi and S_ood with bootstrap CIs."""
    from scipy.stats import spearmanr; from sklearn.metrics import roc_auc_score
    rng = np.random.default_rng(seed); out = {}
    for col in ('D_epi', 'S_ood'):
        def stat(d):
            rho = spearmanr(d[col], d.E_true)[0] if d[col].nunique() > 1 else 0.0; auc = roc_auc_score(d.harmful, d[col]) if d.harmful.nunique() == 2 and d[col].nunique() > 1 else float('nan'); return rho, auc
        rho, auc = stat(df); bs = [stat(df.iloc[rng.integers(0, len(df), len(df))]) for _ in range(B)]; bs = np.array(bs, float)
        out[col] = {'rho': float(rho), 'auc': float(auc), 'rho_ci': (float(np.nanpercentile(bs[:, 0], 5)), float(np.nanpercentile(bs[:, 0], 95))), 'auc_ci': (float(np.nanpercentile(bs[:, 1], 5)), float(np.nanpercentile(bs[:, 1], 95)))}
    return out


def choose_architecture(a_shared, b_indep, col='D_epi'):
    """data-driven rule: 'shared' unless the independent ensemble is significantly better (its rho CI lower bound above the shared rho); 'drop_epi' when neither beats chance (the CI of the better one includes 0)."""
    A, B = a_shared[col], b_indep[col]
    if max(A['rho_ci'][1], B['rho_ci'][1]) <= 0 or (A['rho_ci'][0] <= 0 and B['rho_ci'][0] <= 0): return 'drop_epi'
    return 'independent' if B['rho_ci'][0] > A['rho'] and B['rho'] > A['rho'] else 'shared'


def mine_ood_thresholds(df, base: Policy | None = None, min_auc=0.6):
    """tau_ood and eps_max from a regime hold-out audit: the cut maximising Youden's J for 'harmful'; a score that does not beat chance by min_auc (itself reported) is disabled (inf)."""
    from sklearn.metrics import roc_curve, roc_auc_score
    base = base or Policy(); out = {}; pol = base
    for col, field_ in (('S_ood', 'tau_ood'), ('D_epi', 'eps_max')):
        if df.harmful.nunique() < 2 or df[col].nunique() < 2: out[col] = {'auc': float('nan'), 'cut': float('inf')}; continue
        auc = roc_auc_score(df.harmful, df[col]); fpr, tpr, thr = roc_curve(df.harmful, df[col]); cut = float(thr[np.argmax(tpr - fpr)]) if auc >= min_auc else float('inf'); out[col] = {'auc': float(auc), 'cut': cut}; pol = replace(pol, **{field_: cut})
    return pol, out


# ------------------------------------------------------------------------------------------------------------------------------------------------------------- repeats / spread estimator
def spread_reliability(obs, n_min=6, splits=20, seed=0):
    """split-half reliability of the two spread estimators on cells with >= n_min OK repeats: median |s1 - s2| / (s1 + s2) (lower = more reliable). Returns {'iqr': .., 'mad': .., 'best': name, 'cells': n}."""
    rng = np.random.default_rng(seed); key = obs.g * obs.K + obs.a; ok = obs.status == OK; vals = {}
    for k in np.unique(key[ok]):
        v = obs.t[ok & (key == k)]
        if len(v) >= n_min: vals[k] = v
    dis = {'iqr': [], 'mad': []}
    for v in vals.values():
        for _ in range(splits):
            p = rng.permutation(len(v)); h = len(v) // 2; A, B = v[p[:h]], v[p[h:2 * h]]
            f = {'iqr': lambda x: (np.quantile(x, .75) - np.quantile(x, .25)) / IQR_TO_SIGMA, 'mad': lambda x: MAD_TO_SIGMA * np.median(np.abs(x - np.median(x)))}
            for n_, fn in f.items(): s1, s2 = fn(A), fn(B); dis[n_].append(abs(s1 - s2) / (s1 + s2 + 1e-300))
    r = {n_: (float(np.median(v)) if v else float('nan')) for n_, v in dis.items()}; r['cells'] = len(vals); r['best'] = min(('iqr', 'mad'), key=lambda n_: r[n_] if r[n_] == r[n_] else 9.0); return r


def repeat_curve(obs, ns=None, spread='iqr', at=0.002, rt=0.05, es=2.0, trials=10, seed=0):
    """label-flip rate vs repeats per cell: the verdict of a pair of cells computed from two DISJOINT subsamples of n repeats each; fraction of pairs whose verdict differs. Returns (ns, flip)."""
    rng = np.random.default_rng(seed); key = obs.g * obs.K + obs.a; ok = obs.status == OK; cells = {}
    for k in np.unique(key[ok]): cells[k] = obs.t[ok & (key == k)]
    ng = {}; [ng.setdefault(int(k // obs.K), []).append(k) for k in cells]; nmax = max((len(v) for v in cells.values()), default=0) // 2
    ns = list(ns) if ns is not None else list(range(2, nmax + 1)); sg = (lambda x: (np.quantile(x, .75) - np.quantile(x, .25)) / IQR_TO_SIGMA) if spread == 'iqr' else (lambda x: MAD_TO_SIGMA * np.median(np.abs(x - np.median(x)))); flips = []
    for n in ns:
        f = []
        for g, ks in ng.items():
            ks = [k for k in ks if len(cells[k]) >= 2 * n]
            for i in range(len(ks)):
                for j in range(i + 1, len(ks)):
                    for _ in range(trials):
                        vs = []
                        for k in (ks[i], ks[j]):
                            p = rng.permutation(len(cells[k])); vs.append((cells[k][p[:n]], cells[k][p[n:2 * n]]))
                        va = verdict_sigma(np.median(vs[0][0]), sg(vs[0][0]), np.median(vs[1][0]), sg(vs[1][0]), at, rt, es); vb = verdict_sigma(np.median(vs[0][1]), sg(vs[0][1]), np.median(vs[1][1]), sg(vs[1][1]), at, rt, es); f.append(va != vb)
        flips.append(float(np.mean(f)) if f else float('nan'))
    return ns, flips


def suggest_repeats(ns, flips):
    """knee of the flip-rate curve (largest distance from the chord between the first and last point): more repeats beyond it buy little label stability."""
    ns = np.asarray(ns, float); f = np.asarray(flips, float); m = np.isfinite(f)
    if m.sum() < 3: return int(ns[m][-1]) if m.any() else None
    x = (ns[m] - ns[m][0]) / (ns[m][-1] - ns[m][0]); y = (f[m] - f[m][-1]) / (f[m][0] - f[m][-1] + 1e-12); d = (1 - x) - y; return int(ns[m][int(np.argmax(d))])
