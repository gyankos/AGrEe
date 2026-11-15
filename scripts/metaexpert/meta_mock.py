"""Mock world for the stage-1 teacher with KNOWN structure: analytic baseline est_a (a power law of size), bounded log-residual f_a(x), right-skewed noise, size-dependent failures (OOM-like), timeouts (right
censoring at a limit) and three components that sum to the total. Train on size u0 in (2, 3.5) and test inside / beyond the box."""
import numpy as np
from .meta import Obs, OK, TIMEOUT, FAIL

__all__ = ['make_meta_mock', 'load_profile', 'REAL_PROFILE']
import json, os
REAL_PROFILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'real_profile.json')


def load_profile(path=None):
    with open(path or REAL_PROFILE) as f: return json.load(f)



def make_meta_mock(G=300, K=4, reps=4, seed=0, u0_range=(2.0, 3.5), world_seed=0, limit=None, limit_q=0.85, d=5, skew=True, profile=None, sessions=(0,), unl_scale=None, est_scale=None):
    if profile is not None: return _realistic(G, K, reps, seed, u0_range, world_seed, limit, limit_q, d, profile, sessions, skew, unl_scale, est_scale)
    w = np.random.default_rng(world_seed); c = np.exp(w.normal(-3, .5, K)); pw = w.uniform(0.8, 1.6, K); b = w.normal(0.0, .25, K); W = w.normal(0, 1.0, (K, d - 1)); bias = w.normal(0, .35, K)
    s0 = np.linspace(0.05, 0.14, K); thr = np.full(K, np.inf); thr[1] = 3.3; thr[min(3, K - 1)] = 3.0 if K > 3 else 3.3; fr = w.dirichlet([8, 1.5, 1.5], K)
    rng = np.random.default_rng(seed); X = np.column_stack([rng.uniform(*u0_range, G)] + [rng.uniform(-1, 1, G) for _ in range(d - 1)])
    est = c[None] * 10.0 ** (pw[None] * (X[:, :1] - 2.0))                                              # (G,K) analytical ms
    f = b[None] + 0.35 * np.tanh(X[:, 1:] @ W.T) + bias[None] * np.tanh(X[:, :1] - 3.0)             # bounded residual
    sc = s0[None] * (1 + 0.5 / (1 + np.exp(-X[:, 1:2])))
    g = np.repeat(np.arange(G), K * reps); a = np.tile(np.repeat(np.arange(K), reps), G)
    gam = (rng.gamma(3.0, 1.0, len(g)) - 3.0) / np.sqrt(3.0) if skew else rng.normal(size=len(g)); eps = gam * sc[g, a]
    Tfull = est[g, a] * np.exp(f[g, a] + eps)
    if limit is None: limit = float(np.quantile(Tfull, limit_q))
    pfail = 1 / (1 + np.exp(-4 * (X[g, 0] - thr[a]))); fail = rng.random(len(g)) < pfail
    status = np.where(fail, FAIL, np.where(Tfull > limit, TIMEOUT, OK)).astype(np.int8)
    t = np.where(status == OK, Tfull, np.nan); lim = np.where(status == TIMEOUT, limit, np.nan)
    share = np.array([rng.dirichlet(fr[k] * 20) for k in a]); comps = np.where((status == OK)[:, None], share * Tfull[:, None], np.nan)
    obs = Obs(X, g, a, status, t, est, comps=comps, limit=lim, action_names=[f'act{i}' for i in range(K)])
    return obs, {'T_full': Tfull, 'limit': limit, 'f': f, 'est': est, 'pfail': pfail}


def _skewed_unit(rng, n, shape=3.0):
    """zero-median-free right-skewed noise standardised to unit robust sigma (gamma based)"""
    z = rng.gamma(shape, 1.0, n); z = z - np.median(z); return z / (1.4826 * np.median(np.abs(z)))


def _realistic(G, K, reps, seed, u0_range, world_seed, limit, limit_q, d, P, sessions, skew=True, unl_scale=None, est_scale=None):
    """The same world with the perturbations mined from the real data (mock_profile.py): the cost-model baseline misfit (per-action offset, size drift, a learnable smooth part and a persistent UNLEARNABLE per-cell error),
    a session offset (between-session jitter) shared by all rows of a session, per-row skewed noise with a heavy upward spike tail, row failures + size-driven OOM, and right-censoring at a limit.
    Rows of repeat j belong to session sessions[j % len(sessions)]: ONE training session vs several is the difference between 'trained once' and 'trained on repeated sessions'."""
    E, S, F = P['est_misfit'], P['sessions'], P['failures']; w = np.random.default_rng(world_seed); rng = np.random.default_rng(seed)
    c = np.exp(w.normal(-3, .5, K)); pw = w.uniform(0.8, 1.6, K); off = w.normal(E['route_offset_mean'], E['route_offset_sd'], K); slope = E['drift_per_decade_flops'] + w.normal(0, .1, K)
    es = P.get('mock_calibration', {}).get('est_scale', 1.0) if est_scale is None else est_scale; off = E['route_offset_mean'] + es * (off - E['route_offset_mean']); slope = E['drift_per_decade_flops'] + es * (slope - E['drift_per_decade_flops'])
    Wl = w.normal(0, 1.0, (K, d - 1)); learn_sd = float(np.sqrt(max(E['within_route_sd'] ** 2 - E['unlearnable_sd'] ** 2, 0.0))); us = P.get('mock_calibration', {}).get('unl_scale', 1.0) if unl_scale is None else unl_scale; unl_c = us * E.get('unlearnable_case_shared_sd', E['unlearnable_sd']); unl_r = us * E.get('unlearnable_route_within_case_sd', 0.0); unl = E['unlearnable_sd']; sig_s = S['pass_offset_sd']
    X = np.column_stack([rng.uniform(*u0_range, G)] + [rng.uniform(-1, 1, G) for _ in range(d - 1)])
    D = P.get('dependence'); SP = P.get('spike')
    if D and 'corr_diff_family_mean' in D:     # mined: query-shared shock + family shock (Gaussian) + route-specific SPIKE-AND-SLAB (tight bulk + regime-dependent spikes, predictable from the features)
        tot = us * E['unlearnable_sd']; r_all = float(np.clip(D['corr_diff_family_mean'], 0, .9)); r_fam = float(np.clip((D.get('corr_same_family_mean') or r_all) - r_all, 0, .9 - r_all)); nf = max(1, int(round(K / max(1.0, 133 / max(D.get('n_families', 19), 1)))))
        fam = np.arange(K) * nf // K
        if SP:
            share = float(SP['spike_share']); Wz = w.normal(0, 1, (K, d - 1)); Wz /= np.linalg.norm(Wz, axis=1, keepdims=True); Z = X[:, 1:] @ Wz.T; th = np.quantile(Z, 1 - share, axis=0); kap = 6.0 / max(float(Z.std()), 1e-9)
            pspk = 1 / (1 + np.exp(-kap * (Z - th[None]))); spk = rng.random((G, K)) < pspk; mag = rng.normal(SP['spike_median_offset'], SP['spike_sd'], (G, K))
            route = us * (SP['bulk_robust_sigma_median'] * rng.normal(size=(G, K)) + np.where(spk, mag, 0.0))
        else:
            df_t = float(np.clip(D.get('resid_t_df', 3.0), 2.5, 6.0)); route = tot * np.sqrt(max(1 - r_all - r_fam, 0)) * rng.standard_t(df_t, (G, K)) / np.sqrt(df_t / (df_t - 2))
        unlc = tot * (np.sqrt(r_all) * rng.normal(size=(G, 1)) + np.sqrt(r_fam) * rng.normal(size=(G, nf))[:, fam]) + route
    else: unlc = unl_c * rng.normal(size=(G, 1)) + unl_r * rng.normal(size=(G, K))
    thr = np.full(K, np.inf); case_fail = (F.get('rowmeasure') or {}).get('case_fail_rate', 0.07); big = u0_range[0] + (1 - case_fail) * (u0_range[1] - u0_range[0]); thr[1] = big
    if K > 3: thr[3] = big - 0.1 * (u0_range[1] - u0_range[0])
    est = c[None] * 10.0 ** (pw[None] * (X[:, :1] - 2.0))
    # learnable part = REGIME steps (route-specific axis-aligned thresholds with heavy-tailed Laplace amplitudes, the structure trees learn and that makes one route dominate a regime) + a smooth part
    nst = 4; sj = w.integers(0, d - 1, (K, nst)); st = w.uniform(-.7, .7, (K, nst)); amp = w.laplace(0, 1.0, (K, nst)); lrn = np.zeros((G, K))
    for k in range(K):
        for m in range(nst): lrn[:, k] += amp[k, m] * (X[:, 1 + sj[k, m]] > st[k, m])
    lrn = 0.8 * lrn / max(float(lrn.std()), 1e-9) + 0.6 * np.tanh(X[:, 1:] @ Wl.T / np.sqrt(d - 1)); lrn = lrn / max(float(lrn.std()), 1e-9)
    spread = P.get('route_spread', {}).get('within_case_sd_ln_ms_median')
    lnr = off[None] + slope[None] * (X[:, :1] - 2.0) + es * learn_sd * lrn + unlc     # ln(median time / est): learnable + persistent unlearnable (case-shared + route-within-case)
    if spread:      # rescale the action-level spread so the across-route sd of ln(median) within a case matches the real tables (the routes are far apart, not near-identical)
        lnmed = np.log(est) + lnr; cur = float(np.mean(lnmed.std(1))); act = np.log(c) + off; av = float(act.std()); other = np.sqrt(max(cur ** 2 - av ** 2, 0.0)); fct = np.sqrt(max(spread ** 2 - other ** 2, 0.0)) / max(av, 1e-9)
        shift = (act - act.mean()) * (fct - 1.0); est = est * np.exp(shift)[None]
    g = np.repeat(np.arange(G), K * reps); a = np.tile(np.repeat(np.arange(K), reps), G); rep = np.tile(np.arange(reps), G * K); sess = np.asarray(sessions)[rep % len(sessions)]
    soff = {s: np.random.default_rng(10_000 + int(s)).normal(0, sig_s) for s in set(int(x) for x in sess)}; so = np.array([soff[int(x)] for x in sess])
    sg = S['within_robust_sigma']; core = _skewed_unit(rng, len(g)) * sg if skew else rng.normal(size=len(g)) * sg
    out = rng.random(len(g)) < S['outlier_prob']; mag = np.exp(rng.normal(np.log(max(S['outlier_median_abs'], 1e-3)), 0.5, len(g))); sgn = np.where(rng.random(len(g)) < S['outlier_pos_share'], 1.0, -1.0); eps = core + np.where(out, sgn * mag, 0.0)
    Tfull = est[g, a] * np.exp(lnr[g, a] + so + eps)
    if limit is None: limit = float(np.quantile(Tfull, limit_q))
    pfail = F['table_non_ok_share'] + 1 / (1 + np.exp(-6 * (X[g, 0] - thr[a]))) * (1 - F['table_non_ok_share']); fail = rng.random(len(g)) < pfail
    status = np.where(fail, FAIL, np.where(Tfull > limit, TIMEOUT, OK)).astype(np.int8); t = np.where(status == OK, Tfull, np.nan); lim = np.where(status == TIMEOUT, limit, np.nan)
    share = np.array([rng.dirichlet([14, 3, 3]) for _ in range(len(g))]); comps = np.where((status == OK)[:, None], share * Tfull[:, None], np.nan)
    obs = Obs(X, g, a, status, t, est, comps=comps, limit=lim, action_names=[f'act{i}' for i in range(K)], session=sess)
    return obs, {'T_full': Tfull, 'limit': limit, 'lnr': lnr, 'est': est, 'pfail': pfail, 'session_offsets': soff}


# ---------------------------------------------------------------------------------------------------------------------------------------------------------- calibration against the real reference models
def reference_scores(obs_tr, obs_te, seed=0):
    """What the project's reference models achieve on a (mock or real) held-out set: per-route forests of ln(time) (30 trees, leaf 3 = the CART experts) and argmin of the cost-model estimate. Mean ratio of the picked median to the
    best measured median per query, best-pick share, within-5% share."""
    from sklearn.ensemble import RandomForestRegressor
    K = obs_tr.K; ok = obs_tr.status == OK; models = {}
    for k in range(K):
        s = ok & (obs_tr.a == k)
        if s.sum() >= 5: models[k] = RandomForestRegressor(n_estimators=30, min_samples_leaf=3, n_jobs=1, random_state=seed).fit(obs_tr.Xg[obs_tr.g[s]], np.log(obs_tr.t[s]))
    c = obs_te.cells(); out = {'experts': [], 'est': []}
    for g, idx in obs_te.cells_by_group().items():
        okc = idx[c['n_ok'][idx] > 0]
        if len(okc) < 2: continue
        acts = c['a'][okc]; best = c['med'][okc].min()
        pe = np.array([models[a].predict(obs_te.Xg[g][None])[0] if a in models else np.inf for a in acts]); pc = obs_te.est[g, acts]
        out['experts'].append(c['med'][okc][int(np.argmin(pe))] / best); out['est'].append(c['med'][okc][int(np.argmin(pc))] / best)
    f = lambda v: (lambda v: {'mean_ratio': float(v.mean()), 'p50': float(np.quantile(v, .5)), 'p90': float(np.quantile(v, .9)), 'p99': float(np.quantile(v, .99)), 'best_pct': 100 * float(np.mean(v <= 1 + 1e-12)), 'within5_pct': 100 * float(np.mean(v <= 1.05))})(np.array(v))
    return {'experts': f(out['experts']), 'est': f(out['est'])}


def _qloss(sc, tg):
    """distribution distance on QUANTILES, not on the mean (the mean of a heavy-tailed ratio is dominated by the tail): log-ratio errors of p90 / p99 and of the unclipped-shares (within-5%) via logit-free absolute difference in points/100"""
    l = 0.0
    for k in ('experts', 'est'):
        a_, t = sc[k], tg[k]; l += (np.log(a_['p90']) - np.log(t['p90'])) ** 2 + 0.5 * (np.log(a_['p99']) - np.log(t['p99'])) ** 2 + ((a_['within5_pct'] - t['within5_pct']) / 25) ** 2 + ((a_['best_pct'] - t['best_pct']) / 25) ** 2
    return float(l)


def calibrate_unlearnable(P, G=500, K=15, reps=3, seed=0, grid=(0.6, 0.9, 1.3, 1.8), est_grid=(1.0, 1.5, 2.1, 3.0)):
    """fit (unl_scale, est_scale) to the real distribution of regret ON ONE PROTOCOL: per-route forests (the project's expert settings) OOF and the cost-model argmin, on the same real queries (mine_dependence -> P['oof_regret_forests'], P['oof_regret_est']);
    the loss is on p90 / p99 / best-pick / within-5% of both (mean ratio is NOT fitted: it is tail-dominated). Coarse grid then one refinement around the best cell."""
    tg = {'experts': P['oof_regret_forests'], 'est': P['oof_regret_est']}; hist = []
    def gen(us_, es_):
        tr, it = make_meta_mock(G=G, K=K, reps=reps, seed=seed + 1, profile=P, unl_scale=us_, est_scale=es_, limit_q=0.999); te, _ = make_meta_mock(G=G // 2, K=K, reps=reps, seed=seed + 2, profile=P, unl_scale=us_, est_scale=es_, sessions=(7,), limit=it['limit']); return reference_scores(tr, te, seed)
    def run(us_l, es_l):
        best = None
        for u in us_l:
            for e in es_l:
                sc = gen(u, e); l = _qloss(sc, tg); hist.append({'unl_scale': u, 'est_scale': e, 'loss': l})
                if best is None or l < best[0]: best = (l, u, e, sc)
        return best
    b = run(grid, est_grid); u0, e0 = b[1], b[2]; b = min(b, run([u0 * f for f in (0.7, 1.0, 1.4)], [e0 * f for f in (0.7, 1.0, 1.4)]), key=lambda x: x[0])
    return b[1], b[2], {'final': b[3], 'loss': b[0], 'targets': tg, 'search': hist}


if __name__ == '__main__':
    import argparse; ap = argparse.ArgumentParser(); ap.add_argument('cmd', choices=['calibrate']); ap.add_argument('--profile', default=REAL_PROFILE); a = ap.parse_args(); P = load_profile(a.profile)
    us, es, rep = calibrate_unlearnable(P); P['mock_calibration'] = {'unl_scale': us, 'est_scale': es, 'achieved': rep['final'], 'loss': rep['loss'], 'targets': rep['targets'], 'search': rep['search']}; json.dump(P, open(a.profile, 'w'), indent=1); print(json.dumps(P['mock_calibration'], indent=1))
