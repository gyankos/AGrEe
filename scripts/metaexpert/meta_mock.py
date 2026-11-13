"""Mock world for the stage-1 teacher with KNOWN structure: analytic baseline est_a (a power law of size), bounded log-residual f_a(x), right-skewed noise, size-dependent failures (OOM-like), timeouts (right
censoring at a limit) and three components that sum to the total. Train on size u0 in (2, 3.5) and test inside / beyond the box."""
import numpy as np
from .meta import Obs, OK, TIMEOUT, FAIL

__all__ = ['make_meta_mock']


def make_meta_mock(G=300, K=4, reps=4, seed=0, u0_range=(2.0, 3.5), world_seed=0, limit=None, limit_q=0.85, d=5, skew=True):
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
