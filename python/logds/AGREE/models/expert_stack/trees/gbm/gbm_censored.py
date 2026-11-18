"""gbm_censored.py - boosted quantile experts with a smooth, right-censored pinball objective (LightGBM custom objective).

Target y = ln(T / est) (or ln T). A row is CENSORED when only a lower bound is known: the run timed out, or a reference time (Python) was turned into a timeout
(meta.censor_at_reference).  For a censored row `y` holds the bound c and the true value is >= c.

Loss per row, u = y - f, tau = quantile level, delta = smoothing width:
  uncensored : smooth pinball.  psi(u) = tau (u > delta), tau-1 (u < -delta), linear in between;  dL/df = -psi(u)
  censored   : one-sided.  The truth is >= c, so a prediction f < c is pushed up by tau (smoothed over +-delta); f >= c gets NO gradient
               (the row says nothing about f being too high).  This is a conservative simplification of Portnoy's redistribution, not the exact censored
               quantile estimator: with heavy censoring it biases the quantile low, never high.
Hessian: the pinball loss is piecewise linear (true hessian 0), and a custom objective loses LightGBM's built-in leaf renewal, so a CONSTANT hessian
(default 1.0) is used; the leaf value is then the mean of -grad, a bounded step in [-1, 1] per round.
init_score: a custom objective gets no boost_from_average, so each quantile starts from the (censoring-aware) empirical quantile of y.
Trees are flat outside the training range: the model does NOT extrapolate in n.  Feed it a baseline-corrected target if scaling must be carried.

LightGBM >= 4: the callable goes in params['objective'] with signature (preds, dataset) -> (grad, hess) for lgb.train.
Only numpy is needed for the loss; lightgbm is imported lazily by fit/predict."""
from __future__ import annotations
import numpy as np

TAUS = (0.25, 0.5, 0.75, 0.9)


def smooth_psi(u, tau, delta):
    """derivative of the smoothed pinball loss in u (u = y - f)."""
    u = np.asarray(u, float)
    return np.where(u > delta, tau, np.where(u < -delta, tau - 1.0, 0.5 * (2 * tau - 1.0) + u / (2 * delta)))


def smooth_loss(u, tau, delta):
    u = np.asarray(u, float)
    mid = 0.5 * (2 * tau - 1.0) * u + u * u / (4 * delta)
    hi = 0.5 * (2 * tau - 1.0) * delta + delta / 4 + tau * (u - delta)
    lo = -0.5 * (2 * tau - 1.0) * delta + delta / 4 + (tau - 1.0) * (u + delta)
    return np.where(u > delta, hi, np.where(u < -delta, lo, mid))


def cens_psi(u, tau, delta):
    """one-sided derivative for a right-censored row: push up only when f < c."""
    return tau * np.clip((np.asarray(u, float) + delta) / (2 * delta), 0.0, 1.0)


def cens_loss(u, tau, delta):
    u = np.asarray(u, float)
    mid = tau * (u + delta) ** 2 / (4 * delta)
    return np.where(u >= delta, tau * (u), np.where(u <= -delta, 0.0, mid))


def grad_hess(y, f, tau, delta, cens=None, hess=1.0, w=None):
    """gradient / hessian of the (censored) smooth pinball loss w.r.t. the raw margin f."""
    y = np.asarray(y, float); f = np.asarray(f, float); u = y - f
    psi = smooth_psi(u, tau, delta)
    if cens is not None:
        cens = np.asarray(cens, bool)
        psi = np.where(cens, cens_psi(u, tau, delta), psi)
    g = -psi; h = np.full_like(g, float(hess))
    if w is not None:
        w = np.asarray(w, float); g = g * w; h = h * w
    return g, h


def init_quantile(y, tau, cens=None):
    """censoring-aware starting point: censored rows count as 'above' their bound (Kaplan-Meier style product-limit quantile)."""
    y = np.asarray(y, float)
    if cens is None or not np.any(cens): return float(np.quantile(y, tau))
    cens = np.asarray(cens, bool); o = np.argsort(y, kind="stable"); ys, cs = y[o], cens[o]
    n = len(ys); surv = 1.0; at_risk = n
    for i in range(n):
        if not cs[i]:
            surv *= 1.0 - 1.0 / at_risk
            if 1.0 - surv >= tau: return float(ys[i])
        at_risk -= 1
    return float(ys[-1])  # quantile beyond the last uncensored time: the largest observed value


def make_objective(tau, delta, cens=None, hess=1.0, w=None):
    """closure for lgb.train: params['objective'] = make_objective(...).  Arrays must align with the training Dataset rows."""
    def obj(preds, dataset):
        return grad_hess(dataset.get_label(), preds, tau, delta, cens, hess, w)
    return obj


def _lgb():
    try:
        import lightgbm as lgb
    except ImportError as e:  # pragma: no cover
        raise ImportError("lightgbm is required for fit_quantiles/predict_quantiles (pip install lightgbm)") from e
    return lgb


def fit_quantiles(X, y, cens=None, taus=TAUS, delta=0.1, rounds=300, lr=0.05, num_leaves=15, min_data_in_leaf=20,
                  feature_fraction=0.8, bagging_fraction=0.8, hess=1.0, w=None, cat=None, seed=0, extra=None):
    """one booster per quantile level; returns {'taus', 'init', 'models'}.  `cat` = categorical column indices (e.g. the route id)."""
    lgb = _lgb(); X = np.asarray(X, float); y = np.asarray(y, float)
    prm = dict(learning_rate=lr, num_leaves=num_leaves, min_data_in_leaf=min_data_in_leaf, feature_fraction=feature_fraction,
               bagging_fraction=bagging_fraction, bagging_freq=1, verbose=-1, seed=seed, num_threads=1, **(extra or {}))
    models, init = [], []
    for tau in taus:
        i0 = init_quantile(y, tau, cens); init.append(i0)
        ds = lgb.Dataset(X, label=y, init_score=np.full(len(y), i0), categorical_feature=cat if cat else "auto", free_raw_data=False)
        models.append(lgb.train({**prm, "objective": make_objective(tau, delta, cens, hess, w)}, ds, num_boost_round=rounds))
    return dict(taus=tuple(taus), init=init, models=models)


def predict_quantiles(model, X):
    """(n, len(taus)) predictions, sorted along the quantile axis so they never cross."""
    X = np.asarray(X, float)
    P = np.stack([m.predict(X, raw_score=True) + i0 for m, i0 in zip(model["models"], model["init"])], 1)
    return np.sort(P, 1)
