"""student_distill.py - the student distilled from the boosted experts (stage 2 of the LightGBM stack), with the ablation arms.

Teacher  = OUT-OF-FOLD predictions of the censored-quantile GBM (gbm_verifier.fit_predict per fold of tune_gbm_cv.make_folds: StratifiedGroupKFold on the BASE case), so no sample is scored
           by a booster that has seen its base case: q25 / q50 / q75 of ln(ms) and pok per (sample, candidate).
Targets  = per (sample, candidate a): valid_a = pok >= p_ok (the teacher's discard flag is d = 1 - valid), r_a = q50, sigma_a = (q75 - q25) / 1.349 (MAD-style spread),
           utility U_a = -(r_a + lam * sigma_a)  (-inf where discarded).
Student  = one trunk (case features -> hidden) and three heads of width R (one entry per candidate route@threads):
           util (routing): ListNet cross-entropy against softmax(U / tau) over the valid candidates, a focal weight on samples whose best two utilities are close (hard boundary) and a top-K hinge
                           (the teacher's winner a* must score above the K-th best other candidate, so the verifier always sees it);
           valid:          BCE against the teacher's pok (soft label);
           surr:           Huber against q50 on the valid candidates, weighted up on the high-margin samples (where K = 1 will be taken).
Runtime router (margin escalation): sort the util scores; K = 1 when  u1 - u2 > delta  and  valid_1 >= p_min  and OOD <= tau_ood  (the surrogate gives T_est = exp(surr_1)); else the top K in {2, 3} go to the
           GBM verifier (Q25/Q75 veto).  `choose_margin` picks delta on held-out samples: the smallest delta whose K = 1 picks agree with the teacher's winner in >= `agree` of the cases.
Ablation arms (evaluate_arms): A = ListNet on MEASURED times (the existing student), B = ListNet on teacher utility, C = B + focal + top-K hinge, D = C + validity + surrogate heads. Metrics against the teacher
           utility (and, in tune_gbm_cv's protocol, the measured ratio): winner-in-top-K rate for K = 1, 2, 3, mean utility regret of the top-1, share of K = 1 decisions at the chosen delta and their agreement.
"""
from __future__ import annotations
import numpy as np

__all__ = ['export_student', 'ood_score', 'write_student_parity', 'teacher_targets', 'fit_student', 'predict_student', 'choose_margin', 'evaluate_arms', 'oof_teacher']
SIG = 1.4826 / 1.0986  # MAD of a Laplace-like spread from the interquartile range: (q75 - q25) / 1.349 = IQR * 0.7413


def teacher_targets(oof, cands, lam=1.0, p_ok=0.5):
    """oof: DataFrame (sample, cand, q25, q50, q75, pok) -> (samples, U[n,R], valid[n,R], r50[n,R], pok[n,R]); candidates missing for a sample are invalid."""
    cid = {c: i for i, c in enumerate(cands)}; samples = list(dict.fromkeys(oof['sample'])); pos = {s: i for i, s in enumerate(samples)}
    n, R = len(samples), len(cands); U = np.full((n, R), -np.inf); V = np.zeros((n, R), bool); r = np.zeros((n, R)); P = np.zeros((n, R))
    for s, c, a, b, d, p in zip(oof['sample'], oof['cand'], oof['q25'], oof['q50'], oof['q75'], oof['pok']):
        if c not in cid: continue
        i, j = pos[s], cid[c]; r[i, j] = b; P[i, j] = p; V[i, j] = p >= p_ok
        if V[i, j]: U[i, j] = -(b + lam * max(d - a, 0.0) / 1.349)
    return samples, U, V, r, P


def oof_teacher(folds, fit_predict_fold):
    """folds: list of (train_frame, test_frame); fit_predict_fold(train, test) -> frame (sample, cand, q25, q50, q75, pok).  Returns the concatenated out-of-fold frame."""
    import pandas as pd
    return pd.concat([fit_predict_fold(tr, te) for tr, te in folds], ignore_index=True)


def _net(d, R, hidden, heads):
    import torch.nn as nn
    class Net(nn.Module):
        def __init__(s):
            super().__init__(); s.trunk = nn.Sequential(nn.Linear(d, hidden), nn.SiLU(), nn.Linear(hidden, hidden), nn.SiLU()); s.util = nn.Linear(hidden, R)
            s.valid = nn.Linear(hidden, R) if heads else None; s.surr = nn.Linear(hidden, R) if heads else None
        def forward(s, x):
            h = s.trunk(x); return s.util(h), (s.valid(h) if s.valid is not None else None), (s.surr(h) if s.surr is not None else None)
    return Net()


def fit_student(X, U, V, r50, pok, arm='D', K=3, tau=0.3, hidden=32, epochs=300, lr=3e-3, focal=2.0, gap0=0.3, hinge=0.2, hinge_w=1.0, delta_hi=0.3, huber=0.3, seed=7, T=None):
    """X [n,d] raw case features (transformed here: sign*log1p, standardised).  Arm 'A' needs T [n,R] = measured ln(ms) (NaN where not run) instead of the teacher utility."""
    import torch
    torch.manual_seed(seed); torch.set_num_threads(1)
    X = np.asarray(X, float); xt = np.sign(X) * np.log1p(np.abs(X)); mu, sd = xt.mean(0), xt.std(0) + 1e-9
    Xt = torch.tensor((xt - mu) / sd, dtype=torch.float32); n, R = V.shape
    if arm == 'A':
        assert T is not None; M = ~np.isnan(T); Ut = np.where(M, -np.nan_to_num(T), -np.inf)
    else: M = V.copy(); Ut = np.where(V, U, -np.inf)
    keep = M.any(1); Xt = Xt[keep]; Mt = torch.tensor(M[keep]); Uf = torch.tensor(np.where(M[keep], Ut[keep], 0.0), dtype=torch.float32)
    tgt = torch.softmax(torch.where(Mt, Uf / tau, torch.tensor(-1e9)), 1)
    srt = torch.sort(torch.where(Mt, Uf, torch.tensor(-1e9)), 1, descending=True).values; gap = (srt[:, 0] - srt[:, 1].clamp(min=-1e8)).clamp(max=10.0)   # best minus second best utility
    w_foc = 1.0 + (focal * torch.exp(-gap / gap0) if arm in 'CD' else 0.0)
    best = torch.where(Mt, Uf, torch.tensor(-1e9)).argmax(1)
    Vt = torch.tensor(pok[keep], dtype=torch.float32); Rt = torch.tensor(r50[keep], dtype=torch.float32)
    easy = (gap > delta_hi).float()
    net = _net(Xt.shape[1], R, hidden, arm == 'D'); opt = torch.optim.AdamW(net.parameters(), lr, weight_decay=1e-4); nn_ = len(Xt)
    for ep in range(epochs):
        perm = torch.randperm(nn_)
        for i in range(0, nn_, 128):
            j = perm[i:i + 128]; u, v, s = net(Xt[j]); u = u.masked_fill(~Mt[j], -1e9)
            loss = -(w_foc[j] * (tgt[j] * torch.log_softmax(u, 1)).sum(1)).mean() if arm in 'CD' else -(tgt[j] * torch.log_softmax(u, 1)).sum(1).mean()
            if arm in 'CD':   # top-K hinge: the teacher's winner must beat the K-th best OTHER candidate
                a = best[j]; ua = u.gather(1, a[:, None])[:, 0]; oth = u.scatter(1, a[:, None], -1e9); kth = torch.topk(oth, min(K, R - 1), 1).values[:, -1]
                loss = loss + hinge_w * (torch.relu(hinge + kth - ua) * (kth > -1e8)).mean()
            if arm == 'D':
                loss = loss + torch.nn.functional.binary_cross_entropy_with_logits(v, Vt[j])
                wv = (1.0 + 2.0 * easy[j])[:, None] * Mt[j]; loss = loss + (torch.nn.functional.huber_loss(s, Rt[j], delta=huber, reduction='none') * wv).sum() / wv.sum().clamp(min=1)
            opt.zero_grad(); loss.backward(); opt.step()
    return dict(net=net, mu=mu, sd=sd, arm=arm, R=R)


def predict_student(m, X):
    import torch
    X = np.asarray(X, float); xt = (np.sign(X) * np.log1p(np.abs(X)) - m['mu']) / m['sd']
    with torch.no_grad(): u, v, s = m['net'](torch.tensor(xt, dtype=torch.float32))
    return u.numpy(), (None if v is None else 1 / (1 + np.exp(-v.numpy()))), (None if s is None else s.numpy())


def choose_margin(u, U, V, agree=0.98, grid=None):
    """smallest delta whose K = 1 decisions (student margin u1 - u2 > delta) pick the teacher's winner in >= `agree` of the cases (held-out samples); returns (delta, share of K = 1, agreement)."""
    uu = np.where(V, u, -np.inf); o = np.argsort(-uu, 1); m = np.take_along_axis(uu, o[:, :1], 1)[:, 0] - np.take_along_axis(uu, o[:, 1:2], 1)[:, 0]
    win = np.where(V, U, -np.inf).argmax(1); hit = o[:, 0] == win; grid = np.quantile(m[np.isfinite(m)], np.linspace(0, 0.98, 50)) if grid is None else grid
    for d in grid:
        sel = m > d
        if sel.sum() >= 5 and hit[sel].mean() >= agree: return float(d), float(sel.mean()), float(hit[sel].mean())
    return float(np.inf), 0.0, float('nan')


def evaluate_arms(Xtr, tr, Xte, te, T_tr=None, arms='ABCD', K=3, **hp):
    """tr / te: (U, V, r50, pok) teacher targets of the training / held-out samples (the training ones OUT-OF-FOLD).  Returns {arm: metrics} against the held-out teacher utility."""
    out = {}
    for a in arms:
        m = fit_student(Xtr, *tr, arm=a, K=K, T=T_tr, **hp); u, v, s = predict_student(m, Xte); U, V = te[0], te[1]
        valid_any = V.any(1); uu = np.where(V, u, -np.inf); o = np.argsort(-uu, 1); win = np.where(V, U, -np.inf).argmax(1)
        top = lambda k: float(np.mean([win[i] in o[i, :k] for i in np.flatnonzero(valid_any)]))
        regret = float(np.mean([np.max(U[i][V[i]]) - U[i, o[i, 0]] if V[i, o[i, 0]] else np.nan for i in np.flatnonzero(valid_any)]))
        d, share, ag = choose_margin(u, U, V)
        r = dict(top1=top(1), top2=top(2), top3=top(3), regret_top1=regret, delta=d, share_k1=share, agree_k1=ag)
        if s is not None: i = np.flatnonzero(valid_any); j = o[i, 0]; ok = V[i, j]; r['surr_mae'] = float(np.abs(s[i, j] - te[2][i, j])[ok].mean()) if ok.any() else float('nan')
        out[a] = r
    return out


def _fmt(v): return ' '.join(f'{float(x):.9g}' for x in v)


def export_student(m, features, cands, path, tau=0.3, delta=None, p_min=0.5, ood_tau=None):
    """Writes the file experts::Student::load reads ("student 2": trunk + utility layers exactly as student_stack's 'student 1', then `head valid` / `head surr` and `router`).  `features` are the case-feature names of X's columns,
    `cands` the route@threads names of the R outputs; mu / sd are the standardisation of sign*log1p(x) fitted in fit_student."""
    net = m['net']; lin = lambda l: (l.weight.detach().double().numpy(), l.bias.detach().double().numpy())
    with open(path, 'w') as f:
        f.write('student 2\nfeatures ' + ' '.join(features) + '\n'); f.write('mu ' + _fmt(m['mu']) + '\n'); f.write('sd ' + _fmt(m['sd']) + '\n'); f.write(f'tau {tau:.9g}\nroutes {len(cands)}\n')
        for c in cands: f.write(c + '\n')
        def layer(kw, W, b):
            f.write(f'{kw} {W.shape[1]} {W.shape[0]}\n'); [f.write(_fmt(r) + '\n') for r in W]; f.write(_fmt(b) + '\n')
        for l in (net.trunk[0], net.trunk[2], net.util): layer('layer', *lin(l))
        if net.valid is not None: layer('head valid', *lin(net.valid)); layer('head surr', *lin(net.surr))
        if delta is not None: f.write(f'router delta {delta:.9g} pmin {p_min:.9g} ood {1e300 if ood_tau is None else ood_tau:.9g}\n')
    return path


def ood_score(m, X):
    """max |z| over the standardised inputs (the C++ Student::ood); choose ood_tau as a high quantile of this on the training inputs"""
    X = np.asarray(X, float); return np.abs((np.sign(X) * np.log1p(np.abs(X)) - m['mu']) / m['sd']).max(1)


def write_student_parity(path, m, X):
    u, v, s = predict_student(m, X); X = np.asarray(X, float); n, d = X.shape; R = u.shape[1]
    with open(path, 'w') as f:
        f.write(f'{n} {d} {R}\n')
        for i in range(n): f.write(_fmt(X[i]) + ' | ' + _fmt(u[i]) + ' | ' + _fmt(v[i]) + ' | ' + _fmt(s[i]) + f' | {float(ood_score(m, X[i:i+1])[0]):.9g}\n')
    return path
