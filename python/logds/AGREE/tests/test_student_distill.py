import numpy as np, pytest
torch = pytest.importorskip('torch')
from logds.AGREE.models.student import student_distill as S


def synth(n, R=6, d=5, seed=0):
    rng = np.random.default_rng(seed); X = rng.normal(size=(n, d)); W = np.random.default_rng(123).normal(size=(d, R))   # the SAME rule for every seed
    r = X @ W * 0.5 + rng.normal(size=(n, R)) * 0.05 + np.arange(R) * 0.1; sig = np.full((n, R), 0.1); pok = np.where(rng.random((n, R)) < 0.1, 0.1, 0.95); V = pok >= 0.5
    U = np.where(V, -(r + sig), -np.inf); return X, (U, V, r, pok)


def test_arms_learn_and_top_k_covers_winner():
    X, tr = synth(1500); Xe, te = synth(400, seed=1)
    out = S.evaluate_arms(X, tr, Xe, te, arms='BCD', epochs=60)
    for a, r in out.items(): assert r['top3'] >= r['top1'] >= 0.3 and r['top3'] > 0.8, (a, r)
    assert out['D']['surr_mae'] < 0.5


def test_teacher_targets_mask_and_margin():
    import pandas as pd
    oof = pd.DataFrame(dict(sample=['s1', 's1', 's2'], cand=['a@1', 'b@1', 'a@1'], q25=[0, 0, 1], q50=[.1, .2, 1.], q75=[.2, .2, 1.1], pok=[.9, .2, .8]))
    s, U, V, r, P = S.teacher_targets(oof, ['a@1', 'b@1'])
    assert s == ['s1', 's2'] and V.tolist() == [[True, False], [True, False]] and np.isneginf(U[0, 1]) and np.isneginf(U[1, 1])
    X, tr = synth(600); u = np.where(tr[1], tr[0], -9)
    d, share, ag = S.choose_margin(u, *tr[:2]); assert ag >= 0.98 or np.isinf(d)
