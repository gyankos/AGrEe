"""Builds the small parity fixture (tests/data/gbm_parity.json + gbm_parity.csv): boosters trained with the repo's censored-quantile objective on synthetic data with a categorical column,
NaNs and a constant column, exported with export_gbm and evaluated in Python.  Run:  python -m logds.AGREE.data_gen.make_gbm_parity <outdir>  (needs lightgbm; the C++ test needs only the files)."""
import os, sys
import numpy as np


def main(out):
    import lightgbm as lgb
    from logds.AGREE.models.expert_stack.trees.gbm import gbm_censored as G, export_gbm as E
    rng = np.random.default_rng(7); n = 4000; R = 7
    x0, x1 = rng.normal(size=n), rng.lognormal(size=n); r = rng.integers(0, R, n).astype(float)
    X = np.column_stack([x0, x1, np.zeros(n), (x0 > 0).astype(float), r]); X[::13, 1] = np.nan
    y = 0.8 * x0 + 0.3 * np.log1p(np.nan_to_num(x1)) + (r % 3) - 1 + rng.normal(size=n) * 0.4
    mdl = G.fit_quantiles(X, y, rounds=12, num_leaves=7, min_data_in_leaf=20, cat=[4], seed=1)
    ok = (y + rng.normal(size=n) * .5 > -1.5).astype(float)
    okm = lgb.train(dict(objective='binary', learning_rate=.1, num_leaves=7, min_data_in_leaf=20, verbose=-1, seed=1, num_threads=1), lgb.Dataset(X, label=ok, categorical_feature=[4]), 10)
    Xt = np.vstack([X[:150], [[np.nan, np.nan, 0, 0, 3], [1e9, -1e9, 0, 1, 6], [0, 0, 0, 0, 100], [0, 0, 0, 0, -1], [0, 0, 0, 0, np.nan]]])
    names = ['f0', 'f1', 'zero', 'pin']; os.makedirs(out, exist_ok=True)
    E.export_gbm(mdl, os.path.join(out, 'gbm_parity.json'), names, [f'route{i}' for i in range(R)], ok_model=okm)
    Q, p = E.python_predict(mdl, okm, Xt); E.write_parity(os.path.join(out, 'gbm_parity.csv'), Xt, Q, p)
    print('rows', len(Xt), 'size', os.path.getsize(os.path.join(out, 'gbm_parity.json')) // 1024, 'KiB')



def make_student(out):
    """student fixture: arm-D student on synthetic data, exported + parity rows (tests/test_gbm.cpp, [student])"""
    import os
    from logds.AGREE.models.student import student_distill as S
    rng = np.random.default_rng(3); n, d, R = 600, 5, 6; X = np.abs(rng.normal(size=(n, d))) * [1, 10, 100, 1e3, 1e5]; W = rng.normal(size=(d, R)); Z = np.log1p(X) @ W * .3
    V = rng.random((n, R)) > .1; U = np.where(V, -Z, -np.inf); m = S.fit_student(X, U, V, Z, np.where(V, .9, .1), arm='D', epochs=15, hidden=16)
    S.export_student(m, [f'x{i}' for i in range(d)], [f'route{i}@{1 + i % 2}' for i in range(R)], os.path.join(out, 'student_parity.txt'), delta=.25, p_min=.5, ood_tau=4.0)
    S.write_student_parity(os.path.join(out, 'student_parity.csv'), m, np.vstack([X[:60], X[:5] * 1e3, np.zeros((1, d))]))


if __name__ == '__main__':
    out = sys.argv[1] if len(sys.argv) > 1 else 'tests/data'; main(out); make_student(out)
