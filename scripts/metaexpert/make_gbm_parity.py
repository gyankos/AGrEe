"""Builds the small parity fixture (tests/data/gbm_parity.json + gbm_parity.csv): boosters trained with the repo's censored-quantile objective on synthetic data with a categorical column,
NaNs and a constant column, exported with export_gbm and evaluated in Python.  Run:  python -m metaexpert.make_gbm_parity <outdir>  (needs lightgbm; the C++ test needs only the files)."""
import os, sys
import numpy as np


def main(out):
    import lightgbm as lgb
    from metaexpert import gbm_censored as G, export_gbm as E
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


if __name__ == '__main__': main(sys.argv[1] if len(sys.argv) > 1 else 'tests/data')
