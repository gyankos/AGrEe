"""Export of the boosted experts (gbm_censored.fit_quantiles + the ok classifier) to the JSON file the C++ side reads (computation_graph/components/nodes/ForeSum/ai/experts/gbm.hpp, experts::GbmModel), and the parity rows.

File "gbm_experts 1" (JSON):  features (the matrix columns without the route), routes (names; the categorical code of a route is its position), taus, init,
quantile (one lgb.Booster.dump_model() per tau: raw score, to which init[j] is added; the quantiles are sorted afterwards), ok {model: dump_model of the binary classifier | null, const}.
C++ reproduces  q = sort_j(raw_j(x) + init_j),  pok = sigmoid(raw_ok(x)).

write_parity(): rows X (matrix incl. route code), the Python q and pok, as CSV; `logds_gbm_parity <model.json> <parity.csv>` (C++) must reproduce them (default tolerance 1e-9).
"""
from __future__ import annotations
import json, math
import numpy as np

__all__ = ['export_gbm', 'python_predict', 'write_parity']


def _finite(o, where='model'):
    if isinstance(o, float) and not math.isfinite(o): raise ValueError(f'non-finite number in {where}: the C++ JSON reader cannot parse it')
    if isinstance(o, dict):
        for k, v in o.items(): _finite(v, f'{where}.{k}')
    elif isinstance(o, list):
        for v in o: _finite(v, where)


def export_gbm(mdl, path, features, routes, ok_model=None, ok_const=1.0):
    """mdl: gbm_censored.fit_quantiles result {'taus','init','models'}; features: the matrix columns without the route (route code = last column); routes: names in code order."""
    doc = dict(format='gbm_experts 1', features=list(features), routes=list(routes), taus=[float(t) for t in mdl['taus']], init=[float(i) for i in mdl['init']],
               quantile=[m.dump_model() for m in mdl['models']], ok=dict(model=ok_model.dump_model() if ok_model is not None else None, const=float(ok_const)))
    for m in doc['quantile']: m.pop('pandas_categorical', None)
    _finite(doc)
    with open(path, 'w') as f: json.dump(doc, f, allow_nan=False)
    return path


def python_predict(mdl, ok_model, X, ok_const=1.0):
    from logds.AGREE.models.expert_stack.trees.gbm import gbm_censored as G
    Q = G.predict_quantiles(mdl, X)
    p = ok_model.predict(np.asarray(X, float)) if ok_model is not None else np.full(len(Q), ok_const)
    return Q, p


def write_parity(path, X, Q, p):
    X = np.asarray(X, float); n, d = X.shape; k = Q.shape[1]
    with open(path, 'w') as f:
        f.write(f'{n} {d} {k}\n')
        for i in range(n):
            f.write(' '.join('nan' if math.isnan(v) else repr(float(v)) for v in X[i]) + ' | ' + ' '.join(repr(float(v)) for v in Q[i]) + ' | ' + repr(float(p[i])) + '\n')
    return path
