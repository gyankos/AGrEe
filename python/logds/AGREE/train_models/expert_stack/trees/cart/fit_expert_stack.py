#!/usr/bin/env python3
"""fit_expert_stack.py - fit the CART expert stack (L3) on a benchmark table, evaluate on the held-out cases, export for C++.

    python -m logds.AGREE.train_models.expert_stack.trees.cart.fit_expert_stack <table.csv> <test.csv> <test_est.csv> [--trees 30] [--leaf 3] [--max-leaf-nodes 64] [--lambda 1] [--export model.experts] [--seed 0] [--dump preds.csv] [--all] [--phase all|fwd|bwd]

Data preparation and evaluation are the ablation's (experiments.commons.ablation, prefix): samples = (case, delivered format), candidates = the routes measured on the sample, pick = argmin.
The model (features, forests, score rule, text format) is models.expert_stack.trees.cart.cart_experts. --all trains on every case (the model to ship; the evaluation then means nothing).
`run(argv)` returns the namespace (train, test, F2, evaluate, argmin_by, experts, picks, ...) for downstream fitters (student, cascade_real).
"""
import argparse, os, sys, gc, importlib.util
import numpy as np
from logds.AGREE.models.expert_stack.trees.cart import cart_experts as C

def parse(argv):
    ap = argparse.ArgumentParser(prog='fit_expert_stack')
    ap.add_argument('table'); ap.add_argument('test'); ap.add_argument('test_est')
    ap.add_argument('--trees', type=int, default=30); ap.add_argument('--leaf', type=int, default=3); ap.add_argument('--max-leaf-nodes', type=int, default=64)
    ap.add_argument('--lambda', dest='lam', type=float, default=1.0); ap.add_argument('--export', default=None, help='where C++ loads the experts from: a path ending in .bin = binary (fast to load), any other = the text format'); ap.add_argument('--export-text', default=None, help='ALSO write the text format here (optional: human-readable / diffable; C++ reads either)'); ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--dump', default=None); ap.add_argument('--all', action='store_true'); ap.add_argument('--phase', choices=['all', 'fwd', 'bwd'], default='all')
    ap.add_argument('--metrics', default=None, help='the held-out scores as JSON: the baselines of the ablation (best single route, fitted cost models) and this model')
    return ap.parse_args(argv)

def load_ablation_prefix(table, test, test_est, seed, phase):
    """executes the ablation's data preparation; returns its globals (R, train, test, F2, evaluate, argmin_by, ...)"""
    src = open(importlib.util.find_spec('logds.AGREE.experiments.commons.ablation').origin).read()
    old = sys.argv; sys.argv = ['ablation.py', table, test, test_est, '--seed', str(seed), '--phase', phase]
    ns = {'__name__': 'ablation_prefix'}
    try: exec(compile(src[:src.index('# ---- L1: CART decides')], 'ablation.py(prefix)', 'exec'), ns)
    finally: sys.argv = old
    return ns

def run(argv, quiet=False):
    b = parse(argv)
    ns = load_ablation_prefix(b.table, b.test, b.test_est, b.seed, b.phase)
    R, train, test, F2, evaluate, argmin_by = (ns[k] for k in ('R', 'train', 'test', 'F2', 'evaluate', 'argmin_by'))
    if b.all: train = R.copy()
    for _df in (R, train, test):   # memory: float32 halves the training copies (the features are cast to float32 anyway)
        _f = _df.select_dtypes('float64').columns; _df[_f] = _df[_f].astype(np.float32)
    gc.collect()
    feats = C.feature_names(F2)
    train = C.add_key(train.copy()); test = C.add_key(test.copy())
    experts = C.fit_experts(train, test, feats, b.trees, b.leaf, b.max_leaf_nodes, b.seed)
    t3 = C.score_frame(test, b.lam); picks = C.pick_by_score(test, t3, argmin_by)
    res = evaluate(f'L3c experts ({len(experts)}; trees {b.trees}, leaf {b.leaf}, max-leaf-nodes {b.max_leaf_nodes}, lambda {b.lam:g})', picks)
    out = [f"{res['level']}", f"  n {res['n']}  picked {res['picked_ms']:.1f} ms / oracle {res['oracle_ms']:.1f}  mean ratio x{res['mean_ratio']:.3f}  best {res['best_pct']:.1f}%  within5 {res['within5']:.1f}%  failing picks {res['failed']}  picks that ran: {res['ran_ms']:.1f} / {res['ran_orc']:.1f}"]
    nodes, ntrees = C.tree_stats(experts); out.append(f'  {nodes} tree nodes in {ntrees} trees')
    if b.dump: test[['sample', 'cand', 'key', 'mean', 'sd', 'pok', 'ms', 'ok']].to_csv(b.dump, index=False)
    if b.export: out.append(f'exported -> {b.export} ({C.export_experts(b.export, experts, feats) / 1e6:.1f} MB)')
    if b.export_text: out.append(f'exported (text) -> {b.export_text} ({C.write_experts(b.export_text, experts, feats) / 1e6:.1f} MB)')
    if b.metrics:
        import json
        json.dump([{k: (v if isinstance(v, str) else float(v)) for k, v in x.items()} for x in ns.get('results', []) + [res]], open(b.metrics, 'w'), indent=1)
    if not quiet: print('\n'.join(out))
    ns.update(dict(R=R, train=train, test=test, F2=F2, FEATS=feats, experts=experts, picks=picks, args=b)); return ns

if __name__ == '__main__': run(sys.argv[1:])
