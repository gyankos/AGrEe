"""Correctness tests of the dual-head expert on MOCK data with known medians/scales. Run: taskset -c 1 python -m pytest scripts/metaexpert/tests -q  (from the repo root)."""
import math, os, sys, importlib.util
import numpy as np, pytest
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))
import torch
torch.set_num_threads(1)
from metaexpert import (make_mock, split_groups, TorchDualHead, TwoStageModel, FunctionModel, evaluate, decide, decide_stats, truth_verdict, build_pairs, laplace_nll_np,
                        stats_from_head, CLEAR_WINNER, COMPARABLE, COMPARABLE_NEGLIGIBLE, COMPARABLE_NOISE, INCONCLUSIVE, load_table, Dataset)
LN2 = math.log(2)


def oracle(truth):
    ms, bs = truth['m_star'], truth['b_star']; return FunctionModel(lambda X, a: None)   # replaced per dataset below


def oracle_for(ds, truth):
    key = {tuple(np.round(ds.Xg[i], 9)): i for i in range(len(ds.Xg))}
    def f(X, a): gi = np.array([key[tuple(np.round(r, 9))] for r in X]); return truth['m_star'][gi, a], truth['b_star'][gi, a]
    return FunctionModel(f)


def test_laplace_nll_minimised_at_true_scale_and_median():
    rng = np.random.default_rng(0); y = rng.laplace(2.0, 0.3, 200000)
    bs = np.linspace(.1, .6, 51); nll = [laplace_nll_np(y, 2.0, b).mean() for b in bs]; assert abs(bs[int(np.argmin(nll))] - 0.3) < 0.02
    ms = np.linspace(1.5, 2.5, 101); nll = [laplace_nll_np(y, m, .3).mean() for m in ms]; assert abs(ms[int(np.argmin(nll))] - 2.0) < 0.02


def test_mad_conversion_laplace_median_abs_dev_is_b_ln2():
    rng = np.random.default_rng(1); b = 0.2; y = rng.laplace(0, b, 400000); assert abs(np.median(np.abs(y)) - b * LN2) < 2e-3
    X, sigma, _ = stats_from_head(np.log(10.0), b); t = np.exp(np.log(10.0) + y); mad_t = np.median(np.abs(t - np.median(t)))
    assert abs(sigma / 1.4826 - mad_t) / mad_t < 0.06      # X sinh(b ln2) ~ MAD of t (first-order)


def test_truth_verdict_matches_project_bench_common():
    p = os.path.join(os.path.dirname(__file__), '..', '..', 'bench_common.py')
    spec = importlib.util.spec_from_file_location('bench_common', p)
    try: bc = importlib.util.module_from_spec(spec); spec.loader.exec_module(bc)
    except Exception as e: pytest.skip(f'bench_common not importable: {e}')
    rng = np.random.default_rng(2)
    for _ in range(3000):
        a, b = rng.uniform(.01, 5, 2); ma, mb = rng.uniform(0, .3, 2) * np.array([a, b]) * rng.choice([0, 1, 1, 1])
        assert truth_verdict(a, ma, b, mb) == bc.verdict(a, ma, b, mb)


def test_three_states():
    X = np.array([1.0, 2.0, 1.0004]); s = np.array([.01, .01, .01])   # clear: 1.0 vs 1.0004 are negligible; use pairs separately
    pick, st, th, _ = decide_stats(np.array([1.0, 2.0]), np.array([.01, .01]), k=0.5, policy='conservative'); assert st == CLEAR_WINNER and pick == 0 and abs(th - (1.0 + .005)) < 1e-12
    pick, st, _, _ = decide_stats(np.array([1.0, 1.02]), np.array([.001, .2]), policy='conservative'); assert st == COMPARABLE and pick == 0                # tiny gap -> most stable
    pick, st, _, (a1, a2) = decide_stats(np.array([1.0, 1.02]), np.array([.2, .001]), policy='conservative'); assert st == COMPARABLE and pick == a2 or pick == a1   # stable one chosen among {a1,a2}
    assert decide_stats(np.array([1.0, 1.02]), np.array([.2, .001]), policy='conservative')[0] == 1                                                              # the stable one, even if not the lowest median
    pick, st, _, (a1, a2) = decide_stats(np.array([1.0, 3.0]), np.array([2.0, 2.0]), policy='conservative'); assert st == INCONCLUSIVE and pick == a2          # big gap but noise: fallback a2
    assert decide_stats(np.array([1.0, 3.0]), np.array([2.0, 2.0]), inconclusive='a1', policy='conservative')[0] == a1 and decide_stats(np.array([1.0, 3.0]), np.array([2.0, 2.0]), inconclusive='median', policy='conservative')[0] == 0
    assert decide(np.log([1.0]), [.05], policy='conservative')[1] == 4          # SINGLE_VALID                                                                                  # a single candidate


def test_status_agrees_with_project_verdict_on_the_pair():
    rng = np.random.default_rng(3); n = 0
    for _ in range(4000):
        Xv = rng.uniform(.05, 3, 2); sig = Xv * rng.uniform(0, .5, 2) * rng.choice([0, 1])
        pick, st, _, (a1, a2) = decide_stats(Xv, sig, policy='conservative')
        v = truth_verdict(Xv[a1], sig[a1] / 1.4826, Xv[a2], sig[a2] / 1.4826)
        assert (st == CLEAR_WINNER) == (v in ('A', 'B')); assert (st == INCONCLUSIVE) == (v == 'inconclusive')
        if st == CLEAR_WINNER: assert v == 'A' and Xv[a1] < Xv[a2]      # U-order == median-order whenever the pair is separated (effect size >= 2)
        n += 1
    assert n == 4000


def test_tie_set_policy_picks_most_stable_among_all_indistinguishable():
    X = np.array([1.00, 1.001, 1.05, 5.0]); s = np.array([.002, .002, .0005, .01]); p_pair = decide_stats(X, s, policy='conservative')[0]; p_set = decide_stats(X, s, policy='conservative', tie='set')[0]
    assert p_set == 2 and p_pair in (0, 1)


def test_scale_invariance_of_the_median_head():
    ds, _ = make_mock(G=120, K=4, d=4, reps=2, seed=3); ds6, _ = make_mock(G=120, K=4, d=4, reps=2, seed=3, t_scale=1e6)
    m1 = TorchDualHead(epochs=8, beta=0.0, seed=1).fit(ds); m2 = TorchDualHead(epochs=8, beta=0.0, seed=1).fit(ds6)
    a, _ = m1.predict(ds.Xg[ds.g], ds.a); b, _ = m2.predict(ds6.Xg[ds6.g], ds6.a); assert np.max(np.abs((b - math.log(1e6)) - a)) < 1e-3


@pytest.fixture(scope='module')
def world():
    ds, truth = make_mock(G=700, K=5, d=6, reps=3, seed=11); tr, te = split_groups(ds, .3, seed=5); return ds, truth, tr, te


def test_torch_recovers_median_and_scale(world):
    ds, truth, tr, te = world; m = TorchDualHead(epochs=60, beta=0.0, seed=0).fit(tr)
    cm, cb = m.predict(te.Xg[te.g], te.a)
    # compare with the generating law through the cells' known (m*, b*): rebuild the truth for the held-out queries by matching the features
    key = {tuple(np.round(ds.Xg[i], 9)): i for i in range(len(ds.Xg))}; gi = np.array([key[tuple(np.round(r, 9))] for r in te.Xg[te.g]])
    mt, bt = truth['m_star'][gi, te.a], truth['b_star'][gi, te.a]
    assert np.mean(np.abs(cm - mt)) < 0.13 and np.mean(np.abs(cm - mt)) < 0.25 * np.std(mt); assert np.corrcoef(np.log(cb), np.log(bt))[0, 1] > 0.8; assert 0.6 < np.median(cb / bt) < 1.6
    S, _ = evaluate(m, te); assert 0.40 < S['coverage50'] < 0.62 and 0.84 < S['coverage90'] < 0.96


def test_two_stage_forest_recovers_median_and_scale(world):
    ds, truth, tr, te = world; m = TwoStageModel(seed=0).fit(tr); S, _ = evaluate(m, te)
    assert S['log_mae_median'] < 0.2; assert 0.35 < S['coverage50'] < 0.7


def test_ranking_loss_improves_pair_ordering_on_winning_pairs(world):
    ds, truth, tr, te = world
    base = TorchDualHead(epochs=25, beta=0.0, seed=2, hidden=(32, 32)).fit(tr); rk = TorchDualHead(epochs=25, beta=3.0, seed=2, hidden=(32, 32)).fit(tr)
    Sb, _ = evaluate(base, te); Sr, _ = evaluate(rk, te); assert Sr['pairs'] > 50
    assert Sr['pair_acc_median'] >= Sb['pair_acc_median'] - 0.01 and Sr['pair_acc_median'] > 0.9; assert rk.history[-1][2] <= rk.history[0][2] + 1e-6


def test_build_pairs_only_contains_verdict_winners(world):
    ds, _, tr, _ = world; c = tr.cells(); W, L = build_pairs(tr, max_per_group=10 ** 9); assert len(W) > 100
    for w, l in list(zip(W, L))[:400]:
        assert c['g'][w] == c['g'][l] and truth_verdict(c['med'][w], c['mad'][w], c['med'][l], c['mad'][l]) == 'A'


def test_oracle_has_zero_regret_and_the_dual_policy_beats_random(world):
    ds, truth, tr, te = world; key = {tuple(np.round(ds.Xg[i], 9)): i for i in range(len(ds.Xg))}
    def f(X, a): gi = np.array([key[tuple(np.round(r, 9))] for r in X]); return truth['m_star'][gi, a], truth['b_star'][gi, a]
    So, _ = evaluate(FunctionModel(f), te); assert So['median']['regret_mean_pct'] < 6          # the measured medians (3 repeats) are noisy, so not exactly 0
    m = TorchDualHead(epochs=40, beta=1.0, seed=0).fit(tr); S, df = evaluate(m, te)
    rng = np.random.default_rng(0); c = te.cells(); rr = []
    for g, idx in te.cells_by_group().items(): rr.append(c['med'][rng.choice(idx)] / c['med'][idx].min())
    assert S['dual']['regret_mean_pct'] < 100 * (np.mean(rr) - 1) / 3 and S['dual']['within5_pct'] > 55; assert abs(sum(S['status_pct'].values()) - 100) < 1e-6
    assert S['clear_precision_pct'] > 85 and {'clear_winner', 'comparable_negligible', 'comparable_noise', 'inconclusive_high_variance'} <= set(S['status_pct'])


def test_near_tie_world_picks_the_stable_action():
    """Policy logic on the TRUE (m, b): actions 1 and 2 have the same median, action 2 four times the noise. Whenever they are the best two, the dual policy must take 1 (the stable one) far more often than 2.
    (A learned model with ~10 % median error cannot resolve 2 % ties, so this checks the policy, not the fit.)"""
    ds, truth = make_mock(G=500, K=3, d=4, reps=3, seed=4); f = oracle_for(ds, truth); c = ds.cells(); mm, bb = f.predict(ds.Xg[c['g']], c['a']); X, s, U = stats_from_head(mm, bb); n1 = n2 = 0
    for g, idx in ds.cells_by_group().items():
        sel = np.array(sorted(idx, key=lambda i: c['a'][i]))
        p = decide_stats(X[sel], s[sel], policy='conservative')[0]; o = np.argsort(U[sel])[:2]
        if set(c['a'][sel][o]) == {1, 2}: n1 += c['a'][sel][p] == 1; n2 += c['a'][sel][p] == 2
    assert n1 + n2 > 20 and n1 > 3 * n2


def test_loader_reads_a_route_table_and_treats_files_as_repeats(tmp_path):
    import pandas as pd
    rows = []
    for rep in range(2):
        for case in ('c1', 'c2'):
            for algo, ms in (('r.a', 1.0), ('r.b', 2.0)):
                rows.append({'case': case, 'route': algo, 'algo': algo, 'bwd': 0, 'ms': ms * (1 + .01 * rep) * (1 + (case == 'c2')), 'status': 'ok', 'N': 10 if case == 'c1' else 20, 'k': 3})
    rows.append({'case': 'c1', 'route': 'r.c', 'algo': 'r.c', 'bwd': 0, 'ms': 0.0, 'status': 'failed', 'N': 10, 'k': 3})
    for i in range(2): pd.DataFrame([r for j, r in enumerate(rows) if (j // 4) % 2 == i or True][i::2]).to_csv(tmp_path / f't{i}.csv', index=False)
    pd.DataFrame(rows).to_csv(tmp_path / 'all.csv', index=False)
    ds = load_table(str(tmp_path / 'all.csv')); assert ds.Xg.shape == (2, 2) and set(ds.feature_names) == {'N', 'k'} and ds.n_actions == 2 and len(ds.t) == 8
    c = ds.cells(); assert len(c['med']) == 4 and (c['cnt'] == 2).all()
    ds2 = load_table([str(tmp_path / 't0.csv'), str(tmp_path / 't1.csv')]); assert len(ds2.t) >= 4


# ----------------------------------------------------------------------------------------------------------------------------------------- speed-first policy (default)
def test_speed_first_always_commits_to_the_fastest_valid_median_and_reports_four_states():
    one = lambda X, sg: decide_stats(np.array(X, float), np.array(sg, float))
    pick, st, th, (a1, a2) = one([1.0, 3.0], [.01, .01]); assert (pick, a1, a2, st) == (0, 0, 1, CLEAR_WINNER) and th == 1.0               # T/T
    pick, st, *_ = one([1.0, 1.01], [.0001, .0001]); assert pick == 0 and st == COMPARABLE_NEGLIGIBLE                                    # T/F  consistent but below T_prac
    pick, st, *_ = one([1.0, 1.01], [.2, .2]); assert pick == 0 and st == COMPARABLE_NOISE                                              # F/F
    pick, st, *_ = decide_stats(np.array([1.0, 3.0]), np.array([1.5, 1.5]), eta_max=10.0); assert pick == 0 and st == INCONCLUSIVE                                                   # F/T  big gap, high jitter: STILL a1
    assert decide_stats(np.array([1.0, 3.0]), np.array([.01, .01]), k=0.5)[2] == pytest.approx(1.005)                                  # T_hat = X + k sigma


def test_speed_first_equals_argmin_median_when_every_candidate_is_below_the_guardrail():
    rng = np.random.default_rng(5)
    for _ in range(500):
        X = rng.uniform(.1, 5, 6); sg = X * rng.uniform(0, .4, 6); assert decide_stats(X, sg, eta_max=0.5)[0] == int(np.argmin(X))


def test_guardrail_drops_wildly_jittery_candidates_and_falls_back_to_the_least_jittery():
    X = np.array([1.0, 2.0, 3.0]); sg = np.array([2.0, .1, .1]); assert decide_stats(X, sg, eta_max=0.5)[0] == 1                       # the fastest has 200 % jitter: excluded
    assert decide_stats(X, sg, eta_max=10.0)[0] == 0                                                                                     # ceiling raised: it is eligible again
    sg = np.array([4.0, 3.0, 9.0]); pick, st, _, (a1, a2) = decide_stats(X, sg, eta_max=0.5); assert pick == 1 and a1 == 1                # none valid -> lowest sigma/X (index 1: 1.5), a2 = fastest of the rest
    assert a2 == 0


def test_speed_first_regret_is_not_worse_than_conservative_on_median_ground_truth(world):
    ds, truth, tr, te = world; m = TorchDualHead(epochs=40, beta=1.0, seed=0).fit(tr)
    Ss, _ = evaluate(m, te); Sc, _ = evaluate(m, te, policy='conservative')
    assert Ss['dual']['regret_mean_pct'] <= Sc['dual']['regret_mean_pct'] + 0.5 and abs(Ss['dual']['regret_mean_pct'] - Ss['median']['regret_mean_pct']) < 1.0   # differs from argmin-median only where the guardrail (eta_max) trips


# ----------------------------------------------------------------------------------------------------------------------------------------- export (C++ parity is tested by test_cpp_parity)
def numpy_forward(path, X, a):
    """Independent reader of the exported file (the same arithmetic as the C++ side, in float64): proves the file reproduces the torch predictions."""
    toks = open(path).read().split('\n'); it = iter(toks); get = lambda: next(it)
    assert get() == 'dualhead 1'; feats = get().split()[1:]; xf = get().split()[1]; mu = np.array(get().split()[1:], float); sd = np.array(get().split()[1:], float)
    h = get().split(); ym, ys, bmin, sc = float(h[2]), float(h[4]), float(h[6]), float(h[8]); A = int(get().split()[1]); [get() for _ in range(A)]; kind = get().split()[1]; L = int(get().split()[1]); layers = []
    for _ in range(L):
        _, i, o, act = get().split(); W = np.array([get().split() for _ in range(int(o))], float); b = np.array(get().split(), float); layers.append((W, b, act))
    fb = None
    if kind == 'embed': _, A2, o1 = get().split(); fb = np.array([get().split() for _ in range(int(A2))], float)
    Z = (np.sign(X) * np.log1p(np.abs(X)) if xf == 'log1p' else X); Z = (Z - mu) / sd; out_m, out_b = [], []
    act = lambda v, n: np.maximum(v, 0) if n == 'relu' else v / (1 + np.exp(-v)) if n == 'silu' else np.tanh(v) if n == 'tanh' else v
    for z, ai in zip(Z, a):
        v = z
        for k, (W, b, n) in enumerate(layers):
            v = W @ v + (fb[ai] if (kind == 'embed' and k == 0) else b); v = act(v, n)
        if kind == 'multihead': mr, br = v[ai], v[A + ai]
        else: mr, br = v[0], v[1]
        out_m.append(ym + ys * mr); out_b.append(np.log1p(np.exp(br)) + bmin)
    return np.array(out_m), np.array(out_b)


@pytest.mark.parametrize('arch,act', [('embed', 'silu'), ('multihead', 'relu'), ('multihead', 'silu')])
def test_exported_file_reproduces_the_torch_predictions(tmp_path, arch, act):
    from metaexpert import export_dualhead
    ds, _ = make_mock(G=120, K=4, d=5, reps=2, seed=8); ds.feature_names = [f'f{i}' for i in range(5)]
    m = TorchDualHead(epochs=6, beta=1.0, seed=1, hidden=(16, 16), arch=arch, act=act).fit(ds); p = str(tmp_path / 'dh.txt'); export_dualhead(m, ds, p)
    X = ds.Xg[ds.g][:300]; a = ds.a[:300]; pm, pb = m.predict(X, a); em, eb = numpy_forward(p, X, a)
    assert np.max(np.abs(pm - em)) < 2e-4 and np.max(np.abs(pb - eb)) < 2e-4
