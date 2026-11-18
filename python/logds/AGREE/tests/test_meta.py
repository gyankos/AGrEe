"""Stage-1 teacher on the mock world: quantile coverage, censoring, validity calibration, extrapolation with the cost-model baseline, policy states, mined thresholds, epistemic audit, repeats / spread estimators.
Run (repo root, core 1): python -m pytest python/logds/AGREE/tests/test_meta.py -q"""
import os, sys
from dataclasses import replace
import numpy as np, pytest
import torch; torch.set_num_threads(1)
from logds.AGREE.models.expert_stack.teacher import meta as M
from logds.AGREE.models.expert_stack.teacher.defaults import load_defaults, fast_cfg, DEFAULTS_PATH
from logds.AGREE.models.expert_stack.teacher.meta_mock import make_meta_mock, load_profile, reference_scores
PROF = load_profile()
from sklearn.metrics import roc_auc_score

FAST = fast_cfg()     # unit-test size; the headline tests below use load_defaults() unmodified


@pytest.fixture(scope='module')
def world():
    tr, it = make_meta_mock(G=320, seed=1, limit_q=0.8); te, ite = make_meta_mock(G=150, seed=2, limit=it['limit']); ood, iood = make_meta_mock(G=150, seed=3, u0_range=(3.7, 4.7), limit=1e18)
    m = M.MetaTeacher(FAST).fit(tr); return {'tr': tr, 'it': it, 'te': te, 'ite': ite, 'ood': ood, 'iood': iood, 'm': m}


def _cov(m, obs, info):
    r = m.predict_all(obs.Xg, obs.est); T = info['T_full']; return [float(np.mean(T <= r[k][obs.g, obs.a])) for k in ('Q25', 'X', 'Q75')]


def test_quantile_coverage_in_domain(world):
    c = _cov(world['m'], world['te'], world['ite']); assert abs(c[0] - .25) < .07 and abs(c[1] - .5) < .07 and abs(c[2] - .75) < .07, c


def test_quantiles_are_ordered_and_positive(world):
    r = world['m'].predict_all(world['te'].Xg, world['te'].est); assert (r['Q25'] <= r['X'] + 1e-12).all() and (r['X'] <= r['Q75'] + 1e-12).all() and (r['Q25'] > 0).all()


def test_censored_loss_beats_dropping_timeouts(world):
    tr = world['tr']; assert (tr.status == M.TIMEOUT).mean() > 0.05
    drop = M.MetaTeacher(replace(FAST, censored=False)).fit(tr); cc = _cov(world['m'], world['te'], world['ite']); cd = _cov(drop, world['te'], world['ite'])
    assert cc[2] > cd[2] and abs(cc[2] - .75) < abs(cd[2] - .75), (cc, cd)       # dropping the right-censored rows biases the upper quantile down


def test_validity_head_discriminates_and_is_calibrated(world):
    te = world['te']; r = world['m'].predict_all(te.Xg, te.est); p = r['p'][te.g, te.a]; v = (te.status != M.FAIL)
    assert (~v).sum() > 10 and roc_auc_score(v, p) > 0.85 and M._ece(p, v.astype(float)) < 0.08


def test_cost_model_baseline_extrapolates_where_a_plain_clamped_model_plateaus(world):
    tr, ood, iood = world['tr'], world['ood'], world['iood']; plain = M.MetaTeacher(replace(FAST, use_est=False)).fit(tr)
    err = lambda m: float(np.mean(np.abs(np.log(m.predict_all(ood.Xg, ood.est)['X'][ood.g, ood.a]) - np.log(iood['T_full']))))
    e_res, e_plain = err(world['m']), err(plain); assert e_res < 0.5 * e_plain and e_res < 0.6, (e_res, e_plain)
    world['plain'] = plain


def test_s_ood_zero_inside_and_grows_outside(world):
    m = world['m']; assert np.median(m.s_ood(world['te'].Xg)) == 0.0 and m.s_ood(world['ood'].Xg).min() > 0 and m.s_ood(world['ood'].Xg).mean() > 0.3


def test_rank_pairs_contain_valid_winners_and_failed_candidates(world):
    tr = world['tr']; W, L, O, F = M.build_pairs_meta(tr, .002, .05, 2.0); c = tr.cells(); sg = tr.cell_sigma('iqr'); assert len(W) > 100 and len(O) > 5
    for w, l in list(zip(W, L))[:300]: assert c['g'][w] == c['g'][l] and M.verdict_sigma(c['med'][w], sg[w], c['med'][l], sg[l], .002, .05, 2.0) == 'A'
    assert (c['n_ok'][F] == 0).all() and (c['n_ok'][O] > 0).all()


def _arr(**kw): return {k: np.array(v, float) for k, v in kw.items()}


def test_policy_states():
    P = M.Policy(p_min=0.85, eta_max=0.5, eps_max=0.5, tau_ood=1.0)
    d = lambda p, X, s, e, ood=0.0, pol=P, **kw: M.decide_meta(np.array(p, float), np.array(X, float), np.array(s, float), np.array(e, float), ood, pol, **kw)
    assert d([.99, .99], [1, 3], [.01, .01], [0, 0])[:2] == (0, M.CLEAR_WINNER)
    assert d([.99, .99], [1, 1.01], [.0001, .0001], [0, 0])[:2] == (0, M.COMPARABLE_NEGLIGIBLE)
    assert d([.99, .99], [1, 1.01], [.2, .2], [0, 0])[:2] == (0, M.COMPARABLE_NOISE)
    assert d([.99, .99], [1, 3], [1.5, 1.5], [0, 0], pol=M.Policy(eta_max=10))[:2] == (0, M.INCONCLUSIVE)
    assert d([.99, .99, .99], [1, 2, 3], [2.0, .1, .1], [0, 0, 0])[:2] == (1, M.CLEAR_WINNER)      # the fastest is 200 % jittery: dropped
    assert d([.99, .99], [1, 2], [4, 4], [0, 0])[1] == M.FALLBACK_ALL_NOISY
    assert d([.99, .5], [1, 2], [.1, .1], [0, 0])[:2] == (0, M.SINGLE_VALID)                                  # the second fails the validity gate
    pick, st, *_ = d([.2, .6], [1, 2], [.1, .1], [0, 0]); assert (pick, st) == (1, M.HIGH_FAILURE_RISK)           # nobody passes p_min: the safest
    assert d([.99, .99], [1, 3], [.01, .01], [0, 0], ood=2.0)[:2] == (0, M.EXTRAPOLATION_WARNING)
    assert d([.99, .99], [1, 3], [.01, .01], [.9, .9])[:2] == (0, M.EXTRAPOLATION_WARNING)                      # epistemic spread / X above eps_max
    assert d([.99, .99], [1, 3], [.01, .01], [0, 0], ood=2.0, pol=M.Policy(tau_ood=1.0, ood_action='est'), est=[5, 1])[0] == 1   # blend toward the analytical pick
    assert d([.99, .99], [1, 3], [.01, .01], [0, 0], avail=np.array([False, True]))[0] == 1                       # gate mask
    assert d([.99], [1], [.01], [0], avail=np.array([False]))[:2] == (-1, M.HIGH_FAILURE_RISK)
    assert d([.99, .99], [1, 3], [.01, .01], [0, 0], pol=M.Policy(k=0.5))[2] == pytest.approx(1.005)


def test_mined_policy_is_not_worse_than_the_default_on_the_data_it_was_mined_on(world):
    m, tr = world['m'], world['tr']; res = m.oof_pred(tr); assert res is not None
    pol, rep = M.mine_policy(res, tr, M.Policy(p_min=0.99, eta_max=0.05)); assert rep['cost'] <= rep['cost_default'] + 1e-9 and np.isfinite(pol.p_min)
    S, df = M.evaluate_meta(m.predict_all(world['te'].Xg, world['te'].est), world['te'], pol); assert S['queries'] > 100 and abs(sum(S['status_pct'].values()) - 100) < 1e-6 and 'pick_failed_pct' in S


def test_epistemic_audit_is_computed_and_architecture_rule_is_data_driven(world):
    plain = world.get('plain') or M.MetaTeacher(replace(FAST, use_est=False)).fit(world['tr'])
    ins = M.audit_epistemic(plain, world['te']); out = M.audit_epistemic(plain, world['ood']); import pandas as pd; df = pd.concat([ins, out]); sc = M.audit_scores(df, B=50)
    assert set(sc) == {'D_epi', 'S_ood'} and sc['S_ood']['rho'] > 0.3, sc        # a model without the baseline errs more the farther out: S_OOD must rank that
    mk = lambda lo, r, hi: {'D_epi': {'rho': r, 'rho_ci': (lo, hi)}}
    assert M.choose_architecture(mk(.5, .6, .7), mk(.3, .4, .5)) == 'shared' and M.choose_architecture(mk(.1, .2, .3), mk(.55, .65, .75)) == 'independent'
    assert M.choose_architecture(mk(-.1, 0.0, .1), mk(-.1, 0.05, .15)) == 'drop_epi'


def test_mined_ood_thresholds():
    import pandas as pd; rng = np.random.default_rng(0); s = rng.exponential(1, 600); h = rng.random(600) < 1 / (1 + np.exp(-(s - 1.5) * 3))
    df = pd.DataFrame({'S_ood': s, 'D_epi': rng.random(600), 'harmful': h}); pol, rep = M.mine_ood_thresholds(df)
    assert rep['S_ood']['auc'] > 0.7 and 0.5 < pol.tau_ood < 3.0 and pol.eps_max == float('inf')               # informative score -> cut found; random score -> disabled


def test_shared_and_independent_ensembles_run():
    tr, _ = make_meta_mock(G=60, seed=4, reps=2)
    for arch in ('shared', 'independent'):
        m = M.MetaTeacher(M.MetaCfg(epochs=3, hidden=(16, 16), cqr_folds=0, arch=arch)).fit(tr); r = m.predict_all(tr.Xg, tr.est); assert r['X'].shape == (60, 4) and np.isfinite(r['sig_epi']).all()


def test_spread_estimator_and_repeat_count_are_mined_from_repeats():
    obs, _ = make_meta_mock(G=30, seed=5, reps=16, limit_q=0.999); rel = M.spread_reliability(obs, n_min=8); assert rel['best'] in ('iqr', 'mad') and rel['cells'] > 20 and np.isfinite(rel['iqr'])
    ns, fl = M.repeat_curve(obs, ns=[2, 3, 4, 6, 8], trials=3); assert fl[-1] <= fl[0] + 0.02 and M.suggest_repeats(ns, fl) in ns


def test_defaults_are_the_dataclass_defaults():
    """defaults.json and the dataclasses must not drift apart"""
    c, p, raw = load_defaults(); assert c == M.MetaCfg() and p == M.Policy(**{k: v for k, v in raw['policy'].items()}) and p.at == c.at and p.rt == c.rt and p.es == c.es


def test_headline_unmodified_defaults_on_realistic_mock():
    """the production configuration (defaults.json, unmodified) on the mock that carries the mined real-data perturbations: trained on one session, evaluated on a NEW session"""
    cfg, pol, _ = load_defaults()
    tr, it = make_meta_mock(G=260, seed=11, profile=PROF, limit_q=0.999, sessions=(0, 1)); te, _ = make_meta_mock(G=120, seed=12, profile=PROF, sessions=(7,), limit=it['limit'])
    m = M.MetaTeacher(cfg).fit(tr); r = M.evaluate_meta(m.predict_all(te.Xg, te.est), te, pol)
    s, _ = r; print({k: s[k] for k in ('queries', 'pick_failed_pct', 'regret_mean_pct_of_ran', 'regret_p90_pct_of_ran')}); ref = reference_scores(tr, te)['est']; base = 100 * (ref['mean_ratio'] - 1); g90 = M.normalized_gain(s['ratio_p95'], ref['p90']); print('normalized gain (teacher p95 vs est p90):', g90); assert g90 > 0; print('cost-model argmin regret %', base); assert s['pick_failed_pct'] < 5 and s['regret_mean_pct_of_ran'] < base   # must beat the cost-model argmin on the SAME mock


def test_train_meta_uses_the_shared_defaults(tmp_path):
    """the training entry point must record exactly the defaults.json configuration (plus explicit, recorded overrides)"""
    import json
    from logds.AGREE.train_models.expert_stack.teacher import train_meta
    train_meta.main(['--mock', '--out', str(tmp_path), '--groups', '40', '--set', 'epochs=2', 'cqr_folds=0'])
    r = json.load(open(tmp_path / 'meta_cfg.json')); c, p, _ = load_defaults()
    exp = {k: (list(v) if isinstance(v, tuple) else v) for k, v in __import__('dataclasses').asdict(c).items()}; exp.update(epochs=2, cqr_folds=0)
    assert r['cfg'] == exp and r['overrides']['cfg'] == {'epochs': 2, 'cqr_folds': 0} and r['policy'] == __import__('dataclasses').asdict(p)


def test_tail_metrics_reported_and_mock_has_dependence():
    """tail-aware metrics exist and are ordered; the realistic mock carries the mined route dependence (same-family residuals correlate more than different-family ones)"""
    tr, it = make_meta_mock(G=120, seed=21, profile=PROF, limit_q=0.999); m = M.MetaTeacher(fast_cfg(epochs=8, cqr_folds=0)).fit(tr); s, _ = M.evaluate_meta(m.predict_all(tr.Xg, tr.est), tr, M.Policy())
    assert s['ratio_p50'] <= s['ratio_p95'] <= s['ratio_p99'] and s['ratio_cvar95'] >= s['ratio_p95'] and 0 <= s['within5_pct'] <= 100
    _, inf = make_meta_mock(G=1500, K=15, reps=1, seed=22, profile=PROF, limit=1e18); R = inf['lnr'] - inf['lnr'].mean(0)[None]; R = R - R.mean(1, keepdims=True); C = np.corrcoef(R.T)    # centering removes the query-shared part
    K = C.shape[0]; nf = max(1, int(round(K / max(1.0, 133 / PROF['dependence']['n_families'])))); fam = np.arange(K) * nf // K; same = [C[i, j] for i in range(K) for j in range(i + 1, K) if fam[i] == fam[j]]; diff = [C[i, j] for i in range(K) for j in range(i + 1, K) if fam[i] != fam[j]]
    assert np.mean(same) > np.mean(diff) + 0.02


def test_cliff_labels_and_reference_censoring():
    tr, it = make_meta_mock(G=60, seed=31, limit=1e18); y = M.cliff_labels(tr, 1.5); c = tr.cells(); best = np.full(60, np.inf); np.fmin.at(best, c['g'], np.where(np.isfinite(c['med']), c['med'], np.inf)); ok = tr.status == M.OK
    assert (y[~ok] == 1).all() and ((tr.t[ok] > 1.5 * best[tr.g[ok]]) == (y[ok] == 1)).all()
    ref = best * 2.0; cz = M.censor_at_reference(tr, ref); slow = ok & (tr.t > ref[tr.g])
    assert (cz.status[slow] == M.TIMEOUT).all() and np.allclose(cz.limit[slow], ref[tr.g][slow]) and np.isnan(cz.t[slow]).all() and (cz.status[ok & ~slow] == M.OK).all() and (cz.status[tr.status == M.FAIL] == M.FAIL).all()
    assert (cz.cells()['med'][np.isfinite(cz.cells()['med'])] <= 2.0 * best[cz.cells()['g']][np.isfinite(cz.cells()['med'])] + 1e-9).all()      # nothing slower than the reference survives as OK


def test_blowup_gates_in_policy():
    P = M.Policy(p_min=0.5, eta_max=10.0)
    d = lambda pol, **kw: M.decide_meta(np.array([.9, .9, .9]), np.array([1.0, 2.0, 3.0]), np.array([.01] * 3), np.zeros(3), 0.0, pol, **kw)
    assert d(P, p_cliff=np.array([.5, .05, .05]), tail=np.array([1, 1, 1.]))[0] == 0                                        # gates off: fastest wins
    assert d(M.Policy(p_min=0.5, eta_max=10.0, cliff_max=.10), p_cliff=np.array([.5, .05, .05]), tail=np.array([1, 1, 1.]))[0] == 1       # the fast route is a likely blow-up
    assert d(M.Policy(p_min=0.5, eta_max=10.0, tail_max=1.8), p_cliff=np.zeros(3), tail=np.array([2.5, 1.2, 1.1]))[0] == 1
    pick, st, *_ = d(M.Policy(p_min=0.5, eta_max=10.0, cliff_max=.10), p_cliff=np.array([.5, .3, .2]), tail=np.ones(3)); assert (pick, st) == (2, M.HIGH_FAILURE_RISK)    # all gated: the least risky


def test_four_quantiles_ordered_and_cliff_head_discriminates(world):
    r = world['m'].predict_all(world['te'].Xg, world['te'].est); assert (r['X'] <= r['Q75'] + 1e-12).all() and (r['Q75'] <= r['Q_hi'] + 1e-12).all() and (r['tail_ratio'] >= 1 - 1e-9).all()
    y = M.cliff_labels(world['te'], 1.5); p = r['p_cliff'][world['te'].g, world['te'].a]
    if 0 < y.mean() < 1: assert roc_auc_score(y, p) > 0.7


def test_mine_policy_includes_gates(world):
    tr = world['tr']; res = world['m'].predict_all(tr.Xg, tr.est); pol, rep = M.mine_policy(res, tr, M.Policy()); assert rep['cost'] <= rep['cost_before_gates'] + 1e-9 and rep['gates']


def test_ladder_pieces_shapes_and_student_shrinkage():
    from logds.AGREE.experiments.exp1bc.reports import ladder as Ld
    tr, _ = make_meta_mock(G=60, seed=41, profile=PROF, limit=1e18); XF, pF, _ = Ld.forest_fp(tr, tr.Xg, tr.est_filled()); assert XF.shape == (60, tr.K) and (XF > 0).all() and ((pF >= 0) & (pF <= 1)).all()
    XN = XF * np.exp(np.random.default_rng(0).normal(0, .1, XF.shape)); st = Ld.Student(kappa=1e9).fit(tr, XF, XN, pF, pF); assert np.allclose(st.off, 0, atol=1e-6)        # huge kappa: every per-action offset shrinks to the global stacker
    X, p, dis = Ld.Student().fit(tr, XF, XN, pF, pF).predict(XF, XN, tr.est_filled(), pF, pF); assert X.shape == XF.shape and (dis >= 1 - 1e-9).all()
    assert Ld.oof(Ld.forest_fp, tr, 3)[0].shape == (60, tr.K)
