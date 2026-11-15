"""export_stack.py - the LightGBM stack end to end on the tables of run_gbm.sh: final teacher, OUT-OF-FOLD teacher, ablation arms of the student, C++ files and parity rows.

  python -m metaexpert.export_stack --exp DIR --suffix 9 [--params best.json] [--arms ABCD] [--arm-export D] [--out DIR/stack_9]

Needs `run_gbm.sh data prepare` (abl_{train,test,test_est}_S.csv and the folds cv_S/).  Writes into --out:
  gbm_experts.json  gbm_experts_parity.csv   the final boosted experts (fitted on the training split) + parity rows (held-out rows, Python predictions); `gbm_parity gbm_experts.json gbm_experts_parity.csv` (C++) must PASS
  student_v2.txt  student_parity.csv the multi-head student of arm --arm-export (trained on the out-of-fold teacher targets of the training split), with the router constants delta (chosen on the held-out split), ood
  stack_report.md  arms.csv           ablation: A measured-time ListNet (the existing student) | B teacher-utility ListNet | C + focal + top-K hinge | D + validity + surrogate heads
                                      (winner-in-top-K against the teacher utility on the held-out split, utility regret, K = 1 share and agreement at the chosen margin, surrogate error)
"""
from __future__ import annotations
import argparse, json, os, sys
import numpy as np, pandas as pd
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from metaexpert import student_distill as S, gbm_verifier as V, tune_gbm_cv as T, export_gbm as EG
from metaexpert.real_data import load_real
from metaexpert.cascade_real import measured_logT


def main(argv=None):
    ap = argparse.ArgumentParser(); ap.add_argument('--exp', required=True); ap.add_argument('--suffix', default='9'); ap.add_argument('--params'); ap.add_argument('--folds', type=int, default=5)
    ap.add_argument('--arms', default='ABCD'); ap.add_argument('--arm-export', default='D'); ap.add_argument('--K', type=int, default=3); ap.add_argument('--out'); ap.add_argument('--epochs', type=int, default=300)
    ap.add_argument('--lam', type=float, default=1.0); ap.add_argument('--agree', type=float, default=0.98); ap.add_argument('--seed', type=int, default=7); a = ap.parse_args(argv)
    import torch; torch.set_num_threads(1)
    E, sf = a.exp, a.suffix; out = a.out or f'{E}/stack_{sf}'; os.makedirs(out, exist_ok=True); fd = f'{E}/cv_{sf}'
    hp = dict(json.load(open(a.params))['params']) if a.params else {}; km = (int(hp.pop('K')), float(hp.pop('m'))) if 'K' in hp else None
    # 1. final teacher on the training split, held-out predictions + the C++ file
    trc, tec, tes = f'{E}/abl_train_{sf}.csv', f'{E}/abl_test_{sf}.csv', f'{E}/abl_test_est_{sf}.csv'; tre = f'{E}/modelsAll{sf}/est.csv'
    rs = load_real([trc, tec], tec, tes, train_est=tre if os.path.exists(tre) else None); cands = rs.cands; feats = list(rs.obs.feature_names)
    jpath = os.path.join(out, 'gbm_experts.json')
    fr_te, info = V.fit_predict(rs.ns['train'], rs.ns['test'], rs.ns['F2'], seed=a.seed, export=jpath, **hp); print('final teacher:', info, flush=True)
    # (the parity rows of the held-out candidate rows are written by fit_predict next to the JSON: gbm_experts_parity.csv)
    # 2. out-of-fold teacher on the training split (GroupKFold by base case = the folds of tune_gbm_cv prepare)
    oof = []; names_all = []; X_all = []
    for f in range(a.folds):
        rf = T.fold_rs(fd, f); fo = T.gbm_frame(rf, seed=a.seed, **hp); oof.append(fo); names_all += list(rf.test_names); X_all.append(rf.test.Xg); print(f'oof fold {f}: {len(fo)} rows', flush=True)
    oof = pd.concat(oof, ignore_index=True); Xo = pd.DataFrame(np.vstack(X_all), index=names_all, columns=feats)
    s_tr, U, Vv, r50, pok = S.teacher_targets(oof, cands, lam=a.lam); Xtr = Xo.loc[s_tr].values
    # held-out split: the final teacher's predictions on the test split (never used to fit anything)
    s_te, Ut, Vt, rt, pt = S.teacher_targets(fr_te, cands, lam=a.lam); Xte = pd.DataFrame(rs.test.Xg, index=rs.test_names, columns=feats).loc[s_te].values
    # arm A needs the measured ln(ms) of the training samples in the same order
    Tm = measured_logT(rs.train); pos = {n: i for i, n in enumerate(rs.train_names)}; T_tr = np.vstack([Tm[pos[s]] if s in pos else np.full(len(cands), np.nan) for s in s_tr])
    res = S.evaluate_arms(Xtr, (U, Vv, r50, pok), Xte, (Ut, Vt, rt, pt), T_tr=T_tr, arms=a.arms, K=a.K, epochs=a.epochs, seed=a.seed)
    df = pd.DataFrame(res).T; df.index.name = 'arm'; df.to_csv(os.path.join(out, 'arms.csv'), float_format='%.5g')
    # 3. export the chosen arm with its router constants
    m = S.fit_student(Xtr, U, Vv, r50, pok, arm=a.arm_export, K=a.K, epochs=a.epochs, seed=a.seed); u, v, s = S.predict_student(m, Xte)
    delta, share, ag = S.choose_margin(u, Ut, Vt, agree=a.agree); ood_tau = float(np.quantile(S.ood_score(m, Xtr), 0.99))
    S.export_student(m, feats, cands, os.path.join(out, 'student_v2.txt'), delta=None if not np.isfinite(delta) else delta, p_min=0.5, ood_tau=ood_tau); S.write_student_parity(os.path.join(out, 'student_parity.csv'), m, Xte[:200])
    with open(os.path.join(out, 'stack_report.md'), 'w') as f:
        f.write(f'# LightGBM stack ablation ({sf})\n\nTeacher: censored-quantile GBM (params {hp or "defaults"}); student targets are OUT-OF-FOLD (GroupKFold by base case, {a.folds} folds); held-out = the test split.\n'
                f'Veto (K, m) from --params: {km}.  Margin delta = {delta:.4g} (K = 1 share {share:.1%}, agreement {ag:.1%}); OOD bound {ood_tau:.3g}.\n\n' + df.to_markdown(floatfmt='.4g') +
                '\n\nA = ListNet on measured times (the existing student) | B = ListNet on teacher utility | C = B + focal + top-K hinge | D = C + validity + surrogate heads. top1/top2/top3 = share of samples whose teacher winner is in the student\'s top K.\n')
    print(df.to_string()); print('files in', out)


if __name__ == '__main__': main()
