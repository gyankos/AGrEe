"""Train the stage-1 teacher with the SHARED configuration (defaults.json). Source: --mock (the realistic mock, mined profile) until the real-table loader exists.
Writes <out>/meta_cfg.json (the effective cfg + policy + overrides, so a run is reproducible and comparable with the tests) and <out>/summary.json.
Run (repo root): python -m logds.AGREE.train_models.expert_stack.teacher.train_meta --mock --out DIR [--defaults FILE] [--set epochs=10 ...]"""
import argparse, json, os, sys
from dataclasses import asdict
from logds.AGREE.models.expert_stack.teacher import meta as M
from logds.AGREE.models.expert_stack.teacher.defaults import load_defaults, DEFAULTS_PATH
from logds.AGREE.models.expert_stack.teacher.meta_mock import make_meta_mock, load_profile


def _parse(kv):
    out = {}
    for s in kv or []:
        k, v = s.split('=', 1); out[k] = json.loads(v) if v[:1] in '[{0123456789-tf' else v
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(); ap.add_argument('--mock', action='store_true'); ap.add_argument('--out', required=True); ap.add_argument('--defaults', default=DEFAULTS_PATH)
    ap.add_argument('--set', nargs='*', help='cfg overrides key=value (recorded)'); ap.add_argument('--policy', nargs='*', help='policy overrides key=value (recorded)'); ap.add_argument('--groups', type=int, default=260); ap.add_argument('--seed', type=int, default=0)
    a = ap.parse_args(argv); co, po = _parse(a.set), _parse(a.policy); cfg, pol, raw = load_defaults(a.defaults, co, po); os.makedirs(a.out, exist_ok=True)
    if not a.mock: ap.error('only --mock until the real-table loader is added')
    P = load_profile(); tr, it = make_meta_mock(G=a.groups, seed=a.seed + 11, profile=P, limit_q=0.999, sessions=(0, 1)); te, _ = make_meta_mock(G=a.groups // 2, seed=a.seed + 12, profile=P, sessions=(7,), limit=it['limit'])
    m = M.MetaTeacher(cfg).fit(tr); s, _ = M.evaluate_meta(m.predict_all(te.Xg, te.est), te, pol)
    json.dump({'defaults_file': os.path.abspath(a.defaults), 'cfg': {k: (list(v) if isinstance(v, tuple) else v) for k, v in asdict(cfg).items()}, 'policy': asdict(pol), 'overrides': {'cfg': co, 'policy': po}}, open(os.path.join(a.out, 'meta_cfg.json'), 'w'), indent=1)
    json.dump(s, open(os.path.join(a.out, 'summary.json'), 'w'), indent=1, default=float); print(json.dumps(s, default=float)[:400])


if __name__ == '__main__': main()
