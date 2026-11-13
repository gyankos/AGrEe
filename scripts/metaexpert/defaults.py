"""Loader of defaults.json: ONE definition of the teacher's configuration shared by the pipeline, train_meta, the tests and the mock calibration."""
import json, os
from dataclasses import fields, replace
from .meta import MetaCfg, Policy

DEFAULTS_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'defaults.json')


def _build(cls, d, over):
    d = dict(d); d.update({k: v for k, v in (over or {}).items() if v is not None}); names = {f.name for f in fields(cls)}; bad = set(d) - names
    if bad: raise KeyError(f'{cls.__name__}: unknown keys {sorted(bad)}')
    if 'hidden' in d: d['hidden'] = tuple(d['hidden'])
    return cls(**d)


def load_defaults(path=None, cfg=None, policy=None):
    """-> (MetaCfg, Policy, raw dict). `cfg` / `policy` = explicit overrides (the caller records them)."""
    raw = json.load(open(path or DEFAULTS_PATH)); return _build(MetaCfg, raw['cfg'], cfg), _build(Policy, raw['policy'], policy), raw


def fast_cfg(**over):
    """the SMALLER configuration the unit tests use for speed; named so that nobody mistakes it for the production one"""
    c, _, _ = load_defaults(); return replace(c, **{**dict(epochs=30, hidden=(32, 32), cqr_folds=3), **over})
