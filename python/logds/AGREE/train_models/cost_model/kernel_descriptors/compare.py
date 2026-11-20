#!/usr/bin/env python3
"""Compares the extracted descriptors (extract.py) with the hand-written expectations (expected.json); prints a per-field match table and every mismatch.
usage: python compare.py descriptors.json [expected.json] [--report report.json]      (any python with the json module: no tree-sitter needed)"""
import json, os, re, sys


def norm(s): return re.sub(r'\s+', '', s or '')


def check_function(exp, got):
    res = []   # (category, ok, message)
    def chk(cat, ok, msg): res.append((cat, bool(ok), msg))
    for k, cat in (('n_loops', 'loops'), ('max_depth', 'depth')):
        if k in exp: chk(cat, exp[k] == got[k], f'{k}: expected {exp[k]}, got {got[k]}')
    if 'mkl' in exp: chk('calls', exp['mkl'] == got['mkl'], f"mkl flag: expected {exp['mkl']}, got {got['mkl']}")
    for c in exp.get('calls', []): chk('calls', c in got['calls'], f"call {c}: {'found' if c in got['calls'] else 'missing from ' + str(sorted(got['calls']))}")
    gl = got['leaves']
    if 'leaves' in exp: chk('leaves', len(exp['leaves']) == len(gl), f"innermost loops: expected {len(exp['leaves'])}, got {len(gl)}")
    for i, e in enumerate(exp.get('leaves', [])):
        if i >= len(gl): chk('leaves', False, f'leaf {i}: not extracted'); continue
        g = gl[i]; tag = f"leaf {i} (var {e.get('var', g['var'])})"
        for k in ('var', 'init', 'bound', 'step'):
            if k in e: chk('loop-shape', norm(e[k]) == norm(g[k]), f"{tag} {k}: expected '{e[k]}', got '{g[k]}'")
        gs = {s['array']: s for s in g['streams']}
        for st in e.get('streams', []):
            arr, role, stride = st[0], st[1], st[2]; s = gs.get(arr)
            if s is None: chk('streams', False, f"{tag} stream {arr}: missing (got {sorted(gs)})"); continue
            chk('streams', s['role'] == role and s['stride'] == stride, f"{tag} stream {arr}: expected {role}/{stride}, got {s['role']}/{s['stride']}")
            if len(st) > 3 and stride == 'indirect': chk('indirection', st[3] in s['via'], f"{tag} stream {arr}: indirect via {st[3]}: got {s['via']}")
            if len(st) > 3 and stride == 'strided': chk('indirection', norm(st[3]) == norm(s['coef']), f"{tag} stream {arr}: stride coefficient {st[3]}: got {s['coef']}")
        for k, v in e.get('ops', {}).items(): chk('ops', g['ops'].get(k, 0) == v, f"{tag} op {k}: expected {v}, got {g['ops'].get(k, 0)}")
        extra = sorted(set(gs) - {st[0] for st in e.get('streams', [])})
        if e.get('streams') and extra: res.append(('extra-streams', True, f'{tag} extracted but not listed (info): {extra}'))
    return res


def main():
    a = [x for x in sys.argv[1:] if not x.startswith('--')]; rep = sys.argv[sys.argv.index('--report') + 1] if '--report' in sys.argv else None
    if rep: a = [x for x in a if x != rep]
    got = json.load(open(a[0])); exp = json.load(open(a[1] if len(a) > 1 else os.path.join(os.path.dirname(os.path.abspath(__file__)), 'expected.json')))['functions']
    by = {}
    for g in got: by.setdefault((g['file'], g['function']), []).append(g)
    cats = {}; bad = []; report = []
    for e in exp:
        lst = by.get((e['file'], e['function']), []); g = lst[e.get('index', 0)] if len(lst) > e.get('index', 0) else None
        if g is None: bad.append(f"{e['file']}::{e['function']}: function not extracted"); cats.setdefault('function', [0, 0])[1] += 1; continue
        for cat, ok, msg in check_function(e, g):
            c = cats.setdefault(cat, [0, 0]); c[1] += 1; c[0] += ok
            if not ok: bad.append(f"{e['file']}::{e['function']}: {msg}")
            report.append(dict(file=e['file'], function=e['function'], category=cat, ok=ok, message=msg))
    tot = [sum(v[0] for k, v in cats.items() if k != 'extra-streams'), sum(v[1] for k, v in cats.items() if k != 'extra-streams')]
    print(f'{len(exp)} expected functions\n' + '\n'.join(f'  {k:14s} {v[0]:3d}/{v[1]:3d}' for k, v in sorted(cats.items()) if k != 'extra-streams') + f'\n  {"TOTAL":14s} {tot[0]:3d}/{tot[1]:3d}  ({100 * tot[0] / max(tot[1], 1):.0f}%)')
    for b in bad: print('  MISMATCH', b)
    if rep: json.dump(report, open(rep, 'w'), indent=1)


if __name__ == '__main__': main()
