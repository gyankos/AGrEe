#!/usr/bin/env python3
"""converge.py once per tracer (none included) and vector width, then side by side: which gives the best fit on this computer.

    none               no trace: rules and constants fitted on predicted against measured times (machine's own width)
    valgrind_avx2      valgrind lackey, AVX2 kernels (valgrind runs nothing wider)
    dynamorio_avx2     DynamoRIO, the same kernels, the SAME measured times and machine constants: what differs is the tracer alone
    dynamorio_native   DynamoRIO, the machine's own vector width (left out where that is AVX2): against dynamorio_avx2, what the width changes

    python compare_tracers.py --probe BUILD-hw/probe_kernel_cost --constants machine_constants_*.json --out DIR      (mise run hw converge)
Writes DIR/<arm>/converge_*.{json,log} and DIR/tracer_comparison_*.{md,json}. Takes the time of one converge.py run per arm."""
import argparse, glob, json, math, os, shutil, subprocess, sys

HERE = os.path.dirname(os.path.abspath(__file__))
for p in (HERE, os.path.join(HERE, 'machine_sim', 'portable'), os.path.dirname(HERE)): sys.path.insert(0, p)
import converge as C
import export_names as xn

ARMS = {'none': ['--tracer', 'none'], 'valgrind_avx2': ['--tracer', 'valgrind'], 'dynamorio_avx2': ['--tracer', 'dynamorio', '--isa', 'avx2'], 'dynamorio_native': ['--tracer', 'dynamorio']}


def newest(folder, pattern):
    found = sorted(glob.glob(os.path.join(folder, pattern)), key=os.path.getmtime)
    return found[-1] if found else None


def median(v): v = sorted(v); return v[len(v) // 2]


def scores(doc, keys):
    """the fit of one run over the cases `keys`, with the constants it kept (and, `probed`, before anything was moved)"""
    cases = {(c['kernel'], tuple(c['args'])): c for c in doc['cases']}; v = [cases[k] for k in keys]; held = [c for c in v if c['held']] or v
    for c in v: c.setdefault('program_ns_in_use', c['program_ns'] if doc['rules_adopted'] else c['program_ns_before'])      # what hw.py predicts with: rules a guard refused do not count
    lerr = lambda f, cs: sum(abs(math.log(c[f] / c['measured_ns'])) for c in cs) / len(cs)
    off = lambda f: median([abs(c[f] / c['measured_ns'] - 1) for c in v])
    nan = float('nan'); replayed = all(c['replay_ns'] is not None for c in v)
    if not replayed: lerr_r = off_r = lambda *_: nan; ratio = nan
    else: lerr_r, off_r, ratio = lerr, off, median([c['replay_ns'] / c['measured_ns'] for c in v])
    return {'replay |log err| held-out, probed constants': lerr_r('replay_ns_before', held), 'replay |log err| held-out, kept constants': lerr_r('replay_ns', held),
            'replay/measured, median': ratio, 'replay |error|, median': off_r('replay_ns'),
            'program |log err| held-out, probed, no rules': lerr('program_ns_before', held), 'program |log err| held-out, in use': lerr('program_ns_in_use', held),
            'program |error| before, median': off('program_ns_before'), 'program |error| in use, median': off('program_ns_in_use'),
            'extraction count mismatch': doc['history'][-1]['extraction_mismatch'] if replayed and doc['history'] else nan}


def report(docs):
    """(markdown, data) of {arm: converge.json}"""
    keys = sorted(set.intersection(*({(c['kernel'], tuple(c['args'])) for c in d['cases']} for d in docs.values())))
    table = {arm: scores(d, keys) for arm, d in docs.items()}; arms = list(docs)
    row = lambda name, cells: f"| {name} | " + ' | '.join(cells) + ' |'
    md = ['# Tracers compared', '', f"{next(iter(docs.values()))['machine']}; {len(keys)} cases traced by every arm.", '', row('', arms), row('---', ['---'] * len(arms))]
    for m in next(iter(table.values())):
        pct = '|error|' in m
        md.append(row(m, ['-' if math.isnan(table[a][m]) else f'{100 * table[a][m]:.0f}%' if pct else f'{table[a][m]:.3f}' for a in arms]))
    md.append(row('structure changed', [', '.join(f'{k.split(".", 1)[0]}.{k.split(".", 1)[1]}={v}' for k, v in (d.get('structure') or {}).items()) or 'no' for d in docs.values()]))
    md.append(row('moved constants kept', [('yes' if d['moved'] else 'no (rejected)' if d['tried'] else 'none moved') for d in docs.values()]))
    md.append(row('extraction rules adopted', ['yes' if d['rules_adopted'] else 'no' for d in docs.values()]))
    best = {}
    for m in ('program |log err| held-out, in use', 'program |error| in use, median', 'replay |log err| held-out, kept constants'):      # what hw.py predicts in use comes first
        have = [a for a in arms if not math.isnan(table[a][m])]
        if have: best[m] = min(have, key=lambda a: table[a][m])
    md += ['', 'Lowest error:', ''] + [f'- {m}: **{a}**' for m, a in best.items()]
    md += ['', '## program/measured by kernel (as in use)', '', row('kernel', arms), row('---', ['---'] * len(arms))]
    for k in sorted({k for k, _ in keys}):
        md.append(row(k, [f"{median([c['program_ns_in_use'] / c['measured_ns'] for c in docs[a]['cases'] if c['kernel'] == k and (k, tuple(c['args'])) in keys]):.2f}" for a in arms]))
    return '\n'.join(md) + '\n', dict(cases=len(keys), arms=table, best=best)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0]); ap.add_argument('--probe', required=True); ap.add_argument('--constants', help="of the machine's own width; the AVX2 ones are calibrated when needed")
    ap.add_argument('--out', required=True); ap.add_argument('--arms', default=os.environ.get('HW_TRACERS') or ','.join(ARMS))
    a, rest = ap.parse_known_args(); os.makedirs(a.out, exist_ok=True)           # the rest (--build, --quick, --core, ...) goes to converge.py
    arms = [x for x in a.arms.split(',') if x]
    if unknown := [x for x in arms if x not in ARMS]: raise SystemExit(f'unknown arm {unknown}; choose from {", ".join(ARMS)}')
    have = dict(none=True, valgrind_avx2=shutil.which('valgrind'), dynamorio_avx2=C.find_drrun(), dynamorio_native=C.find_drrun())
    if skipped := [x for x in arms if not have[x]]: print(f'left out, the tracer is not there: {", ".join(skipped)}'); arms = [x for x in arms if have[x]]
    native = 64 if ' avx512f' in next((l for l in open('/proc/cpuinfo') if l.startswith('flags')), '') else 32
    if native == 32 and len(arms) > 1 and 'dynamorio_avx2' in arms: arms = [x for x in arms if x != 'dynamorio_native']      # the same kernels
    times = os.path.join(a.out, f'measured_times_{xn.stamp()}.json'); docs = {}; avx2 = None
    for arm in arms:
        folder = os.path.join(a.out, arm); os.makedirs(folder, exist_ok=True)
        constants = a.constants if arm in ('none', 'dynamorio_native') else avx2 or a.constants      # converge.py calibrates when the width is not the one it needs
        print(f'\n----- {arm} -----', flush=True)
        r = subprocess.run([sys.executable, os.path.join(HERE, 'converge.py'), '--probe', a.probe, '--out', folder, '--times', times, '--no-hypotheses', *ARMS[arm], *(['--constants', constants] if constants else []), *rest])
        result = newest(folder, 'converge_*.json')
        if r.returncode or not result: print(f'{arm}: FAILED (exit {r.returncode}); left out of the comparison', flush=True); continue
        docs[arm] = json.load(open(result))
        if arm not in ('none', 'dynamorio_native'): avx2 = avx2 or newest(folder, 'machine_constants_*_avx2_[0-9]*.json') or (constants if constants and C.vector_bytes(constants) == 32 else None)
    if len(docs) < 1: raise SystemExit(0 if len(docs) == len(arms) else 1)
    text, data = report(docs); stem = os.path.join(a.out, f'tracer_comparison_{xn.slug(xn.cpu_model())}_{xn.stamp()}')
    open(stem + '.md', 'w').write(text); json.dump(data, open(stem + '.json', 'w'), indent=1)
    print('\n' + text + f'\nwritten: {stem}.md and .json', flush=True)
    raise SystemExit(0 if len(docs) == len(arms) else 1)


if __name__ == '__main__':
    main()
