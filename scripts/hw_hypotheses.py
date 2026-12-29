"""The hypothesis ledger in the post-mortem report, and what a run never measured. The testing itself is machine_sim/hypotheses.py, the same code the adaptation (converge.py) uses: a run
that adapted already holds the verdicts (adapt/hypotheses_<machine>.json) and nothing is replayed twice; else the cases are replayed here."""
import glob, json, os, sys
from pathlib import Path

K = Path(__file__).resolve().parents[1] / 'python/logds/AGREE/train_models/cost_model/kernel_descriptors'
CAP = int(os.environ.get('SIM_FIT_ITERS', 16000))


def _latest(folder, pattern):
    found = sorted(glob.glob(str(Path(folder) / pattern)))
    return found[-1] if found else None


def _evaluate_here(folder, out_dir, jobs):
    """replays the recorded cases -> (ledger, its file)"""
    sys.path[:0] = [str(K), str(K / 'machine_sim' / 'portable')]
    import pair_hw as P, export_names as xn
    import machine_sim.hypotheses as H
    doc = json.load(open(_latest(folder, 'pairing_*.json')))
    named = Path(folder) / os.path.basename(doc.get('constants_file') or '')            # the constants the recorded predictions were made with
    cf = str(named if named.is_file() else _latest(folder, 'machine_constants_*.json'))
    desc = {f"{d['file']}::{d['function']}" + (f"#{d['index']}" if d.get('index') else ''): d for d in json.load(open(Path(folder) / 'descriptors.json'))}
    cases = []
    for r in doc['cases']:
        if not (r.get('counts') and r.get('measured_ns')): continue
        base = P.BASE.get(r['kernel'], r['kernel']); P._counts[(base, tuple(r['args']))] = P.from_json(r['counts'])
        cases.append(dict(kernel=r['kernel'], base=base, args=list(r['args']), measured_ns=r['measured_ns'], measured_huge_ns=r.get('measured_huge_ns'), instructions=r.get('instructions'), sim=r.get('sim')))
    os.environ.setdefault('PAIR_MAX_ITERS', str(CAP))
    H.sample_sizes(cases, desc, cf, doc.get('rules') or {}, CAP, jobs or 0)
    judged = [c for c in cases if not c['unstable']]
    res = H.evaluate(judged, desc, cf, doc.get('rules') or {}, jobs or 0, lambda m: print(m, flush=True))
    mslug = xn.slug(doc.get('timed_on') or ''); path = out_dir / f'hypotheses_{mslug}.json'; ledger = H.load(path, mslug)
    H.record(ledger, res, dict(run=doc.get('created'), stage='post-mortem', constants=os.path.basename(cf)))
    ledger['evaluation'] = dict(stage='post-mortem', cases=[dict(kernel=c['kernel'], args=c['args'], measured_ns=c['measured_ns'], iters=c['iters']) for c in res['cases']], ns=res['ns'],
                                unstable=[[c['kernel'], c['args']] for c in cases if c['unstable']])
    H.save(path, ledger); return ledger, path


def med(x): return f'{100 * sorted(x)[len(x) // 2]:.0f}%' if x else '-'


def hypotheses_section(folder, out_dir, md, nxt, jobs=None, replay=True):
    title = '## Causes of the error: ruled out, supported, untested\n\n'
    path = _latest(folder, 'adapt/hypotheses_*.json')
    if path: ledger = json.load(open(path))
    elif not replay: return title + '_no ledger in this run and the replay was skipped_\n'
    elif not _latest(folder, 'pairing_*.json'): return title + '_no pairing, nothing to replay_\n'
    else: ledger, path = _evaluate_here(folder, out_dir, jobs)
    sys.path[:0] = [str(K)]
    import machine_sim.hypotheses as H
    ev = ledger.get('evaluation')
    if not ev or not ev.get('cases'): return title + '_no case with a stable prediction was judged_\n'
    cases, ns = ev['cases'], ev['ns']; T = [c['measured_ns'] for c in cases]; base = ns['']; n = range(len(T))
    err = lambda p, i: abs(p[i] / T[i] - 1)
    slow = [i for i in n if base[i] / T[i] - 1 > H.TOL]; fast = [i for i in n if 1 - base[i] / T[i] > H.TOL]
    text = [title, f"From {os.path.basename(path)} ({ev['stage']}). {len(cases)} cases with a stable prediction judged ({len(ev.get('unstable') or [])} left out: unstable). "
            f"{len(cases) - len(slow) - len(fast)} within {H.TOL:.0%}, {len(slow)} predicted too slow, {len(fast)} too fast; median error {med([err(base, i) for i in n])}.\n\n"]
    rows, fixed_by = [], {}
    for key, e in ledger['hypotheses'].items():
        last = e['history'][-1] if e['history'] else None
        rows.append([key, e['claim'], e['status'] + (' (REOPENED)' if e.get('reopened') else '') + (f" ({e['last']} this time)" if e.get('last') in H.NO_VERDICT and e.get('last') != e['status'] else ''), f"{last['fixed']}/{last['off']}, breaks {last['broken']}" if last else e.get('test_by', '')])
        if key in ns: fixed_by[key] = {i for i in slow + fast if err(ns[key], i) <= H.TOL}
    order = {'supported': 0, 'explains a part': 1, 'ruled out': 2, 'untested': 3}
    text.append(md(sorted(rows, key=lambda r: order.get(r[2].split(' (')[0], 5)), ['hypothesis', 'what would have to be true', 'status', 'evidence (fixed / off), or what would test it']))
    text.append('\n"untested" is hypothetical: nothing here speaks for or against it. A later run can reopen a verdict.\n')
    off = slow + fast; left = [i for i in off if not any(i in f for f in fixed_by.values())]
    per = [[k, sum(cases[i]['kernel'] == k for i in slow), sum(cases[i]['kernel'] == k for i in fast), sum(cases[i]['kernel'] == k for i in left)] for k in sorted({cases[i]['kernel'] for i in off})]
    text.append('\n### Cases that are off, per kernel\n\n' + md(per, ['kernel', 'too slow', 'too fast', 'no hypothesis fixes']))
    if left: text.append(f'\n### Not explained ({len(left)})\n\n' + md([[cases[i]['kernel'], ' '.join(map(str, cases[i]['args'])), f'{T[i]:.0f}', f'{base[i] / T[i]:.2f}x'] for i in sorted(left, key=lambda i: -err(base, i))],
                                                                    ['kernel', 'arguments', 'measured ns', 'predicted / measured']))
    if ev.get('unstable'): text.append(f"\n### Not judged: the prediction still moves with the sample size ({len(ev['unstable'])})\n\n" + md([[k, ' '.join(map(str, a))] for k, a in ev['unstable']], ['kernel', 'arguments']))
    for key, e in ledger['hypotheses'].items():
        if e['status'] in ('supported', 'explains a part'): nxt.append(f'probe directly: "{e["claim"]}" ({e["status"]})')
    if left: nxt.append(f'{len(left)} cases are explained by no hypothesis: missing theory or missing data, add a hypothesis or time their parts separately')
    if ev.get('unstable'): nxt.append(f"{len(ev['unstable'])} cases have no stable prediction: raise SIM_FIT_ITERS / SIM_SECONDS, or they stay unjudged")
    return ''.join(text)


def coverage_section(folder, md, nxt):
    """what this run never measured or never checked"""
    folder = Path(folder); out = '## What is missing from this run\n\n'; rows = []
    latest = lambda pat: (lambda f: json.load(open(f[-1])) if f else None)(sorted(glob.glob(str(folder / pat))))
    pair = latest('pairing_*.json'); routes = latest('routes/route_kernels.json'); cache = latest('cachecheck/cache_check_*.json'); consts = latest('machine_constants_*.json')
    cases = (pair or {}).get('cases') or []
    failed = [c for c in cases if c.get('error')]
    rows.append(['kernel cases that failed to run or lower', f"{len(failed)} of {len(cases)}" + (': ' + '; '.join(f"{c['kernel']} {c['args']}" for c in failed[:5]) if failed else '')])
    ran = {f.split('::')[1] for c in cases for f in ((c.get('counts') or {}).get('functions') or {})}
    if routes:
        none = [r for r, v in routes['routes'].items() if not v['kernels']]
        all_k = sorted({k for v in routes['routes'].values() for k in v['kernels']})
        never = [k for k in all_k if k.split('::')[-1].split('<')[0] not in ran]
        rows.append([f"routes with no recorded kernel ({len(none)} of {len(routes['routes'])}): their time is in a library or in unrecorded host code", ', '.join(none) or '-'])
        rows.append([f'recorded kernels that no timed case runs ({len(never)} of {len(all_k)})', ', '.join(never) or '-'])
        if never: nxt.append(f'coverage: {len(never)} kernels of registered routes have no timed case, so nothing is known about their predictions')
    if not (folder / 'routes' / 'timed.csv').exists(): rows.append(['route timings', 'none'])
    by = {}
    for c in cases:
        if c.get('measured_ns'): by.setdefault(c['kernel'], set()).add(c.get('level'))
    thin = [f"{k} ({', '.join(sorted(map(str, v)))})" for k, v in sorted(by.items()) if 'DRAM' not in v]
    rows.append(['kernels never timed with a working set beyond the last-level cache', ', '.join(thin) or '-'])
    if cache and consts:
        llc = cache['geometry']['llc'][0]
        sizes = {(c['kernel'], tuple(c['args'])): sum((c.get('array_bytes') or {}).values()) for c in cases}
        big = sum(sizes.get((r['kernel'], tuple(r['args'])), 0) > llc for r in cache['rows'])
        rows.append(['miss counts checked against drcachesim', f"{len(cache['rows'])} of {len(cases)} cases, {big} with arrays larger than the last-level cache"])
        rows.append(['kernels never checked against drcachesim', ', '.join(sorted(set(by) - {r['kernel'] for r in cache['rows']})) or '-'])
        rows.append(['cache levels without one checked miss', ', '.join(l for l in ('LLC', 'DTLB2') if all(max(r['hw'][l], r['drcachesim'][l]) < 64 for r in cache['rows'])) or '-'])
    env = ((consts or {}).get('meta') or {})
    rows.append(['huge-page policy while timing', env.get('thp') or 'not recorded'])
    rows.append(['constants not measured', env.get('note') or '-'])
    rows.append(['processor counters (cycles, misses, page walks) of the real kernels', 'not recorded by any stage: miss counts and walk costs are only ever simulated'])
    return out + md(rows, ['gap', 'detail'])
