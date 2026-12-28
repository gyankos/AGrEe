"""Why is hw.py off on some cases, and what was never measured at all: the second half of hw_postmortem.py.

Each HYPOTHESIS names one possible cause and changes exactly that in the simulated machine (or the program). Every timed case is replayed from what the results folder holds (the counted runs,
descriptors.json, the probed constants), so it needs neither the build nor the computer the times were taken on. A cause that is real must bring the cases that are off back within TOL
without pushing the good ones out; one that does not is ruled out for this machine. A replay is a test of the SIMULATOR's assumption, not a measurement: what survives still needs a probe."""
import contextlib, glob, json, multiprocessing as mp, os, statistics, sys
from pathlib import Path

K = Path(__file__).resolve().parents[1] / 'python/logds/AGREE/train_models/cost_model/kernel_descriptors'
TOL = 0.30                                   # a case within this relative error is "fine" (the threshold converge.py calls unexplained)


def _set(obj, **kw):
    for k, v in kw.items():
        if not hasattr(obj, k): raise AttributeError(f'{type(obj).__name__} has no {k}')      # a renamed knob must not make a silent no-op
        setattr(obj, k, v)


def free_translation(hp, prog):
    hp.mem.mmu.translate = lambda va, f=hp.mem.mmu.translate: (f(va)[0], 0.0, 0.0)


def more_overlap(hp, prog): _set(hp.mem.mshrs, max_entries=4 * hp.mem.mshrs.max_entries); _set(hp.core, rob_entries=4 * hp.core.rob_entries)
def no_dependency(hp, prog):
    from machine_sim.probecalls import leaf_loops
    for l in leaf_loops(prog.root): l.dep_distance = 0


# key -> (what would have to be true, change to the machine / program, sample size)
HYPOTHESES = {
    'translation':  ('address translation (TLB misses, page walks) is over-charged at all', free_translation, 4000),
    'walkers':      ('the processor walks more page tables at once than the model says', lambda hp, p: _set(hp.mem.mmu.pwc, walkers=4), 4000),
    'walk overlap': ('a cache miss does not wait for its own page walk', lambda hp, p: _set(hp.mem.mmu.pwc, serialize_with_miss=False), 4000),
    'huge pages':   ('the arrays sit on 2 MiB pages', lambda hp, p: _set(hp.mem.mmu, thp_enabled=True), 4000),
    'overlap':      ('more misses are in flight at once (4x fill buffers and reorder window)', more_overlap, 4000),
    'DRAM latency': ('a DRAM access is cheaper (half the latency)', lambda hp, p: _set(hp.mem.dram, base_latency_ns=0.5 * hp.mem.dram.base_latency_ns), 4000),
    'bandwidth':    ('the memory channel is the false limit (4x bandwidth)', lambda hp, p: _set(hp.mem.dram, peak_bandwidth_gbps=4 * hp.mem.dram.peak_bandwidth_gbps), 4000),
    'prefetch':     ('the hardware prefetches further (16 lines, stores too)', lambda hp, p: _set(hp.mem.prefetcher, distance=16, trains_on_stores=True), 4000),
    'gather':       ('the probed gather cost is wrong (none charged)', lambda hp, p: _set(hp.core, gather_cycles=0.0), 4000),
    'dependency':   ('the addresses do not wait for earlier iterations', no_dependency, 4000),
    'short sample': ('4000 simulated iterations are too few (16000)', lambda hp, p: None, 16000),
}

_ctx = {}


def _load(folder):
    sys.path[:0] = [str(K), str(K / 'machine_sim' / 'portable')]
    import pair_hw as P, build_machine as bm
    doc = json.load(open(sorted(glob.glob(f'{folder}/pairing_*.json'))[-1]))
    named = Path(folder) / os.path.basename(doc.get('constants_file') or '')            # the constants the recorded predictions were made with
    cf = str(named if named.is_file() else sorted(glob.glob(f'{folder}/machine_constants_*.json'))[-1])
    C = {k: v['value'] for k, v in json.load(open(cf))['constants'].items() if v['value'] is not None}
    desc = {f"{d['file']}::{d['function']}" + (f"#{d['index']}" if d.get('index') else ''): d for d in json.load(open(f'{folder}/descriptors.json'))}
    cases = [r for r in doc['cases'] if r.get('counts') and r.get('measured_ns') and r.get('hw_ns')]
    for r in cases: P._counts[(P.BASE.get(r['kernel'], r['kernel']), tuple(r['args']))] = P.from_json(r['counts'])
    _ctx.update(P=P, bm=bm, cf=cf, C=C, desc=desc, cases=cases, vb=int(doc.get('vector_bytes') or C.get('vector_bytes', 32)), rules=doc.get('rules') or {})


def _replay(job):
    """one case under one hypothesis ('' = as recorded) -> (case, hypothesis, ns or None, why not)"""
    i, key = job; c = _ctx; r = c['cases'][i]; P = c['P']
    try:
        from machine_sim.probecalls import simulate
        vb = c['vb']
        prog, env, _, _ = P.build(c['desc'], P.BASE.get(r['kernel'], r['kernel']), tuple(r['args']), vb // 4, c['rules'])
        prog.state, _ = P.declared_state(prog, c['C'])
        hp, _, _ = c['bm'].platform_from_constants(c['cf'])
        _, change, iters = HYPOTHESES[key] if key else ('', lambda hp, p: None, 4000)
        change(hp, prog)
        return i, key, simulate(prog, hp, env, 4, vb, iters, 1, steady=False).ns, ''
    except Exception as e:
        return i, key, None, f'{type(e).__name__}: {e}'


def replay(folder, jobs=None):
    """-> (cases, {hypothesis: [ns per case]}, failures)"""
    _load(str(folder)); cases = _ctx['cases']
    todo = [(i, k) for i in range(len(cases)) for k in ['', *HYPOTHESES]]
    got = {k: [None] * len(cases) for k in ['', *HYPOTHESES]}; bad = []
    with mp.get_context('spawn').Pool(jobs or os.cpu_count(), initializer=_load, initargs=(str(folder),)) as pool:
        for n, (i, key, ns, why) in enumerate(pool.imap_unordered(_replay, todo, chunksize=2)):
            got[key][i] = ns
            if why: bad.append(why)
            if n % 200 == 0: print(f'  hypotheses: {n}/{len(todo)} replays', flush=True)
    return cases, got, bad


def err(p, t): return abs(p / t - 1)
def med(x): return f'{100 * statistics.median(x):.0f}%' if x else '-'


def hypotheses_section(folder, out_dir, md, nxt, jobs=None):
    title = '## Causes tested by replaying the simulator\n\n'
    if not glob.glob(f'{folder}/pairing_*.json'): return title + '_no pairing, nothing to replay_\n'
    cases, got, bad = replay(folder, jobs)
    base = got['']; ok = [i for i in range(len(cases)) if base[i] is not None]
    if not ok: return title + f'_no case could be replayed: {bad[:1]}_\n'
    T = [r['measured_ns'] for r in cases]
    slow = [i for i in ok if base[i] / T[i] - 1 > TOL]; fast = [i for i in ok if 1 - base[i] / T[i] > TOL]; good = [i for i in ok if i not in slow and i not in fast]
    same = sum(err(base[i], cases[i]['hw_ns']) < 0.01 for i in ok)
    text = [title, f'{len(ok)} cases replayed; {same} give the recorded prediction to within 1%' + ('' if same == len(ok) else ' (the rest: the code changed since the run)') + f'. Of them {len(good)} are within {TOL:.0%}, '
            f'{len(slow)} predicted too slow, {len(fast)} too fast. "fixed": an off case brought within {TOL:.0%}; "broken": a fine case pushed outside.\n\n']
    rows, fixes, verdicts = [], {}, {}
    for key, (claim, _, _) in HYPOTHESES.items():
        v = got[key]
        if any(v[i] is None for i in ok): rows.append([key, claim, 'did not run', '', '', '', '']); continue
        cells = []
        for group in (slow, fast):
            fixed = [i for i in group if err(v[i], T[i]) <= TOL]
            cells.append(f"{len(fixed)}/{len(group)} ({med([err(base[i], T[i]) for i in group])} -> {med([err(v[i], T[i]) for i in group])})")
        broken = sum(err(v[i], T[i]) > TOL for i in good); fixed = [i for i in slow + fast if err(v[i], T[i]) <= TOL]; fixes[key] = set(fixed)
        unmoved = all(err(v[i], base[i]) < 0.02 for i in ok); off = len(slow) + len(fast)
        verdict = ('no effect: ruled out' if unmoved else 'ruled out' if len(fixed) - broken <= 0.1 * off else
                   'supported' if len(fixed) >= 0.5 * off and broken <= 0.1 * len(good) else 'explains a part')
        verdicts[key] = (verdict, len(fixed), broken)
        rows.append([key, claim, *cells, f'{broken}/{len(good)}', med([err(v[i], T[i]) for i in ok]), verdict])
    text.append(f'As recorded, median error over all replayed cases: {med([err(base[i], T[i]) for i in ok])}.\n\n')
    text.append(md(rows, ['hypothesis', 'what would have to be true', 'too slow: fixed (median error)', 'too fast: fixed (median error)', 'broken', 'median error, all', 'verdict']))
    # per kernel: which cause, and what none of them touches
    off = slow + fast; left = [i for i in off if not any(i in f for f in fixes.values())]
    per = []
    for k in sorted({cases[i]['kernel'] for i in off}):
        mine = [i for i in off if cases[i]['kernel'] == k]
        best = sorted(fixes, key=lambda h: -sum(i in fixes[h] for i in mine))[:3]
        per.append([k, len(mine), sum(i in slow for i in mine), ', '.join(f"{h} {sum(i in fixes[h] for i in mine)}" for h in best if any(i in fixes[h] for i in mine)) or '-', sum(i in left for i in mine)])
    text.append('\n### Cases that are off, per kernel\n\n' + md(per, ['kernel', 'off', 'of them too slow', 'cases fixed by (top three)', 'fixed by nothing']))
    text.append(f'\n### Not explained: {len(left)} cases that no single hypothesis brings within {TOL:.0%}\n\n' +
                md([[cases[i]['kernel'], ' '.join(map(str, cases[i]['args'])), f'{T[i]:.0f}', f'{base[i] / T[i]:.2f}x',
                     min(((k, got[k][i]) for k in fixes), key=lambda kv: err(kv[1], T[i]))[0],
                     f"{min((got[k][i] for k in fixes), key=lambda p: err(p, T[i])) / T[i]:.2f}x"] for i in sorted(left, key=lambda i: -err(base[i], T[i]))],
                   ['kernel', 'arguments', 'measured ns', 'hw.py / measured', 'closest hypothesis', 'its ratio']))
    with open(out_dir / 'hypotheses.csv', 'w') as f:
        f.write('kernel,args,measured_ns,as_recorded,' + ','.join(fixes) + '\n')
        for i in ok: f.write(f"{cases[i]['kernel']},{' '.join(map(str, cases[i]['args']))},{T[i]},{base[i]:.1f}," + ','.join(f'{got[k][i]:.1f}' for k in fixes) + '\n')
    if verdicts.get('short sample', ('', 0, 0))[1]:
        text.append('\n"short sample" is not a property of the hardware: where it fixes cases, the recorded prediction depends on how many iterations were simulated, and that has to be '
                    'settled (a larger PAIR_MAX_ITERS until the predictions stop moving) before those cases say anything about the machine model.\n')
    for key, (verdict, n, broken) in verdicts.items():
        if verdict in ('supported', 'explains a part'): nxt.append(f'probe directly: "{HYPOTHESES[key][0]}" ({verdict}: fixes {n} cases, breaks {broken})')
    if left: nxt.append(f'{len(left)} cases are explained by none of the hypotheses: add one, or time their parts separately')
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
