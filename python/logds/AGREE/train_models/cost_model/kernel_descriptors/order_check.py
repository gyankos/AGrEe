"""Does the fitted simulator rank alternative algorithms as the machine does?  For every set of alternatives on identical inputs: the order from the measured repetitions,
the order from hw.py, and their comparison pair by pair (cpo.py). Two kinds of sets:
  kernels   the kernel variants of probe_cases.SETS; hw.py runs the program extracted from the source (what adapt refines and training uses)
  routes    every algorithm accepting the same operands (routes/sets.csv, tune_routes sized --sets 1); hw.py replays the trace of one execution out of the same binary
            (route_trace.py), so library calls are included. This judges the machine model; no extracted program stands behind a route yet
Algorithms are only ever compared within a set: the same tensors, the same query. A simulated time is the median over page-frame assignments (what differs between two
processes). Its spread is that between the assignments together with the relative timing noise of the measured repetitions of the same algorithm on the same tensors and query.
usage: order_check.py --probe <probe_kernel_cost> --constants <machine constants> --out <folder> [--route-sets sets.csv --tune <tune_routes> [--drrun drrun]] [--sim-bytes a,b]
       [--rules extraction_rules.json] [--reps 5] [--core auto] [--quick] [--jobs N]"""
import argparse, concurrent.futures, csv, hashlib, json, math, multiprocessing, os, random, re, shutil, subprocess, sys
HERE = os.path.dirname(os.path.abspath(__file__))
for p in (HERE, os.path.join(HERE, 'machine_sim', 'portable'), os.path.dirname(HERE)): sys.path.insert(0, p)
import converge as C
import cpo
import export_names as xn
import route_trace as RT

ALONE_BYTES = 8388608       # from this size on, each algorithm of a set is traced in a process of its own (a trace holds the whole process: tens of GB for a set)
ITERS = 4000                # iterations sampled per simulation of a program (on these kernels 2000 and 16000 differ by at most 4 %, and cost 0.6-20 s)
SIM_BYTES = (32768, 524288, 8388608, 67108864)      # what is traced; the last lies beyond the last-level cache and costs 15 min per algorithm. LOGDS_SIM_BYTES or --sim-bytes narrows it
WIDTH_BYTES = SIM_BYTES[2]      # the sets made at other inner-loop widths are traced up to here: the width question is about the loops, not about memory


def route_times(path):
    """sets.csv -> {(case, algorithm): [ms of every repetition]}"""
    out = {}
    for r in csv.DictReader(open(path)):
        if r['status'] == 'ok' and r['want'] == 'any' and float(r['ms']) > 0: out.setdefault((r['case'], r['route']), []).append(float(r['ms']))
    return out


def with_noise(measured, sims):
    """(median, MAD) of a simulated time: the spread between the page-frame assignments together with the timing noise of the machine, as a share of the time, taken ONLY from the
    measured repetitions of the same algorithm on the same tensors and query. A difference the machine did not resolve there does not count as resolved in the simulation"""
    m, d = cpo.stats(measured); s, t = cpo.stats(sims)
    return s, math.hypot(t, d / m * s)


def judge_set(name, shape, measured, sims):
    """one set = the same tensors and query. measured: {algorithm: [ms]}, sims: {algorithm: [ms]} -> its record. An algorithm with fewer than 3 repetitions has no MAD: it is listed, not judged"""
    few = sorted(a for a, v in measured.items() if len(v) < 3)
    both = [a for a in measured if a in sims and a not in few]
    if len(both) < 2: return None
    if bad := [a for a in both if min(sims[a]) <= 0]: raise RuntimeError(f'hw.py returned no time for {name} {shape}: {bad}')
    simulated = {a: with_noise(measured[a], sims[a]) for a in both}
    m = cpo.order({a: measured[a] for a in both}); s = cpo.order(simulated); diff = cpo.compare(m, s)
    return dict(set=name, shape=shape, measured_ms={a: measured[a] for a in both}, simulated_ms={a: sims[a] for a in both}, simulated_spread_ms={a: v[1] for a, v in simulated.items()},
                measured_order=cpo.show(m), simulated_order=cpo.show(s), measured_cpo=cpo.final(m), simulated_cpo=cpo.final(s),
                measured_preference=cpo.show_final(m), simulated_preference=cpo.show_final(s), refused=m['refused'], not_simulated=sorted(set(measured) - set(sims)), too_few_repetitions=few, compare=diff)


# what is judged beside the evenly spaced sampling (which stays the main result): the same pairs with the simulated values replaced
RANDOM, WHOLE = 'evenly spaced and random windows', 'whole call where small'
ALSO = {RANDOM: lambda spaced, more: spaced + more['random'], WHOLE: lambda spaced, more: more['full'] or spaced}


def judge_also(name, shape, measured, traced):
    """-> {sampling: its orders and comparison}; 'sampled_only' names the algorithms too large to be simulated whole"""
    out = {}
    for label, pick in ALSO.items():
        r = judge_set(name, shape, measured, {a: pick(v[0], v[4]) for a, v in traced.items()})
        if not r: continue
        out[label] = {k: r[k] for k in ('simulated_ms', 'simulated_spread_ms', 'simulated_order', 'simulated_cpo', 'simulated_preference', 'compare')}
        if label == WHOLE: out[label]['sampled_only'] = sorted(a for a in r['simulated_ms'] if not traced[a][4]['full'])
    return out


def show(r):
    print(f"{r['set']} {r['shape']}\n  measured   {r['measured_order']}\n  simulated  {r['simulated_order']}\n  " + ', '.join(f'{len(v)} {k}' for k, v in r['compare'].items() if v)
          + (f"\n  not simulated: {', '.join(r['not_simulated'])}" if r['not_simulated'] else ''), flush=True)


def kernel_job(job):
    """one variant of a kernel set: hw.py on its program, once per page-frame assignment"""
    desc, base, args, vb, rules, K, constants = job
    import pair_hw as P
    prog = P.build(desc, base, args, vb // 4, rules)[0]; prog.state, _ = P.declared_state(prog, K); out = []
    for seed in range(RT.SEEDS):
        hp = C.bm.platform_from_constants(constants)[0]; hp.os_mm._rng = random.Random(seed)
        out.append(C.simulate(prog, hp, {}, 4, vb, ITERS, 1, warm_share=0.5).ns / 1e6)
    return out


def split_width(witness):
    """'<route>.n16' -> ('<route>', '16'): the inner-loop width a set was made with; ('<route>', '') for the witness's own"""
    m = re.fullmatch(r'(.*)\.n(\d+)', witness)
    return (m[1], m[2]) if m else (witness, '')


def route_job(job):
    """one trace (a set, or one algorithm of a large one) and its replays -> (case, {algorithm: ...}, error)"""
    case, witness, size, only, algorithms, tune, drrun, vb, constants, cache = job
    # hours of tracing on the large cases: each result is kept, and a run that is started again takes it from here. Keyed by everything it depends on
    stamp = '|'.join([case, only, str(vb), str(RT.SEEDS), open(constants).read()] + [f'{os.path.getsize(f)} {os.path.getmtime(f)}' for f in (tune, RT.__file__, C.__file__, C.bm.__file__, *filter(None, [RT.twin(tune)]))])
    kept = os.path.join(cache, hashlib.sha256(stamp.encode()).hexdigest()[:24] + '.json')
    if os.path.exists(kept): return case, json.load(open(kept)), None
    name, width = split_width(witness)
    try:
        cases = RT.trace_set(tune, drrun, name, size, vb, C.lines_cap(constants), (*(('--widths', width) if width else ()), *(('--algorithms', only) if only else ())))
        ms = lambda c: [ns / 1e6 for ns in RT.replay(c, constants)]
        got = {}
        for k, c in cases.items():
            if not k.endswith('|any'): continue
            spaced = ms(c); more = c['more']
            full = spaced if c['whole'] else ms(dict(more['full'], warm=c['warm'])) if 'full' in more else None
            random_ = [x for name in sorted(more) if name.startswith('random') for x in ms(dict(more[name], warm=c['warm']))]
            got[k.split('|')[1]] = (spaced, c['instructions'], c['unclassified'], c['threads'], dict(full=full, random=random_))
        json.dump(got, open(kept + '.tmp', 'w')); os.replace(kept + '.tmp', kept)
        return case, got, None
    except (RuntimeError, OSError, MemoryError) as e:
        if only or len(algorithms) < 2: return case, {}, f"{only + ': ' if only else ''}{type(e).__name__}: {e}"
    # the tracer can die on one algorithm's code (a crash of DynamoRIO itself): the others of the set are then traced one by one, and only that one is lost
    got, errors = {}, []
    for a in algorithms:
        _, one, error = route_job((case, witness, size, a, algorithms, tune, drrun, vb, constants, cache))
        got.update(one)
        if error: errors.append(error)
    return case, got, '; '.join(errors) or None


def traced_all(pool, work, jobs):
    """route_job over `work`, as they finish. A worker the system kills (memory) takes its whole pool along: what was left is then done one at a time, each in a pool of its
    own, and only the job that dies alone is given up"""
    left = dict(enumerate(work))
    try:
        running = {pool.submit(route_job, job): i for i, job in left.items()}
        for f in concurrent.futures.as_completed(running):
            result = f.result(); del left[running[f]]; yield result
    except concurrent.futures.process.BrokenProcessPool:
        print(f'a worker was killed (memory?): the remaining {len(left)} are traced one at a time', flush=True)
    finally: pool.shutdown(cancel_futures=True)
    for job in left.values():
        one = concurrent.futures.ProcessPoolExecutor(1, mp_context=multiprocessing.get_context('fork'))
        try: yield one.submit(route_job, job).result()
        except concurrent.futures.process.BrokenProcessPool: yield job[0], {}, f"{job[3] or job[1]}: the process was killed while tracing or replaying (out of memory?)"
        finally: one.shutdown()


def default_jobs(folder):
    """traces run side by side as far as the cores, the memory (6 GB each) and the disk of the traces (10 GB each) allow: what a 64 MB case needs"""
    free = next((int(l.split()[1]) * 1024 for l in open('/proc/meminfo') if l.startswith('MemAvailable:')), 8 << 30)
    return max(1, min(len(os.sched_getaffinity(0)), free // (6 << 30), shutil.disk_usage(folder).free // (10 << 30)))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0]); ap.add_argument('--probe', required=True); ap.add_argument('--constants', required=True); ap.add_argument('--out', required=True)
    ap.add_argument('--rules'); ap.add_argument('--reps', type=int, default=5); ap.add_argument('--core', default='auto'); ap.add_argument('--quick', action='store_true')
    ap.add_argument('--route-sets'); ap.add_argument('--tune'); ap.add_argument('--drrun'); ap.add_argument('--sim-bytes'); ap.add_argument('--jobs', type=int, default=0)
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True); a.probe = os.path.realpath(a.probe); a.constants = os.path.abspath(a.constants)
    os.environ['BUILD_DIR_ABS'] = os.path.dirname(a.probe)
    if a.route_sets and not a.tune: ap.error('--route-sets needs --tune, the tune_routes binary that timed them')
    drrun = C.find_drrun(a.drrun) if a.route_sets else None
    if a.route_sets and not drrun: raise SystemExit('the route sets are replayed from a DynamoRIO trace: no drrun (mise run build:dynamorio, or --drrun / $DRRUN)')
    vb = C.vector_bytes(a.constants)
    if vb == 32: os.environ['LOGDS_PROBE_NO_AVX512'] = '1'      # before anything counts or times a kernel
    import pair_hw as P, probe_cases, timing_core as tc
    from pinning import pinned
    model = xn.cpu_model(); when = xn.stamp(); out = lambda ext: os.path.join(a.out, xn.name('order_check', model, vb, when, ext))
    dpath = os.path.join(a.out, 'descriptors.json')
    subprocess.run([sys.executable, os.path.join(HERE, 'extract.py'), '--root', P.KERNELS, '--out', dpath], check=True, capture_output=True)
    desc = {f"{d['file']}::{d['function']}": d for d in json.load(open(dpath))}
    rules = (json.load(open(a.rules)).get('rules') if a.rules else None) or {}
    K = {k: v['value'] for k, v in json.load(open(a.constants))['constants'].items() if v['value'] is not None}
    os.environ['LOGDS_TRACE_DIR'] = os.path.abspath(os.environ.get('LOGDS_TRACE_DIR') or a.out)      # the results' disk, not /tmp
    cache = os.path.join(a.out, 'simulated'); os.makedirs(cache, exist_ok=True); jobs = a.jobs or default_jobs(os.environ['LOGDS_TRACE_DIR'])
    if a.tune: a.tune = os.path.realpath(a.tune)
    core = tc.cpu(a.core); results = []; failed = []
    # ---- every timing first, nothing else beside them
    kernel_sets = []
    for name, (base, variants, shapes) in probe_cases.SETS.items():
        shapes = shapes[::4] if a.quick else shapes
        with pinned(a.core):
            for s in shapes: kernel_sets.append((name, base, variants, s, {v: [t / 1e6 for t in P.measure(a.probe, core, base, [v, *s], a.reps)] for v in variants}))
    routes = route_times(a.route_sets) if a.route_sets else {}
    # ---- kernel sets
    flat = [(desc, base, [v, *s], vb, rules, K, a.constants) for _, base, variants, s, _ in kernel_sets for v in variants]
    for _, base, args, *_ in flat: P.build(desc, base, args, vb // 4, rules)      # the loop counts: taken here, once (a counting build), and inherited by the forked workers
    pool = concurrent.futures.ProcessPoolExecutor(jobs, mp_context=multiprocessing.get_context('fork'))
    sims = iter(list(pool.map(kernel_job, flat)))
    for name, base, variants, s, measured in kernel_sets:
        r = judge_set(name, ' '.join(map(str, s)), measured, {v: next(sims) for v in variants}); results.append(dict(r, kind='kernels')); show(r)
    # ---- route sets
    cases = {}
    for (case, route), v in routes.items(): cases.setdefault(case, {})[route] = v
    asked = a.sim_bytes or os.environ.get('LOGDS_SIM_BYTES')
    wanted = {int(x) for x in asked.split(',')} if asked else set(SIM_BYTES[:2] if a.quick else SIM_BYTES)
    todo, untraced = [], []
    for case in sorted(cases):
        witness, size = case[len('set.'):].rsplit('.b', 1)
        (todo if int(size) in wanted and (asked or not split_width(witness)[1] or int(size) <= WIDTH_BYTES) else untraced).append((witness, int(size), case))
    work = [(case, w, b, only, sorted(cases[case]), a.tune, drrun, vb, a.constants, cache) for w, b, case in todo for only in (sorted(cases[case]) if b >= ALONE_BYTES else [''])]
    got = {}
    for done, (case, traced, error) in enumerate(traced_all(pool, work, jobs), 1):
        got.setdefault(case, {}).update(traced); print(f'  traced {done}/{len(work)}: {case}', flush=True)
        if error: failed.append(dict(set=case, error=error)); print(f'NOT SIMULATED {case}: {error}', flush=True)
    for witness, size, case in todo:
        traced = got.get(case, {})
        r = judge_set(witness, f'{size} bytes', cases[case], {k: v[0] for k, v in traced.items()})
        if not r: failed.append(dict(set=case, error=f'fewer than two algorithms with 3 repetitions and a trace ({len(traced)} traced)')); continue
        r.update(kind='routes', instructions={k: v[1] for k, v in traced.items()}, unclassified={k: v[2] for k, v in traced.items()}, threads={k: v[3] for k, v in traced.items()},
                 also=judge_also(witness, f'{size} bytes', cases[case], traced))
        results.append(r); show(r)
    covered = sorted({x for r in results if r['kind'] == 'routes' for x in r['measured_ms']})
    uncovered = sorted({route for _, route in routes} - set(covered))
    totals = {kind: {c: sum(len(r['compare'][c]) for r in results if r['kind'] == kind) for c in cpo.CATEGORIES} for kind in ('kernels', 'routes')}
    total = {c: totals['kernels'][c] + totals['routes'][c] for c in cpo.CATEGORIES}
    md = ['# Measured against simulated order', '', f'{model}; {vb}-byte vectors; {len(results)} sets of alternatives, {sum(total.values())} pairs.', '',
          '| pairs | kernel sets | route sets | verdict |', '|---:|---:|---:|---|']
    md += [f"| {total[c]} | {totals['kernels'][c]} | {totals['routes'][c]} | {c} |" for c in total]
    md += ['', f'Route algorithms measured: {len({x for _, x in routes})}; compared with a simulation: {len(covered)}.' + (f" Never compared: {', '.join(uncovered)}." if uncovered else '')]
    if untraced: md += [f"Sizes not traced (--sim-bytes {','.join(map(str, sorted(wanted)))}): {', '.join(c for _, _, c in untraced)}."]
    also_totals = {label: {c: sum(len(r['also'][label]['compare'][c]) for r in results if label in r.get('also', {})) for c in cpo.CATEGORIES} for label in ALSO}
    md += ['', '## Route sets under the other samplings', '', f'| evenly spaced | {RANDOM} | {WHOLE} | verdict |', '|---:|---:|---:|---|']
    md += [f"| {totals['routes'][c]} | {also_totals[RANDOM][c]} | {also_totals[WHOLE][c]} | {c} |" for c in cpo.CATEGORIES]
    apart = [(r['set'], r['shape'], a, cpo.stats(v)[0], cpo.stats(r['also'][WHOLE]['simulated_ms'][a])[0]) for r in results if WHOLE in r.get('also', {})
             for a, v in r['simulated_ms'].items() if a not in r['also'][WHOLE]['sampled_only']]
    off = [x for x in apart if abs(x[3] / x[4] - 1) > 0.25]
    md += ['', f'Evenly spaced windows against the whole call: {len(off)} of {len(apart)} simulated times are more than 25% apart.'] + [f'- {s} {h}: {a} {v:.4g} ms, whole {w:.4g} ms' for s, h, a, v, w in off]
    if failed: md += ['', '## Not simulated', ''] + [f"- {f['set']}: {f['error']}" for f in failed]
    md += ['', '## Per set', '']
    for r in results:
        md += [f"### {r['set']} {r['shape']} ({r['kind']})", '', f"- measured: {r['measured_order']}", f"- simulated: {r['simulated_order']}",
               f"- final CPO, measured: {r['measured_preference']}", f"- final CPO, simulated: {r['simulated_preference']}"]
        md += [f"- simulated, {label}: {v['simulated_order']}" for label, v in r.get('also', {}).items()]
        if r['not_simulated']: md += [f"- not simulated: {', '.join(r['not_simulated'])}"]
        md += [f"- {c}: " + '; '.join(f'{x} / {y} (measured {p}, simulated {q})' for x, y, p, q in r['compare'][c]) for c in (cpo.REVERSED, cpo.CLAIMS, cpo.EXPLORE, cpo.WEAK) if r['compare'][c]] + ['']
    open(out('md'), 'w').write('\n'.join(md) + '\n')
    json.dump(dict(schema='agree.order_check/2', machine=model, vector_bytes=vb, totals=total, totals_by_kind=totals, also_totals=also_totals, sets=results, not_simulated=failed, untraced=[c for *_, c in untraced],
                   algorithms_never_compared=uncovered), open(out('json'), 'w'), indent=1)
    print('\nroute pairs: evenly spaced | random added | whole call where small\n' + '\n'.join(f"{totals['routes'][c]:5d} {also_totals[RANDOM][c]:5d} {also_totals[WHOLE][c]:5d}  {c}" for c in cpo.CATEGORIES))
    print('\n' + '\n'.join(f'{n:5d}  {c}' for c, n in total.items()) + f"\nwritten: {out('md')} and .json", flush=True)


if __name__ == '__main__': main()
