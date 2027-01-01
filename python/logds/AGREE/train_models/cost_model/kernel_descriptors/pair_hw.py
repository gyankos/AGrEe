#!/usr/bin/env python3
"""Pairs the MEASURED time of every probed ForeSum kernel case with its prediction on the simulated machine:
    extract.py descriptor -> lowering.to_program (probe-call program) -> probecalls.simulate (hw.py)  and  pricer.Pricer (probe tables only)
    measured: probe_kernel_cost, the cases of probe_cases.py (the ones validate_costs.py and probegen/batch1.py time)
Nothing is fitted and nothing is listed by hand: which functions a case runs, how often each loop iterates, which branches are taken and how the loops nest come from a counted run of the same case
(probe_counts.py); what one iteration does comes from the descriptors. Every gap of the program is written next to the case in the export.
The simulator's sample of a call is raised until the prediction stops moving (machine_sim/sampling.py: --sim-iters, --sim-tol, --sim-seconds; memory: LOGDS_MEM_BYTES).
Cases with large arrays are also timed with those arrays on 2 MiB pages (PROBE_HUGE=1): measured evidence for what address translation costs this computer (machine_sim/hypotheses.py).
usage: pair_hw.py --probe BUILD/probe_kernel_cost --constants machine_constants.json [--out DIR] [--reps K] [--quick] [--kernels a,b] [--measured pairing.json]
  --measured  reuse the measured times of an earlier export (re-predict only: after a change to hw.py, the lowering or the constants)
Writes DIR/pairing_<processor>_<vector width>_<start of the run>.json (schema agree.pairing/1), .csv and .log (export_names.py)."""
import argparse, concurrent.futures, contextlib, csv, dataclasses, json, math, multiprocessing, os, subprocess, sys, tempfile, time
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, 'machine_sim', 'portable'))
import build_machine as bm
import export_names as xn
import probe_counts
import timing_core as tc
from features import evaluate
from probe_cases import BASE, GRIDS, cases
from machine_sim.hw import OpClass, AccessKind, PROBE_PROTOCOL
from machine_sim.lowering import loop_to_probe_loop
from machine_sim.probecalls import Access, ArrayClass, Branch, Loop, Ops, Program, Seq, State, footprint, leaf_loops
from machine_sim.sampling import Limits, stable
from machine_sim.instructions import count_all, floor_ns
from machine_sim.pricer import Pricer

REPO = HERE
while REPO != os.path.dirname(REPO) and not os.path.isdir(os.path.join(REPO, 'src', 'computation_graph')): REPO = os.path.dirname(REPO)
KERNELS = os.path.join(REPO, 'src', 'computation_graph', 'components', 'nodes', 'ForeSum', 'kernels')
NOT_INLINED = 'callee is not inlined'


def symbols_missing(node, env):
    bad = []
    for x in [x for x in node.body if isinstance(x, Access) and x.cls.name == 'STRIDED']:
        try: evaluate(str(x.stride), env)
        except Exception: bad.append(x)
    return bad


# lowering choices left to converge.py, both read off the source; each is switched on only if it brings the predictions of this computer closer (and the held-out ones no further):
#   scalar_fp     the scalar floating point operations a loop body writes (descriptor `fp.scalar`), besides its vector operations
#   loop_control  the increment and compare of every loop that is not unrolled, also of loops with no work of their own
#   nest_order    the loops' iterations interleaved as the nest runs them, instead of one loop after the other
RULES = ('scalar_fp', 'loop_control', 'nest_order')
RULES_FILE = os.path.join(HERE, 'extraction_rules.json')


def load_rules(path=RULES_FILE):
    """the lowering rules that converge.py selected against the traces (none when the file is absent)"""
    return json.load(open(path))['rules'] if os.path.exists(path) else {}


def random_runs(kernel, a):
    """a property of the DATA of a probe case (probe_kernel_cost's generators), not of the source: which arrays are read in contiguous runs that start at random rows -> {array: elements per run}"""
    if kernel == 'dot_rows': return dict(B=a[1], **({'A': a[1]} if len(a) > 3 and a[3] == 1 else {}))
    if kernel == 'dot_blocked': return dict(B=a[1])
    if kernel == 'sdd': return dict(B=a[2])          # arguments: variant nnz n rows
    if kernel == 'csc': return dict(G=a[2], **({'val': 1} if len(a) > 4 and a[4] == 1 else {}))
    if kernel == 'axpy': return dict(G=a[1], W=a[1])
    return {}


def own_work(l): return any(v for o in (l.get('array_ops') or {}).values() for v in o.values()) or any((l.get('classes') or {}).get(k) for k in ('arith', 'div', 'sqrt', 'reduce'))


_counts = {}                      # (kernel, args) -> the counted run (probe_counts.py); filled from a measurement file when one is re-predicted


def from_json(counted):
    """a counted run read back from a results file: JSON made the loop numbers into text"""
    for f in counted['functions'].values(): f['loops'] = {int(k): v for k, v in f['loops'].items()}
    return counted


def counts_of(kernel, a):
    key = (kernel, tuple(a))
    if key not in _counts: _counts[key] = probe_counts.run(os.environ.get('BUILD_DIR_ABS') or os.path.join(REPO, os.environ.get('BUILD_DIR') or 'BUILD-hw'), kernel, a)
    return _counts[key]


def build(desc, kernel, a, L, rules=None):
    """-> (Program, env, loop provenance, notes). Which loops, how often, which branches and in what order come from the counted run of the case; what one iteration does from the descriptors."""
    counted = counts_of(kernel, a); arrays = counted['arrays']; nodes, prov, notes = [], [], []; runs = random_runs(kernel, a); leaf_of = {}
    fixed = {(f, l) for f, l in counted.get('fixed', [])}
    rules = rules or {}
    for fn, f in counted['functions'].items():
        d = desc.get(fn)
        if d is None: notes.append(f'no descriptor for {fn}'); continue
        env = probe_counts.environment(d, f, L); names = probe_counts.aliases(d, fn, counted)
        pointers = {x['name'] for x in d.get('params', []) if x.get('pointer')}; loops = {l['id']: l for l in d.get('loops', [])}

        def host(l):
            """the loop that runs this loop's body after unrolling: itself, or the nearest enclosing one whose count is not a compile-time constant"""
            h = l
            while (fn, h) in fixed and loops[h].get('parent') is not None: h = loops[h]['parent']
            return h
        work = {}                                                       # host loop -> operations of one of its iterations
        for l in d.get('loops', []):
            trips = f['loops'].get(l['id'], 0.0); h = host(l['id']); outer = f['loops'].get(h, 0.0)
            if trips <= 0 or outer <= 0: continue
            node = loop_to_probe_loop(l, (), notes)
            node.body = [x for x in node.body if not isinstance(x, Access) or x.array in pointers or x.array in arrays or x.array in names]      # a local array of vectors is a set of registers
            for x in symbols_missing(node, env): notes.append(f'{fn} loop {l["id"]}: stride {x.stride} of {x.array} not known, taken as 1'); x.stride = '1'
            rates = [min(b['hits'] / b['of'], 1 - b['hits'] / b['of']) for b in f['branches'] if b['loop'] == l['id'] and b['of'] > 0 and b['hits'] < b['of']]      # as often mispredicted as the rarer side happens
            node.body += [Branch('1', repr(float(r))) for r in rates if r > 0]
            if rules.get('scalar_fp'):
                sc = (l.get('fp') or {}).get('scalar') or {}
                ops = {k: int(v) for k, v in ((OpClass.FP_DIV, sc.get('/', 0)), (OpClass.FP_ADD, sum(n for o, n in sc.items() if o != '/'))) if v}
                if ops: node.body.append(Ops(ops, {}))
            if rules.get('loop_control') and h == l['id']: node.body.append(Ops({OpClass.BIT: 2}, {}))
            times = max(1, int(round(trips / outer)))                   # 1 for the host itself
            if h != l['id']:                                            # unrolled: what advances an address between iterations is the surviving loop's variable
                for x in node.body:
                    c = (loops[h].get('access') or {}).get(x.array) if isinstance(x, Access) else None
                    if c is None: continue
                    x.cls = {'strided': ArrayClass.STRIDED, 'indirect': ArrayClass.INDIRECT, 'append': ArrayClass.APPEND}.get(c['cls'], ArrayClass.UNIT)
                    x.stride = str(c.get('coef', '1')) if x.cls is ArrayClass.STRIDED else '1'
                for x in symbols_missing(node, env): notes.append(f'{fn} loop {h}: stride {x.stride} of {x.array} not known, taken as 1'); x.stride = '1'
            for x in node.body:
                if isinstance(x, Access):
                    x.count *= times
                    if x.cls.name == 'STRIDED': x.stride = repr(evaluate(x.stride, env))
                    x.array = names.get(x.array, x.array)
                    if x.array in runs: x.cls, x.run, x.stride, x.extent = ArrayClass.UNIT, int(runs[x.array]), '1', None
                    if x.cls.name == 'INDIRECT': x.extent = repr(arrays.get(x.array, 0) / 4 or float(1 << 20)); x.clustered = '0'
                elif isinstance(x, Ops): x.counts = {k: v * times for k, v in x.counts.items()}; x.chain = {k: v * times for k, v in x.chain.items()}
                elif isinstance(x, Branch): x.count = str(times)
            work.setdefault(h, []).extend(node.body)
        for h, body in work.items():
            if not body: continue                                       # nothing left once registers are taken out: the loop's own cost is in its parent's
            trips = f['loops'][h]; label = f"{fn.split('::')[1]} loop {h}"; leaf_of[(fn, h)] = len(nodes); nodes.append(Loop(repr(float(trips)), body, label=label))
            prov.append(dict(label=label, trips=float(trips), calls=f['calls'], trips_expr=loops[h].get('trips')))
    used = {x.array for n in nodes for x in n.body if isinstance(x, Access)}
    for u in sorted(used - set(arrays)): notes.append(f'array {u}: size unknown, not part of the declared state')
    prog = Program(Seq(nodes), {k: repr(float(v)) for k, v in arrays.items() if k in used})
    if rules.get('nest_order'): prog.order = probe_counts.order_tree(counted, leaf_of)
    return prog, {}, prov, sorted(set(notes))


def declared_state(prog, C):
    """what the previous identical call left (PROBE_PROTOCOL warms up before it times): what ONE call touches is resident at the smallest level holding it, else the last level is full of this kernel's own lines"""
    written = {x.array for n in prog.root.children for x in n.body if isinstance(x, Access) and x.kind is not AccessKind.LOAD}
    ws = footprint(leaf_loops(prog.root), {}, prog.arrays, vector_bytes=int(C.get('vector_bytes', 32))); repeated = PROBE_PROTOCOL.warmup_calls > 0
    for lvl, key in enumerate(('l1_size_bytes', 'l2_size_bytes', 'llc_size_bytes')):
        size = max(C.get(key, 0), C.get('llc_effective_bytes', 0)) if lvl == 2 else C.get(key, 0)
        if ws <= 0.9 * size: return State(resident=tuple((a, lvl, a in written) for a in prog.arrays), repeated=repeated), ('L1', 'L2', 'LLC')[lvl]
    return State(pollute=1.0, pollute_dirty=0.5 if written else 0.0, repeated=repeated), 'DRAM'


def all_cases(quick, only):
    out = [(n, BASE[n], a) for n, a in cases()] + [(n, n, a) for g in GRIDS.values() for n, a in g]
    if only: out = [c for c in out if c[0] in only]
    if quick:                                  # per kernel: the first, a middle and the last case of its grid
        by = {}
        for c in out: by.setdefault(c[0], []).append(c)
        out = [c for v in by.values() for c in ([v[0], v[len(v) // 2], v[-1]] if len(v) > 2 else v)]
    return out


def measure(probe, core, base, a, reps, extra=None):
    ts = []
    for _ in range(reps):
        cmd = [*tc.prefix(core), probe, base] + [str(x) for x in a] + (['x'] if base == 'outer' else [])
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=600, env={**os.environ, **PROBE_PROTOCOL.env, **(extra or {})})
        if r.returncode:                  # both streams: a library that gives up (oneMKL's FATAL ERROR, for one) says why on stdout
            said = ' | '.join(l.strip() for l in (r.stdout + '\n' + r.stderr).splitlines() if l.strip() and not l.startswith(('array ', 'sketch ', 'rowlen ', 'blockeq ')))
            raise RuntimeError(f"exit {r.returncode}: {said[-600:] or 'no output'}\n    command: {' '.join(cmd)}")
        line = [l for l in r.stdout.splitlines() if l.startswith(base + ',')][-1].split(',')
        ts.append(float(line[-3]))
    return ts


def median(v): v = sorted(v); return v[len(v) // 2]


HUGE_BYTES = 1 << 20          # the probe puts float arrays of at least this size on huge pages when asked (PROBE_HUGE, probe_kernel_cost.cpp)


_predict = {}                 # what every prediction of this run shares (set before the workers fork)


def predict(i):
    """the prediction of one measured case -> (index, its row, the line of the log)"""
    g = _predict; r = dict(g['rows'][i]); name, base, args = g['todo'][i]; head = f"[{i + 1}/{len(g['todo'])}] {name:14s} {' '.join(map(str, args)):22s}"
    if 'measured_ns' not in r: return i, r, f"{head} FAILED {r.get('error', 'not timed')}"
    try:
        prog, env, r['loops'], r['notes'] = build(g['desc'], base, args, g['L'], g['rules']); r['counts'] = counts_of(base, args)
        if not prog.root.children: raise RuntimeError('no loop of this kernel could be lowered')
        prog.state, r['level'] = declared_state(prog, g['C']); r['array_bytes'] = {k: float(v) for k, v in prog.arrays.items()}
        sim, r['sim'] = stable(prog, lambda: bm.platform_from_constants(g['constants'])[0], env, 4, g['vb'], 1, g['limits'])
        r['hw_sim_ns'] = sim.ns; r['frontend_ns'] = floor_ns(r.get('instructions'), g['C'], bm.platform_from_constants(g['constants'])[0])
        r['hw_ns'] = max(sim.ns, r['frontend_ns']); price = Pricer(g['K']).price(prog, env, steady=False); r['pricer_ns'] = price.ns
        for loop, (_, cyc, _t) in zip(r['loops'], sim.loops): loop['hw_cycles_per_iter'] = cyc
        for loop, (_, ns, _t, comp) in zip(r['loops'], price.loops): loop['pricer_ns_per_iter'] = ns; loop['pricer_components_ns'] = comp
        note = '' if r['sim']['converged'] else f"  NOT CONVERGED ({r['sim']['stopped']} limit at {r['sim']['iterations']} iterations)"
        return i, r, f"{head} {r['level']:4s} measured {r['measured_ns']:12.0f} ns  hw.py {r['hw_ns']:12.0f} ({r['hw_ns'] / r['measured_ns']:5.2f}x)  pricer {r['pricer_ns']:12.0f} ({r['pricer_ns'] / r['measured_ns']:5.2f}x){note}"
    except Exception as e:
        r['error'] = f'{type(e).__name__}: {e}'; return i, r, f'{head} FAILED {r["error"]}'


def summary(rows, key):
    e = [abs(r[key] / r['measured_ns'] - 1) for r in rows if r.get(key) and r.get('measured_ns')]
    q = [r[key] / r['measured_ns'] for r in rows if r.get(key) and r.get('measured_ns')]
    return dict(n=len(e), median_abs_err=median(e) if e else None, median_ratio=median(q) if q else None, within_2x=sum(0.5 <= x <= 2 for x in q) / len(q) if q else None)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0]); ap.add_argument('--probe'); ap.add_argument('--constants', required=True); ap.add_argument('--out', default='.')
    ap.add_argument('--descriptors'); ap.add_argument('--reps', type=int, default=3); ap.add_argument('--quick', action='store_true'); ap.add_argument('--kernels'); ap.add_argument('--measured'); ap.add_argument('--rules', default=RULES_FILE); ap.add_argument('--core', default='auto')
    ap.add_argument('--sim-iters', help="most iterations of a loop to simulate, or 'auto' (memory and time decide)"); ap.add_argument('--sim-tol', type=float); ap.add_argument('--sim-seconds', type=float, help='time per case'); ap.add_argument('--jobs', type=int, default=0, help='processes predicting (default: all cores)')
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
    if not a.probe and not a.measured: ap.error('--probe (to time) or --measured (to reuse times) is needed')
    started = time.time(); when = xn.stamp(started)
    K = json.load(open(a.constants)); C = {k: v['value'] for k, v in K['constants'].items() if v['value'] is not None}; vb = int(C.get('vector_bytes', 32)); L = vb // 4
    old = json.load(open(a.measured)) if a.measured else None
    timed_on = old.get('timed_on') if old else xn.cpu_model()      # the processor the measured times are of: the names say it
    out = lambda ext: os.path.join(a.out, xn.name('pairing', timed_on, vb, when, ext))
    log = open(out('log'), 'w')
    def say(msg):
        print(msg, flush=True); log.write(msg + '\n'); log.flush()
    path = a.descriptors
    if not path:
        path = os.path.join(a.out, 'descriptors.json')
        subprocess.run([sys.executable, os.path.join(HERE, 'extract.py'), '--root', KERNELS, '--out', path], check=True, capture_output=True)
    desc = {f"{d['file']}::{d['function']}" + (f"#{d['index']}" if d.get('index') else ''): d for d in json.load(open(path))}
    reuse = {}; huge = {}; counted = {}; rules = load_rules(a.rules)
    if a.measured:
        if old.get('vector_bytes', vb) != vb: raise SystemExit(f"the times of {a.measured} were taken with {old['vector_bytes']}-byte vectors, these constants are for {vb}: time the kernels again")
        reuse = {(r['kernel'], tuple(r['args'])): r['measured_reps_ns'] for r in old['cases'] if r.get('measured_reps_ns')}
        huge = {(r['kernel'], tuple(r['args'])): r['measured_huge_reps_ns'] for r in old['cases'] if r.get('measured_huge_reps_ns')}
        counted = {(c['kernel'], tuple(c['args'])): c['instructions'] for c in old['cases'] if c.get('instructions')}
        _counts.update({(BASE[r['kernel']] if r['kernel'] in BASE else r['kernel'], tuple(r['args'])): from_json(r['counts']) for r in old['cases'] if r.get('counts')})
    if a.probe: os.environ.setdefault('BUILD_DIR_ABS', os.path.dirname(os.path.abspath(a.probe)))
    if vb == 32: os.environ['LOGDS_PROBE_NO_AVX512'] = '1'      # the kernels are timed with the vector width the constants were calibrated with
    core = None if a.measured else tc.cpu(a.core)
    todo = all_cases(a.quick, set(a.kernels.split(',')) if a.kernels else None)
    say(f'timed on: {timed_on}; {xn.width(vb)}; started {when}')
    say(f'{len(todo)} cases; constants {a.constants}; ' + (f'measured times reused from {a.measured}' if a.measured else f'timing on cpu {core}, {a.reps} processes per case'))
    rows = []
    if a.probe:                                   # SHIELD=1 / GOVERNOR=1: the core is isolated for the timings, as in the calibration
        from pinning import pinned
        timing = pinned(core)
    else: timing = contextlib.nullcontext()
    with timing:                                  # first every timing, then the predictions: nothing else runs beside a timed kernel
        for i, (name, base, args) in enumerate(todo):
            r = dict(kernel=name, args=list(args))
            try:
                if (name, tuple(args)) in reuse:
                    r['measured_reps_ns'] = reuse[(name, tuple(args))]
                    if (name, tuple(args)) in counted: r['instructions'] = counted[(name, tuple(args))]
                    if (name, tuple(args)) in huge: r['measured_huge_reps_ns'] = huge[(name, tuple(args))]
                elif a.measured: continue
                else:
                    r['measured_reps_ns'] = measure(a.probe, core, base, args, a.reps)
                    if sum(counts_of(base, args)['arrays'].values()) >= HUGE_BYTES: r['measured_huge_reps_ns'] = measure(a.probe, core, base, args, a.reps, {'PROBE_HUGE': '1'})
                r['measured_ns'] = median(r['measured_reps_ns'])
                if r.get('measured_huge_reps_ns'): r['measured_huge_ns'] = median(r['measured_huge_reps_ns'])
                if a.probe: say(f"[{i + 1}/{len(todo)}] timed {name:14s} {' '.join(map(str, args)):22s} {r['measured_ns']:12.0f} ns" + (f"  on huge pages {r['measured_huge_ns']:12.0f} ns" if 'measured_huge_ns' in r else ''))
            except Exception as e:
                r['error'] = f'{type(e).__name__}: {e}'
                if i == 0 and a.probe: raise SystemExit('the probe program does not run on this computer (the first case failed, the rest would too): run the command above by hand\n' + r['error'])
            rows.append(r)
    if not any('measured_ns' in r for r in rows): raise SystemExit('no case could be timed')
    need = [r for r in rows if 'measured_ns' in r and not r.get('instructions')]
    if need and a.probe and vb == 32:                 # what the compiled kernel executes: after the timings, so nothing runs beside them
        import converge
        starts, ends, _ = converge.kernel_code(a.probe, 'AVX2'); names = {(n, tuple(x)): b for n, b, x in todo}
        argvs = [[names[(r['kernel'], tuple(r['args']))]] + [str(x) for x in r['args']] + (['x'] if names[(r['kernel'], tuple(r['args']))] == 'outer' else []) for r in need]
        for r, n in zip(need, count_all(a.probe, argvs, (starts, ends), a.jobs or len(os.sched_getaffinity(0)))):
            if n: r['instructions'] = n
        say(f"instructions of the compiled kernels counted for {sum('instructions' in r for r in need)} of {len(need)} cases")
    elif need: say('instructions not counted (' + ('Valgrind runs no AVX-512' if vb != 32 else 'no probe program') + '): predictions have no front-end floor')
    todo = [t for t in todo if any((t[0], list(t[2])) == (r['kernel'], r['args']) for r in rows)]
    jobs = a.jobs or max(1, len(os.sched_getaffinity(0)))
    limits = Limits.of(a.sim_iters, a.sim_tol, a.sim_seconds, jobs)
    say(f'predicting with {jobs} processes; sample raised until within {limits.tol:.0%}, at most {limits.seconds:.0f} s a case, iterations capped by ' + (f'{limits.max_iters}' if limits.max_iters else 'memory'))
    _predict.update(rows=rows, todo=todo, desc=desc, L=L, C=C, K=K, vb=vb, rules=rules, constants=a.constants, limits=limits)
    with concurrent.futures.ProcessPoolExecutor(jobs, mp_context=multiprocessing.get_context('fork')) as pool:
        for i, r, line in pool.map(predict, range(len(rows))): rows[i] = r; say(line)
    names = sorted({r['kernel'] for r in rows}); summ = {n: {k: summary([r for r in rows if r['kernel'] == n], k) for k in ('hw_ns', 'pricer_ns')} for n in names}
    summ['all'] = {k: summary(rows, k) for k in ('hw_ns', 'pricer_ns')}
    for n, s in summ.items():
        h, p = s['hw_ns'], s['pricer_ns']
        if not h['n'] and not p['n']: continue
        text = lambda m: f"median |err| {100 * m['median_abs_err']:5.1f}%, predicted/measured {m['median_ratio']:5.2f}, within 2x {100 * m['within_2x']:3.0f}%" if m['n'] else 'no prediction'
        say(f"{n:14s} n={max(h['n'], p['n']):3d}  hw.py: {text(h)}   pricer: {text(p)}")
    meta = dict(schema='agree.pairing/1', created=time.strftime('%Y-%m-%dT%H:%M:%S%z', time.localtime(started)), duration_s=round(time.time() - started, 1), timed_on=timed_on, predicted_on=xn.cpu_model(), constants_file=os.path.abspath(a.constants), machine=K.get('meta'), constants={k: dict(value=v['value'], prov=v.get('prov')) for k, v in K['constants'].items()},
                probe=a.probe, rules=rules, reps=a.reps, sampling=dataclasses.asdict(limits), protocol=dataclasses.asdict(PROBE_PROTOCOL), core=core, measured_from=a.measured, vector_bytes=vb, quick=a.quick)
    json.dump(dict(meta, summary=summ, cases=rows), open(out('json'), 'w'), indent=1)
    with open(out('csv'), 'w', newline='') as f:
        w = csv.writer(f); w.writerow(['kernel', 'args', 'level', 'measured_ns', 'hw_ns', 'pricer_ns', 'hw_over_measured', 'pricer_over_measured', 'error', 'notes'])
        for r in rows:
            m = r.get('measured_ns'); w.writerow([r['kernel'], ' '.join(map(str, r['args'])), r.get('level'), m, r.get('hw_ns'), r.get('pricer_ns'), r['hw_ns'] / m if m and r.get('hw_ns') else '', r['pricer_ns'] / m if m and r.get('pricer_ns') else '', r.get('error', ''), '; '.join(r.get('notes', []))])
    say(f'duration {time.time() - started:.0f} s')
    say(f"written: {out('json')} (and .csv, .log)")


if __name__ == '__main__': main()
