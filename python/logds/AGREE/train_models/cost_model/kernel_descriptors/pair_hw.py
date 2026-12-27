#!/usr/bin/env python3
"""Pairs the MEASURED time of every probed ForeSum kernel case with its prediction on the simulated machine:
    extract.py descriptor -> lowering.to_program (probe-call program) -> probecalls.simulate (hw.py)  and  pricer.Pricer (probe tables only)
    measured: probe_kernel_cost, the cases of probe_cases.py (the ones validate_costs.py and probegen/batch1.py time)
Nothing is fitted. What the source walker does not give (which symbol of a case is which variable, how often a callee runs, array sizes) is the BINDINGS table below; every such choice and every
gap of the program is written next to the case in the export.
usage: pair_hw.py --probe BUILD/probe_kernel_cost --constants machine_constants.json [--out DIR] [--reps K] [--quick] [--kernels a,b] [--measured pairing.json]
  --measured  reuse the measured times of an earlier export (re-predict only: after a change to hw.py, the lowering or the constants)
Writes DIR/pairing_<processor>_<vector width>_<start of the run>.json (schema agree.pairing/1), .csv and .log (export_names.py)."""
import argparse, contextlib, csv, dataclasses, json, math, os, subprocess, sys, tempfile, time
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, 'machine_sim', 'portable'))
import build_machine as bm
import export_names as xn
import static_sizes
import timing_core as tc
from features import evaluate
from probe_cases import BASE, GRIDS, cases
from machine_sim.hw import AccessKind, PROBE_PROTOCOL
from machine_sim.lowering import loop_to_probe_loop
from machine_sim.probecalls import Access, ArrayClass, Branch, Program, Seq, State, footprint, leaf_loops, simulate
from machine_sim.pricer import Pricer

REPO = HERE
while REPO != os.path.dirname(REPO) and not os.path.isdir(os.path.join(REPO, 'src', 'computation_graph')): REPO = os.path.dirname(REPO)
KERNELS = os.path.join(REPO, 'src', 'computation_graph', 'components', 'nodes', 'ForeSum', 'kernels')
NOT_INLINED = 'callee is not inlined'


def part(fn, env, calls=1, note=None, when=None, rates=None): return dict(fn=fn, env=env, calls=calls, note=note, when=when or {}, rates=rates or {})      # when: condition text -> how often it holds for the DATA of this case; rates: how often a predictor gets it wrong


def bindings(kernel, a, L):
    """probe case -> (parts, array bytes, notes). One part = one function's innermost loops, run `calls` times; env gives the symbols of its trip and stride expressions."""
    if kernel == 'dot_rows':
        nnz, n, rows = a[:3]
        return [part('sddmm/sddmm_simd.cpp::DotRows', dict(nnz=nnz, n=n))], dict(A=rows * n * 4, B=rows * n * 4, offA=nnz * 8, offB=nnz * 8, out=nnz * 4), ['the random row starts of B (and of A for the _rand cases) are not expressed: A and B are swept in order']
    if kernel == 'csc':
        nrows, rn, N, grows = a[:4]; nnz = nrows * rn
        return [part('tspmm/tspmm_simd.cpp::Csc', dict(nrows=nrows, N=N, e1=rn, e0=0))], dict(G=grows * N * 4, val=nnz * 4, src=nnz * 4, grow=nnz * 4, out=nrows * N * 4), ['the stores of the output rows sit in a non-innermost loop and are not in the program']
    if kernel == 'axpy':
        R, N, C = a[:3]
        return [part('tspmm/tspmm_simd.cpp::Axpy', dict(N=N), calls=R, note='l1_workspace calls Axpy once per batch entry')], dict(x=C * N * 4, y=C * N * 4), ['the R calls sweep x and y in order instead of R random rows', 'the gather of W back to the output is not in the program']
    if kernel == 'dot_blocked':
        nnz, n, rows, share = a[:4]
        alone = 1.0 if share < 4 else 0.0          # the probe shares an A row between `share` consecutive cells: below 4 every group takes the one-cell path, a callee
        parts = [part('sddmm/sddmm_simd.cpp::DotRowsBlocked', dict(nnz=nnz, n=n), when={'offA[e+1]!=oa||offA[e+2]!=oa||offA[e+3]!=oa': alone})]
        if alone: parts.append(part('sddmm/sddmm_simd.cpp::DotOneBlk', dict(n=n), calls=nnz, note='one call per cell'))
        return parts, dict(A=rows * n * 4, B=rows * n * 4, a=rows * n * 4, b=rows * n * 4, offA=nnz * 8, offB=nnz * 8, out=nnz * 4), []   # a, b: the callees' pointers into A, B
    if kernel == 'dot_cells':
        nnz, n, W = a[:3]
        return [part('sddmm/sddmm_simd.cpp::DotCellsVec', dict(nnz=nnz, n=n, sA=W, sB=W))], dict(A=n * W * 4, B=n * W * 4, offA=nnz * 8, offB=nnz * 8, out=nnz * 4), []
    if kernel == 'outer':
        nA, nB = a[:2]
        return [part('outer/outer_simd.cpp::OuterRows', dict(nA=nA, nB=nB)), part('outer/outer_simd.cpp::Row', dict(n=nB), calls=nA, note='one Row call per element of a')], dict(a=nA * 4, b=nB * 4, out=nA * nB * 4), []
    if kernel == 'star_bwd':
        m, S, B, ny = a[:4]
        return [part('dense/dense_fused_simd.cpp::StarBwdRS', dict(S=S, B=B, m=m, ny=ny, r_s0=1))], dict(r=m * S * B * 4, g=S * 4, v=ny * 4, out=S * B * ny * 4), ['r_s0 bound to 1 (row sums contiguous)']
    if kernel == 'chain_tile':
        A, B, C, D = a[:4]; z = a[4] / 100 if len(a) > 4 else 0.0                # share of X entries that are 0 (the zero-skip)
        return [part('dense/dense_fused_simd.cpp::ChainRows', dict(B=B, C=C, D=D, R=4, NV=2, cw=min(2 * L, C), ldx=B, t_s0=2 * L, t_s1=1, acc_s0=2, acc_s1=1), calls=A // 4, note='chain_tile calls ChainRows once per 4 rows', when={'x!=0.f': 1 - z, '!any': z ** 4}, rates={'x!=0.f': min(z, 1 - z)})], \
               dict(X=A * B * 4, W1=B * C * 4, W2=C * D * 4, Y=A * D * 4), ['the walker records few of the FMAs of ChainRows (register arrays acc[r][v]): arithmetic is undercounted']
    raise KeyError(kernel)


def symbols_missing(node, env):
    bad = []
    for e in [node.trips] + [x.stride for x in node.body if isinstance(x, Access) and x.cls.name == 'STRIDED']:
        try: evaluate(str(e), env)
        except Exception: bad.append(str(e))
    return bad


RULES = ()          # lowering choices left to converge.py: none. Per-row work and register arrays follow from the source (machine_sim/THEORY.md, 5)
RULES_FILE = os.path.join(HERE, 'extraction_rules.json')


def load_rules(path=RULES_FILE):
    """the lowering rules that converge.py selected against the traces (none when the file is absent)"""
    return json.load(open(path))['rules'] if os.path.exists(path) else {}


def random_runs(kernel, a):
    """a property of the DATA of a probe case (probe_kernel_cost's generators), not of the source: which arrays are read in contiguous runs that start at random rows -> {array: elements per run}"""
    if kernel == 'dot_rows': return dict(B=a[1], **({'A': a[1]} if len(a) > 3 and a[3] == 1 else {}))
    if kernel == 'dot_blocked': return dict(B=a[1], b=a[1])
    if kernel == 'csc': return dict(G=a[2], **({'val': 1} if len(a) > 4 and a[4] == 1 else {}))
    if kernel == 'axpy': return dict(x=a[1], y=a[1])
    return {}


def own_work(l): return any(v for o in (l.get('array_ops') or {}).values() for v in o.values()) or any((l.get('classes') or {}).get(k) for k in ('arith', 'div', 'sqrt', 'reduce'))


def build(desc, kernel, a, L, rules=None):
    """-> (Program, env, loop provenance, notes) from the descriptors; every loop carries its own symbol values (two functions may name different things alike)"""
    parts, arrays, notes = bindings(kernel, a, L); nodes, prov, notes = [], [], list(notes); rules = rules or {}; runs = random_runs(kernel, a)         # how the probe's data are laid out: the simulated addresses follow it
    if runs: notes = [n for n in notes if 'random' not in n]
    for p in parts:
        d = desc.get(p['fn'])
        if d is None: notes.append(f"no descriptor for {p['fn']}"); continue
        env = dict(p['env'], L=L)
        pointers = {x['name'] for x in d.get('params', []) if x.get('pointer')}
        for l in [x for x in d.get('loops', []) if x.get('leaf') or own_work(x)]:
            node = loop_to_probe_loop(l, (), notes); bad = symbols_missing(node, env)
            if bad: notes.append(f"{p['fn']} loop {l['id']} left out: unbound symbol in {', '.join(bad)}"); continue
            n, taken = static_sizes.trips(d, l, env, p['when'])                  # exact count at these sizes; branch arms they rule out run 0 times
            trips = (n if n is not None else evaluate(node.trips, env) * taken) * p['calls']
            if trips <= 0: continue
            node.body = [x for x in node.body if not isinstance(x, Access) or x.array in pointers or x.array in arrays]      # a local array of vectors is a set of registers
            for x in node.body:
                if isinstance(x, Access) and x.array in runs: x.cls, x.run, x.stride, x.extent = ArrayClass.UNIT, int(runs[x.array]), '1', None
            for x in node.body:
                if isinstance(x, Access):
                    if x.cls.name == 'STRIDED': x.stride = repr(evaluate(x.stride, env))
                    if x.cls.name == 'INDIRECT': x.extent = repr(arrays.get(x.array, 0) / 4 or float(1 << 20)); x.clustered = '0'
            tested = {c for k in d.get('loops', []) if k.get('parent') == l['id'] for c, _ in k.get('cond') or [] if c in p['rates']}      # data-dependent tests this loop makes, once per iteration
            node.body += [Branch('1', repr(float(p['rates'][c]))) for c in sorted(tested) if p['rates'][c] > 0]
            node.trips = repr(float(trips)); node.label = f"{p['fn'].split('::')[1]} loop {l['id']}"; nodes.append(node)
            prov.append(dict(label=node.label, trips=float(trips), calls=p['calls'], trips_expr=l.get('trips'), note=p['note']))
    used = {x.array for n in nodes for x in n.body if isinstance(x, Access)}
    for u in sorted(used - set(arrays)): notes.append(f'array {u}: size unknown, not part of the declared state')
    prog = Program(Seq(nodes), {k: repr(float(v)) for k, v in arrays.items() if k in used})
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


def measure(probe, core, base, a, reps):
    ts = []
    for _ in range(reps):
        cmd = [*tc.prefix(core), probe, base] + [str(x) for x in a] + (['x'] if base == 'outer' else [])
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=600, env={**os.environ, **PROBE_PROTOCOL.env})
        if r.returncode:                  # both streams: a library that gives up (oneMKL's FATAL ERROR, for one) says why on stdout
            said = ' | '.join(l.strip() for l in (r.stdout + '\n' + r.stderr).splitlines() if l.strip() and not l.startswith(('array ', 'sketch ', 'rowlen ', 'blockeq ')))
            raise RuntimeError(f"exit {r.returncode}: {said[-600:] or 'no output'}\n    command: {' '.join(cmd)}")
        line = [l for l in r.stdout.splitlines() if l.startswith(base + ',')][-1].split(',')
        ts.append(float(line[-3]))
    return ts


def median(v): v = sorted(v); return v[len(v) // 2]


def summary(rows, key):
    e = [abs(r[key] / r['measured_ns'] - 1) for r in rows if r.get(key) and r.get('measured_ns')]
    q = [r[key] / r['measured_ns'] for r in rows if r.get(key) and r.get('measured_ns')]
    return dict(n=len(e), median_abs_err=median(e) if e else None, median_ratio=median(q) if q else None, within_2x=sum(0.5 <= x <= 2 for x in q) / len(q) if q else None)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0]); ap.add_argument('--probe'); ap.add_argument('--constants', required=True); ap.add_argument('--out', default='.')
    ap.add_argument('--descriptors'); ap.add_argument('--reps', type=int, default=3); ap.add_argument('--quick', action='store_true'); ap.add_argument('--kernels'); ap.add_argument('--measured'); ap.add_argument('--rules', default=RULES_FILE); ap.add_argument('--core', default='auto')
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
    desc = {f"{d['file']}::{d['function']}": d for d in json.load(open(path))}
    reuse = {}; rules = load_rules(a.rules)
    if a.measured:
        if old.get('vector_bytes', vb) != vb: raise SystemExit(f"the times of {a.measured} were taken with {old['vector_bytes']}-byte vectors, these constants are for {vb}: time the kernels again")
        reuse = {(r['kernel'], tuple(r['args'])): r['measured_reps_ns'] for r in old['cases'] if r.get('measured_reps_ns')}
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
    with timing:
        for i, (name, base, args) in enumerate(todo):
            r = dict(kernel=name, args=list(args))
            try:
                if (name, tuple(args)) in reuse: r['measured_reps_ns'] = reuse[(name, tuple(args))]
                elif a.measured: continue
                else: r['measured_reps_ns'] = measure(a.probe, core, base, args, a.reps)
                r['measured_ns'] = median(r['measured_reps_ns'])
                prog, env, r['loops'], r['notes'] = build(desc, base, args, L, rules)
                if not prog.root.children: raise RuntimeError('no loop of this kernel could be lowered')
                prog.state, r['level'] = declared_state(prog, C); r['array_bytes'] = {k: float(v) for k, v in prog.arrays.items()}
                hp, _, _ = bm.platform_from_constants(a.constants)
                sim = simulate(prog, hp, env, 4, vb, int(os.environ.get('PAIR_MAX_ITERS', '4000')), 1, steady=False)
                r['hw_ns'] = sim.ns; price = Pricer(K).price(prog, env, steady=False); r['pricer_ns'] = price.ns
                for loop, (_, cyc, _t) in zip(r['loops'], sim.loops): loop['hw_cycles_per_iter'] = cyc
                for loop, (_, ns, _t, comp) in zip(r['loops'], price.loops): loop['pricer_ns_per_iter'] = ns; loop['pricer_components_ns'] = comp
                say(f"[{i + 1}/{len(todo)}] {name:14s} {' '.join(map(str, args)):22s} {r['level']:4s} measured {r['measured_ns']:12.0f} ns  hw.py {r['hw_ns']:12.0f} ({r['hw_ns'] / r['measured_ns']:5.2f}x)  pricer {r['pricer_ns']:12.0f} ({r['pricer_ns'] / r['measured_ns']:5.2f}x)")
            except Exception as e:
                r['error'] = f'{type(e).__name__}: {e}'; say(f"[{i + 1}/{len(todo)}] {name:14s} {' '.join(map(str, args)):22s} FAILED {r['error']}")
                if i == 0 and a.probe and 'measured_ns' not in r: raise SystemExit('the probe program does not run on this computer (the first case failed, the rest would too): run the command above by hand')
            rows.append(r)
        if not any('measured_ns' in r for r in rows): raise SystemExit('no case could be timed')
    names = sorted({r['kernel'] for r in rows}); summ = {n: {k: summary([r for r in rows if r['kernel'] == n], k) for k in ('hw_ns', 'pricer_ns')} for n in names}
    summ['all'] = {k: summary(rows, k) for k in ('hw_ns', 'pricer_ns')}
    for n, s in summ.items():
        h, p = s['hw_ns'], s['pricer_ns']
        if not h['n'] and not p['n']: continue
        text = lambda m: f"median |err| {100 * m['median_abs_err']:5.1f}%, predicted/measured {m['median_ratio']:5.2f}, within 2x {100 * m['within_2x']:3.0f}%" if m['n'] else 'no prediction'
        say(f"{n:14s} n={max(h['n'], p['n']):3d}  hw.py: {text(h)}   pricer: {text(p)}")
    meta = dict(schema='agree.pairing/1', created=time.strftime('%Y-%m-%dT%H:%M:%S%z', time.localtime(started)), duration_s=round(time.time() - started, 1), timed_on=timed_on, predicted_on=xn.cpu_model(), constants_file=os.path.abspath(a.constants), machine=K.get('meta'), constants={k: dict(value=v['value'], prov=v.get('prov')) for k, v in K['constants'].items()},
                probe=a.probe, rules=rules, reps=a.reps, protocol=dataclasses.asdict(PROBE_PROTOCOL), core=core, measured_from=a.measured, vector_bytes=vb, quick=a.quick)
    json.dump(dict(meta, summary=summ, cases=rows), open(out('json'), 'w'), indent=1)
    with open(out('csv'), 'w', newline='') as f:
        w = csv.writer(f); w.writerow(['kernel', 'args', 'level', 'measured_ns', 'hw_ns', 'pricer_ns', 'hw_over_measured', 'pricer_over_measured', 'error', 'notes'])
        for r in rows:
            m = r.get('measured_ns'); w.writerow([r['kernel'], ' '.join(map(str, r['args'])), r.get('level'), m, r.get('hw_ns'), r.get('pricer_ns'), r['hw_ns'] / m if m and r.get('hw_ns') else '', r['pricer_ns'] / m if m and r.get('pricer_ns') else '', r.get('error', ''), '; '.join(r.get('notes', []))])
    say(f'duration {time.time() - started:.0f} s')
    say(f"written: {out('json')} (and .csv, .log)")


if __name__ == '__main__': main()
