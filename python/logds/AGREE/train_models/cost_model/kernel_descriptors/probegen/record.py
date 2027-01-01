#!/usr/bin/env python3
"""What the kernels really do, read off the running C++ program (the counting build of probegen/instrument.py), not written by hand.
  1. generate + compile the counting build (again whenever a source changed: only the changed files are rebuilt)
  2. tune_routes calls: every algorithm of algorithm_entries() and every planner strategy runs on its witness grown from L1 to DRAM sizes (as far as the memory found at the start allows)
  3. OUT/kernel_calls.json   per (route, case): the functions that ran, their scalar arguments, loop iterations and branch-arm counts
     OUT/route_kernels.json  route -> kernels, in the schema the audit scripts read (route_table.py)
  4. with --time: the SAME cases timed by the ordinary tune_routes on the timing core -> OUT/timed.csv
usage: record.py --build BUILD --out DIR [--bytes a,b] [--routes a,b] [--mem-bytes N] [--time] [--core N] [--reps 5] [--quick]"""
import argparse, collections, json, os, re, subprocess, sys, tempfile
HERE = os.path.dirname(os.path.abspath(__file__)); KD = os.path.dirname(HERE); sys.path.insert(0, KD); sys.path.insert(0, HERE)
import extract as X
import instrument as I
from features import canonical

KERNELS = os.path.join(I.ROOT, I.KERNELS)
OPAQUE = re.compile(r'^(cblas_\w+|mkl_sparse_\w+|sgemm|mkl_\w+_kernel)$')
SIZES, QUICK_SIZES = '32768,524288,8388608,67108864,536870912', '32768,524288'    # timed; the last rungs run only where the memory found at the start allows
RECORDED_UP_TO = 8 << 20          # counting stops here: larger operands run the same kernels, only longer
SET_REPS = int(os.environ.get('LOGDS_SET_REPS') or 15)          # repetitions of every algorithm of a route set: they settle the median and the MAD the verdicts use
SET_WIDTHS = os.environ.get('LOGDS_SET_WIDTHS') or '0,16,64'  # inner-loop widths of the route sets; 0 = the witness's own (6 or 8)
ONE_THREAD = {'OMP_NUM_THREADS': '1', 'MKL_NUM_THREADS': '1'}       # spinning BLAS threads on one pinned core never finish


def memory_budget():
    """what a case may take: 60% of the memory that is free NOW (asked once, at the start of a campaign)"""
    env = os.environ.get('LOGDS_MEM_BYTES')
    if env: return int(env)
    for line in open('/proc/meminfo'):
        if line.startswith('MemAvailable:'): return int(line.split()[1]) * 1024 * 6 // 10
    return 4 << 30


def descriptors():
    """key (file::function[#overload]) -> descriptor of extract.py, over every counted area (instrument.py); file names as the counters name them"""
    with tempfile.TemporaryDirectory() as t:
        out = {}
        for i, area in enumerate(I.AREAS):
            root = os.path.join(I.ROOT, area); path = os.path.join(t, f'd{i}.json')
            if os.path.isfile(root):      # extract.py reads folders: a folder holding only this file, under its own name
                alone = os.path.join(t, f'a{i}'); os.mkdir(alone); os.symlink(root, os.path.join(alone, os.path.basename(root))); root = alone
            subprocess.run([sys.executable, os.path.join(KD, 'extract.py'), '--root', root, '--out', path], check=True, capture_output=True)
            for d in json.load(open(path)):
                d['file'] = I.key_path(os.path.join(I.ROOT, area, d['file']) if os.path.isdir(os.path.join(I.ROOT, area)) else os.path.join(I.ROOT, area))
                out[f"{d['file']}::{d['function']}" + (f"#{d['index']}" if d.get('index') else '')] = d
        return out


def run_counted(cmd, ctx=None, env=None, **kw):
    """run a program of the counting build -> {context: {function: counts}}"""
    with tempfile.NamedTemporaryFile(suffix='.tsv', delete=False) as f: raw = f.name
    try:
        r = subprocess.run(cmd, env={**os.environ, **ONE_THREAD, **(env or {}), 'LOGDS_KERNEL_CALLS': raw, **({'LOGDS_CALL_CONTEXT': ctx} if ctx else {})}, **kw)
        if r.returncode: raise RuntimeError(f'exit {r.returncode}: {" ".join(map(str, cmd))}')
        return raw, r
    except Exception:
        os.remove(raw); raise


def counted(cmd, sites, ctx=None, env=None, **kw):
    raw, _ = run_counted(cmd, ctx, env, **kw)
    try: return I.read(raw, sites)
    finally: os.remove(raw)


# ---------------------------------------------------------------------------- route -> kernel table
def base_name(arg):
    m = re.match(r'\(?&?([A-Za-z_]\w*)', re.sub(r'static_cast<[^>]*>', '', arg)); return m.group(1) if m else None


def call_graph(desc, sites):
    """caller -> [(callee, loop id, argument texts)], names resolved in the caller's file first; ambiguous names stay out"""
    by_short = collections.defaultdict(list)
    for k, d in desc.items(): by_short[d['function'].split('::')[-1]].append(k)
    graph = collections.defaultdict(list)
    for s in sites:
        if s['kind'] != 'fn': continue
        for c in s['calls']:
            found = by_short.get(c['short'], []); same = [k for k in found if k.split('::')[0] == s['fn'].split('::')[0]]
            pick = same or found
            if len(pick) == 1 and pick[0] != s['fn']: graph[s['fn']].append((pick[0], c['loop'], c['args']))
    return graph


def data_fp(d):
    """does a loop of this function do floating point work on data: vector arithmetic, or an access through a float*/double* parameter"""
    touched = set()
    for l in d['loops']: touched |= set(l.get('access') or {}) | set(l.get('array_ops') or {})
    floats = {p['name'] for p in d.get('params', []) if p.get('pointer') and re.search(r'\b(float|double)\b', p['type'])}
    return bool(d['loops']) and (bool(touched & floats) or any((l.get('classes') or {}).get('arith') for l in d['loops']))


def classify(desc, graph, executed, host_marked):
    """-> (kernels, helpers, hosts) among the executed functions of one route. A kernel does floating point work on data and is not marked _host in
    param_roles.json; a helper is a kernel another kernel of the same file calls from its loops; the rest with loops is orchestration.
    A route whose data is reached only through structures (no float pointer to see) falls back to the functions that count floating point operations."""
    same = lambda a, b: a.split('::')[0] == b.split('::')[0]
    own = {k for k in executed - host_marked if data_fp(desc[k])}
    if not own: own = {k for k in executed - host_marked if desc[k]['loops'] and desc[k].get('flops_expr', '0') != '0'}
    helpers = {g for f in own for g, at, _ in graph[f] if g in own and g != f and at is not None and same(f, g)}
    return own - helpers, helpers, {f for f in executed - own if desc[f]['loops']}


def plain_expr(text, d):
    """an argument's source text as an expression the model can evaluate: std::min/max, integer shifts, and the caller's loop variables at their first iteration"""
    t = re.sub(r'std::(min|max)(<[^<>]*>)?', r'\1', text)
    t = re.sub(r'\b1\s*<<\s*(\d+)', lambda m: str(1 << int(m.group(1))), t)
    for v in {l['var'] for l in d['loops'] if l.get('var')}: t = re.sub(rf'\b{re.escape(v)}\b', '0', t)
    return t


def evaluable(expr):
    """raise unless the expression is arithmetic over names (no member access, call other than min/max, or C++ syntax)"""
    import ast
    for node in ast.walk(ast.parse(expr, mode='eval')):
        if isinstance(node, (ast.Attribute, ast.Subscript)) or (isinstance(node, ast.Call) and getattr(node.func, 'id', None) not in ('min', 'max')): raise ValueError(expr)


def table(desc, sites, cases):
    """the generated route_kernels.json"""
    graph = call_graph(desc, sites); ran = collections.defaultdict(set)
    for c in cases:
        if c['status'] == 'ok': ran[c['route']] |= set(c['functions']) & set(desc)
        else: ran[c['route']] |= set()
    roles = json.load(open(os.path.join(KD, 'param_roles.json'))); host_marked = {k for k, v in roles['functions'].items() if v.get('_host')}
    kernels, helpers, hosts = set(), set(), set()
    for fs in ran.values():
        k, h, o = classify(desc, graph, fs, host_marked); kernels |= k; helpers |= h; hosts |= o
    kernels -= helpers; hosts -= kernels | helpers
    opaque = lambda fs: sorted({n.split('::')[-1] for f in fs for n in desc[f].get('calls', []) if OPAQUE.match(n.split('::')[-1])})

    def entry(fs):
        e = dict(kernels=sorted(fs & kernels), conf='recorded')
        if fs & hosts: e['host'] = sorted(fs & hosts)
        if opaque(fs): e['opaque'] = opaque(fs)
        return e
    routes = {r: entry(fs) for r, fs in ran.items() if not r.startswith(('plan.', 'legacy.'))}
    strategies = collections.defaultdict(set)
    for r, fs in ran.items():
        if r.startswith('plan.'): strategies[r.split('.')[2]] |= fs
    inline = {}
    role_of = lambda key: {**roles['defaults_by_name'], **{k: v for k, v in roles['functions'].get(key, {}).items() if not k.startswith('expr:') and k != '_host'}}
    for f in sorted(kernels):
        for g, at, args in graph[f]:
            if g not in helpers or at is None: continue
            arrays, callee_roles = {}, {}
            for p, a in zip(desc[g]['params'], args):
                if p['pointer'] and base_name(a): arrays[p['name']] = base_name(a)
                elif not p['pointer']:
                    try: value = canonical(desc[f], roles, plain_expr(a, desc[f]))['flops']; evaluable(value)
                    except Exception: continue
                    if value != role_of(g).get(p['name'], p['name']): callee_roles[p['name']] = value       # keyed by the callee's own symbol: what compose() renames
            inline.setdefault(f, []).append(dict(callee=g, at_loop=at, arrays=arrays, **({'callee_roles': callee_roles} if callee_roles else {})))
    facts = json.load(open(os.path.join(KD, 'kernel_facts.json')))
    return dict(_about='generated by probegen/record.py from a run of every registered route: do not edit', routes=routes,
                planner_strategies={s: entry(fs) for s, fs in sorted(strategies.items())}, internal_helpers=sorted(helpers), loop_priced=sorted(f for f in kernels if desc[f].get('flops_expr', '0') == '0'),
                integer_kernels=sorted(f for f in hosts if '_simd' in f.split('::')[0]), inline=inline, flops_override=facts['flops_override'], tensor_views=facts['tensor_views'])


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--build', required=True); ap.add_argument('--out', required=True)
    ap.add_argument('--bytes', default=''); ap.add_argument('--routes', default=''); ap.add_argument('--mem-bytes', type=int, default=0)
    ap.add_argument('--time', action='store_true'); ap.add_argument('--core'); ap.add_argument('--reps', type=int, default=0); ap.add_argument('--quick', action='store_true'); a = ap.parse_args()
    a.bytes = a.bytes or (QUICK_SIZES if a.quick else SIZES); a.reps = a.reps or (1 if a.quick else 5); budget = a.mem_bytes or memory_budget()
    build = os.path.abspath(a.build); out = os.path.abspath(a.out); os.makedirs(out, exist_ok=True)
    counting, sites = I.build(build)
    common = ['--bytes', a.bytes, '--mem-bytes', str(budget), *(['--routes', a.routes] if a.routes else [])]
    print(f'memory for one case: {budget >> 20} MB', flush=True)
    rows_path = os.path.join(out, 'kernel_cases.jsonl')
    recorded = ','.join(x for x in a.bytes.split(',') if int(x) <= RECORDED_UP_TO) or a.bytes.split(',')[0]
    calls = counted([os.path.join(counting, 'tune_routes'), 'calls', rows_path, '--bytes', recorded, *common[2:]], sites)
    desc = descriptors(); rows = [json.loads(l) for l in open(rows_path)]
    for r in rows: r['functions'] = calls.get(f"{r['route']}\t{r['case']}", {})
    json.dump(dict(schema='agree.kernel_calls/2', memory_budget=budget, cases=rows), open(os.path.join(out, 'kernel_calls.json'), 'w'))
    T = table(desc, sites, rows); json.dump(T, open(os.path.join(out, 'route_kernels.json'), 'w'), indent=1)
    seen = sum(bool(v['kernels']) for v in T['routes'].values())
    print(f"{len(rows)} cases ({sum(r['status'] != 'ok' for r in rows)} not ok); {len(T['routes'])} algorithms, {seen} with kernels, {len({k for v in T['routes'].values() for k in v['kernels']})} distinct kernels -> {out}/route_kernels.json")
    if a.time:
        import timing_core as tc
        timed, sets = os.path.join(out, 'timed.csv'), os.path.join(out, 'sets.csv')
        for path in (timed, sets):
            if os.path.exists(path): os.remove(path)
        subprocess.run([sys.executable, os.path.join(I.ROOT, 'scripts', 'toolchain.py'), 'run', '--', 'cmake', '--build', build, '--target', 'tune_routes'], cwd=I.ROOT, check=True, stdout=subprocess.DEVNULL)
        print(f'timing the same cases on cpu {tc.cpu(a.core)} -> {timed}', flush=True)
        sys.path.insert(0, os.path.join(KD, 'machine_sim', 'portable'))
        from pinning import pinned
        with pinned(a.core) as pin:          # SHIELD=1 needs the shield switched ON around the run, not only the `cset shield --exec` prefix
            subprocess.run([*pin.prefix, os.path.join(build, 'tune_routes'), 'sized', timed, *common, '--reps', str(a.reps)], check=True, env={**os.environ, **ONE_THREAD})
            # the same witnesses again, every algorithm that accepts one on the SAME operands, every repetition kept: what orders the algorithms (order_check.py)
            subprocess.run([*pin.prefix, os.path.join(build, 'tune_routes'), 'sized', sets, *common, '--reps', str(max(a.reps, SET_REPS if not a.quick else 5)), '--sets', '1', '--rep-rows', '1', '--widths', SET_WIDTHS, '--case-timeout', str(24 * max(a.reps, SET_REPS))], check=True, env={**os.environ, **ONE_THREAD})


if __name__ == '__main__': main()
