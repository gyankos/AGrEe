"""From a counted run of a probe case to the simulated program: which functions ran, how often each loop iterated, how often each branch was taken, and in which ORDER the loops nest.
Nothing here names a kernel: the counts come from the counting build (probegen/instrument.py), the structure from the sources."""
import collections, os, sys
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, 'probegen'))
import instrument as I
import record as R
from features import evaluate
from machine_sim.hw import PROBE_PROTOCOL

_built = {}


def counting_build(build_dir):
    if build_dir not in _built: _built[build_dir] = I.build(build_dir)
    return _built[build_dir]


def run(build_dir, base, args):
    """the case, run once in the counting probe -> dict(functions={key: per-kernel-call counts}, arrays={name: bytes}, sites of those functions)"""
    out, sites = counting_build(build_dir)
    cmd = [os.path.join(out, 'probe_kernel_cost'), base, *map(str, args)] + (['x'] if base == 'outer' else [])
    raw, r = R.run_counted(cmd, ctx='probe', env=PROBE_PROTOCOL.env, capture_output=True, text=True)
    try: functions = I.read(raw, sites).get('probe', {})
    finally: os.remove(raw)
    arrays = {l.split()[1]: int(l.split()[2]) for l in r.stderr.splitlines() if l.startswith('array ')}
    return normalise(dict(functions=functions, arrays=arrays), sites)


def normalise(counted, sites):
    """counts of the whole program run (warm-up and every trial) -> per call of the kernel; the branch arms are renamed from counter numbers to what they are"""
    fs = counted['functions']; graph = R.call_graph(_descriptors(), sites)
    called = {g for f in fs for g, _, _ in graph[f]}
    calls = max((v['calls'] for k, v in fs.items() if k not in called), default=1) or 1
    for key, f in fs.items():
        f['calls'] /= calls; f['loops'] = {int(k): v / calls for k, v in f['loops'].items()}
        arms = []
        for sid, hits in f['arms'].items():
            s = sites[int(sid)]; region = sites[s['region']]
            total = f['loops'].get(region.get('loop'), 0) if region['kind'] == 'loop' else f['calls'] if region['kind'] == 'fn' else f['arms_raw'].get(s['region'], 0) / calls if 'arms_raw' in f else 0
            if region['kind'] in ('then', 'else'): total = fs[key]['arms'].get(s['region'], 0) / calls
            arms.append(dict(loop=s['loop'], cond=s['cond'], arm=s['kind'], hits=hits / calls, of=total))
        f['branches'] = arms
    for f in fs.values(): f.pop('arms', None)
    counted['fixed'] = [[s['fn'], s['loop']] for s in sites if s['kind'] == 'loop' and s.get('fixed') and s['fn'] in fs]
    # call sites of the functions that ran: who calls whom, from which loop
    counted['calls'] = [[f, g, at] for f in fs for g, at, _ in graph[f] if g in fs]
    counted['arguments'] = {f"{f}>{g}": {p['name']: R.base_name(a) for p, a in zip(_descriptors()[g]['params'], args) if p['pointer'] and R.base_name(a)} for f in fs for g, _, args in graph[f] if g in fs}
    return counted


_desc = {}


def _descriptors():
    if not _desc: _desc.update(R.descriptors())
    return _desc


def environment(d, f, L):
    """values for the symbols of this function's strides: its scalar arguments (mean over its calls), then the locals that follow from them"""
    env = dict(f['args'], L=L)
    for _ in range(3):
        for name, text in (d.get('locals') or {}).items():
            if name in env: continue
            try: env[name] = float(evaluate(str(text), env))
            except Exception: pass
    return env


def aliases(d, fn, counted):
    """array names inside `fn` -> the names of the probe's arrays: pointer parameters through the call sites that reach it, local pointer aliases through their definition"""
    out = {}
    for caller, g, _ in counted['calls']:
        if g != fn: continue
        up = aliases(_descriptors()[caller], caller, counted)
        for p, a in counted['arguments'].get(f'{caller}>{g}', {}).items(): out[p] = up.get(a, a)
    for name, text in (d.get('locals') or {}).items():
        base = R.base_name(str(text))
        if base and base != name and (base in out or base in counted['arrays']): out.setdefault(name, out.get(base, base))
    return out


def order_tree(counted, leaf_of):
    """the C++ nest as (times per execution of the parent, leaf index of the loop's own work or None, children): loops in their parents, callees at the loop that calls them"""
    fs = counted['functions']; callers = collections.defaultdict(list)
    for f, g, at in counted['calls']: callers[g].append((f, at))

    def iterations(f, loop): return fs[f]['calls'] if loop is None else fs[f]['loops'].get(loop, 0.0)

    def function(f, entries, per, seen):
        """one node for function f, entered `per` times per parent execution, `entries` times in all from this site"""
        d = _descriptors()[f]; share = entries / fs[f]['calls'] if fs[f]['calls'] else 0.0

        def block(loop, parent_total):
            kids = []
            for l in d['loops']:
                if l.get('parent') != loop: continue
                if [f, l['id']] in counted['fixed'] and loop is not None:      # unrolled into its parent: what is below it runs under the parent
                    kids.extend(block(l['id'], parent_total)); continue
                total = fs[f]['loops'].get(l['id'], 0.0) * share
                if total > 0 and parent_total > 0: kids.append((total / parent_total, leaf_of.get((f, l['id'])), block(l['id'], total)))
            for caller, g, at in counted['calls']:
                if caller != f or at != loop or g in seen: continue
                weight = sum(iterations(c, a) for c, a in callers[g]) or 1.0
                total = fs[g]['calls'] * iterations(f, loop) / weight * share
                if total > 0 and parent_total > 0: kids.append(function(g, total, total / parent_total, seen | {g}))
            return kids
        return (per, None, block(None, entries))
    called = {g for _, g, _ in counted['calls']}
    return (1.0, None, [function(f, v['calls'], v['calls'], {f}) for f, v in fs.items() if f not in called])
