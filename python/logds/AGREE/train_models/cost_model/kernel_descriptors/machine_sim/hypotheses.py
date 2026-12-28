"""Why is the simulator off, and what has never been tested: the rule-out step of the model / probe lifecycle, one ledger per machine.

A HYPOTHESIS names one possible cause. Its evidence is one of
    replay    change exactly that in the simulated machine (or the program) and predict every case again: a real cause brings the cases that are off back within TOL without pushing the fine
              ones out. It tests the SIMULATOR's assumption against the measured times
    measured  a directed measurement on the real machine (the same kernel with its arrays on huge pages)
    none      nothing can test it yet: it stays HYPOTHETICAL and UNTESTED, listed with what would test it. Not tested is not ruled out
The LEDGER keeps, per machine, every hypothesis, its status and the history of its evidence. A later experiment may overturn a verdict ("reopened"): the ledger is carried from run to run.
Only cases whose prediction has stopped moving with the sample size (sampling.py) are evidence.

Used by converge.py (what ruled out is not adapted; what is supported is) and by scripts/hw_postmortem.py (the report)."""
import concurrent.futures, json, multiprocessing, os, time
from dataclasses import dataclass
from typing import Callable, Optional
from .instructions import floor_ns

TOL = 0.30                          # a case within this relative error is fine (the threshold converge.py calls unexplained)
MIN_OFF = 10                        # fewer off cases than this cannot rule a cause out (nor support it)
NO_VERDICT = ('cannot judge', 'not exercised', 'untested')     # these leave the ledger's status as it was: not tested is not ruled out


def _set(obj, **kw):
    for k, v in kw.items():
        if not hasattr(obj, k): raise AttributeError(f'{type(obj).__name__} has no {k}')      # a renamed knob must not become a silent no-op
        setattr(obj, k, v)


def _free_translation(hp, prog):
    hp.mem.mmu.translate = lambda va, f=hp.mem.mmu.translate: (f(va)[0], 0.0, 0.0)


def _overlap(hp, prog): _set(hp.mem.mshrs, max_entries=4 * hp.mem.mshrs.max_entries); _set(hp.core, rob_entries=4 * hp.core.rob_entries)


def _independent(hp, prog):
    from .probecalls import leaf_loops
    for l in leaf_loops(prog.root): l.dep_distance = 0


@dataclass(frozen=True)
class Hypothesis:
    key: str
    claim: str                      # what would have to be true
    change: Optional[Callable] = None               # replay: (platform, program) -> None
    knobs: tuple = ()               # converge.py's constants / structure keys that stand for this cause
    test_by: str = ''               # untested ones: what would test it


REPLAY = [
    Hypothesis('translation', 'address translation (TLB misses, page walks) is charged too much', _free_translation, ('pwc.starts_at', 'pwc.walk_holds_fill_buffer')),
    Hypothesis('walkers', 'the processor walks more page tables at once than the model says', lambda hp, p: _set(hp.mem.mmu.pwc, walkers=4), ('pwc.walkers',)),
    Hypothesis('walk overlap', 'a cache miss does not wait for its own page walk', lambda hp, p: _set(hp.mem.mmu.pwc, serialize_with_miss=False), ('pwc.serialize_with_miss',)),
    Hypothesis('huge pages', 'the arrays sit on 2 MiB pages', lambda hp, p: _set(hp.mem.mmu, thp_enabled=True)),
    Hypothesis('overlap', 'more misses are in flight at once (4x fill buffers and reorder window)', _overlap, ('mshr_entries', 'rob_entries', 'mshrs.hits_consume_entry', 'mshrs.allocate_before_walk')),
    Hypothesis('DRAM latency', 'a DRAM access is cheaper (half the latency)', lambda hp, p: _set(hp.mem.dram, base_latency_ns=0.5 * hp.mem.dram.base_latency_ns), ('dram_ns',)),
    Hypothesis('bandwidth', 'the memory channel is a false limit (4x bandwidth)', lambda hp, p: _set(hp.mem.dram, peak_bandwidth_gbps=4 * hp.mem.dram.peak_bandwidth_gbps), ('dram_bandwidth_gbps', 'dram.channel_queue')),
    Hypothesis('prefetch', 'the hardware prefetches further (16 lines, stores too)', lambda hp, p: _set(hp.mem.prefetcher, distance=16, trains_on_stores=True),
               ('prefetcher.distance', 'prefetcher.min_train', 'prefetcher.trains_on_stores', 'prefetcher.adjacent_line', 'prefetcher.stride_enabled', 'prefetcher.stream_enabled')),
    Hypothesis('gather', 'the probed gather cost is wrong (none charged)', lambda hp, p: _set(hp.core, gather_cycles=0.0)),
    Hypothesis('dependency', 'the addresses do not wait for earlier iterations', _independent),
    # the causes that would make the model FASTER than the machine
    Hypothesis('compute', 'arithmetic costs more than the port model says (half the units)', lambda hp, p: _set(hp.core, op_units={k: v / 2 for k, v in hp.core.op_units.items()}, fma_units=max(1, hp.core.fma_units // 2)),
               ('op_tp_ns_FMA', 'op_tp_ns_FP_ADD', 'op_tp_ns_SHUFFLE', 'op_tp_ns_VEC_ALU', 'op_lat_ns_FMA', 'op_lat_ns_FP_ADD')),
    Hypothesis('cache latency', 'L1 / L2 / LLC cost more under load (twice the latency)', lambda hp, p: [_set(l, latency_cycles=2 * l.latency_cycles) for l in hp.mem.levels], ('l1_ns', 'l2_ns', 'llc_ns')),
    Hypothesis('load ports', 'loads and stores pass fewer ports (half)', lambda hp, p: _set(hp.core, load_ports=hp.core.load_ports / 2, store_ports=hp.core.store_ports / 2), ('load_ports_per_cycle', 'store_ports_per_cycle')),
]

FRONT_END = Hypothesis('front end', 'loops that stay in cache are limited by issuing their instructions, which the kernel descriptions do not hold', test_by='counting the instructions of the compiled kernels (pair_hw.py does, with Valgrind)')

UNTESTED = [
    Hypothesis('miss counts beyond LLC', 'the simulated miss counts are right for arrays larger than the last-level cache', test_by='cache_check.py on cases beyond the last-level cache'),
    Hypothesis('counters of the real kernels', 'simulated misses and page-walk cycles are those of the processor', test_by='perf counters (cycles, L1/L2/LLC misses, dtlb_load_misses.walk_active) around the timed calls'),
    Hypothesis('walk hardware', 'page-walk cache, walkers and nested factor are as assumed (generic defaults, never probed)', test_by='a probe that varies the number of independent page walks'),
    Hypothesis('interference', 'the SMT sibling and other load do not change the timings', test_by='timing the same cases with the sibling off'),
    Hypothesis('call overhead', 'what runs outside the counted loops (dispatch, setup, the call) costs nothing', test_by='timing the kernels with zero iterations'),
]


def judge(T, base, variant):
    """one hypothesis against the measured times -> numbers and a verdict"""
    err = lambda p, i: abs(p[i] / T[i] - 1)
    n = range(len(T)); slow = [i for i in n if base[i] / T[i] - 1 > TOL]; fast = [i for i in n if 1 - base[i] / T[i] > TOL]; off = slow + fast; good = [i for i in n if i not in off]
    fixed = [i for i in off if err(variant, i) <= TOL]; broken = [i for i in good if err(variant, i) > TOL]
    if all(abs(variant[i] / base[i] - 1) < 0.02 for i in n): verdict = 'not exercised'      # the change moved no prediction: these cases do not depend on it
    elif len(off) < MIN_OFF: verdict = 'cannot judge'
    elif len(fixed) - len(broken) <= 0.1 * len(off): verdict = 'ruled out'
    elif len(fixed) >= 0.5 * len(off) and len(broken) <= 0.1 * max(1, len(good)): verdict = 'supported'
    else: verdict = 'explains a part'
    return dict(verdict=verdict, off=len(off), slow=len(slow), fast=len(fast), fixed_slow=sum(i in slow for i in fixed), fixed_fast=sum(i in fast for i in fixed), broken=len(broken), good=len(good), fixed=fixed)


def judge_translation(T, huge, base, free):
    """the directed measurement: what huge pages save on the real machine is (about) what page walks cost it; the simulator's cost is what disappears when translation is free. Judged on the
    cases where the simulator says translation matters (over 20% of the measured time) and which were also timed on huge pages"""
    use = [i for i in range(len(T)) if huge[i] and base[i] - free[i] > 0.2 * T[i]]
    over = [i for i in use if base[i] - free[i] > 2 * max(T[i] - huge[i], 0.0) + 0.1 * T[i]]
    verdict = 'untested' if not use else 'supported' if len(over) >= 0.5 * len(use) else 'ruled out' if len(over) <= 0.1 * len(use) else 'explains a part'
    return dict(verdict=verdict, off=len(use), fixed=over, broken=0, note=f'{len(over)} of {len(use)} cases: the simulator charges over twice what huge pages save on the machine')


# ---- replaying the cases ----------------------------------------------------------------------------------------------------------------------------------------------------------------
_G = {}                             # what the forked workers share


def _predict(job):
    i, key = job; g = _G; c = g['cases'][i]
    import pair_hw as P, build_machine as bm
    from .probecalls import simulate
    try:
        prog, env, _, _ = P.build(g['desc'], c['base'], c['args'], g['L'], g['rules']); prog.state, _ = P.declared_state(prog, g['C'])
        hp, _, _ = bm.platform_from_constants(g['constants'])
        if key: next(h for h in REPLAY if h.key == key).change(hp, prog)
        return i, key, simulate(prog, hp, env, 4, g['vb'], c['iters'], 1, steady=False, warm_share=0.5).ns
    except Exception:
        return i, key, None


def _size(job):
    i, cap, jobs = job; g = _G; c = g['cases'][i]
    import pair_hw as P, build_machine as bm
    from .sampling import Limits, stable
    prog = P.build(g['desc'], c['base'], c['args'], g['L'], g['rules'])[0]; prog.state, _ = P.declared_state(prog, g['C'])
    return i, stable(prog, lambda: bm.platform_from_constants(g['constants'])[0], {}, 4, g['vb'], 1, Limits.of(cap, jobs=jobs))[1]


def sample_sizes(cases, desc, constants, rules, cap, jobs=0):
    """c['iters'] = the sample each case's prediction needs (kept when the case already carries it); c['unstable'] = still moving, or needs more than `cap`: no evidence about the machine"""
    C = {k: v['value'] for k, v in json.load(open(constants))['constants'].items() if v['value'] is not None}; vb = int(C.get('vector_bytes', 32)); jobs = jobs or max(1, len(os.sched_getaffinity(0)))
    _G.update(cases=cases, desc=desc, constants=constants, rules=rules or {}, C=C, vb=vb, L=vb // 4)
    todo = [(i, cap, jobs) for i, c in enumerate(cases) if not c.get('sim')]
    if todo:
        with concurrent.futures.ProcessPoolExecutor(jobs, mp_context=multiprocessing.get_context('fork')) as pool:
            for i, s in pool.map(_size, todo): cases[i]['sim'] = s
    for c in cases: c['iters'] = c['sim']['iterations']; c['unstable'] = not c['sim']['converged'] or c['iters'] > cap


def evaluate(cases, desc, constants, rules, jobs=0, say=print, keys=None):
    """cases: [dict(kernel, base, args, iters, measured_ns, measured_huge_ns?)] whose sample is stable; counts in pair_hw already known or countable.
    -> {'cases': [...], 'ns': {'': base, key: variant}, 'verdicts': {key: judge(...)}}"""
    C = {k: v['value'] for k, v in json.load(open(constants))['constants'].items() if v['value'] is not None}; vb = int(C.get('vector_bytes', 32))
    import build_machine as bm
    hyps = [h for h in REPLAY if keys is None or h.key in keys]
    _G.update(cases=cases, desc=desc, constants=constants, rules=rules or {}, C=C, vb=vb, L=vb // 4)
    ns = {k: [None] * len(cases) for k in ['', *[h.key for h in hyps]]}; todo = [(i, k) for i in range(len(cases)) for k in ns]
    with concurrent.futures.ProcessPoolExecutor(jobs or max(1, len(os.sched_getaffinity(0))), mp_context=multiprocessing.get_context('fork')) as pool:
        for n, (i, key, v) in enumerate(pool.map(_predict, todo, chunksize=2)):
            ns[key][i] = v
            if n % 200 == 0: say(f'  hypotheses: {n}/{len(todo)} replays')
    ok = [i for i in range(len(cases)) if all(ns[k][i] is not None for k in ns)]
    if len(ok) < len(cases): say(f'  hypotheses: WARNING {len(cases) - len(ok)} of {len(cases)} cases could not be replayed and are not judged')
    cases = [cases[i] for i in ok]; ns = {k: [v[i] for i in ok] for k, v in ns.items()}; T = [c['measured_ns'] for c in cases]
    platform = bm.platform_from_constants(constants)[0]; floor = [floor_ns(c.get('instructions'), C, platform) for c in cases]
    raw = ns['']; ns = {k: [max(x, f) for x, f in zip(v, floor)] for k, v in ns.items()}      # every prediction stands on the floor the instructions set
    verdicts = {h.key: judge(T, ns[''], ns[h.key]) for h in hyps} if cases else {}
    if cases: verdicts[FRONT_END.key] = judge(T, raw, ns['']) if any(floor) else dict(verdict='untested', off=0, fixed=[], broken=0)
    if cases and 'translation' in ns: verdicts['translation on the machine'] = judge_translation(T, [c.get('measured_huge_ns') for c in cases], ns[''], ns['translation'])
    return dict(cases=cases, ns=ns, verdicts=verdicts)


# ---- the ledger ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------
def load(path, machine):
    """the ledger of THIS machine (a file of another machine is not read: evidence does not travel between computers)"""
    try: d = json.load(open(path))
    except (OSError, ValueError, TypeError): d = None
    if not d or d.get('machine') != machine: d = dict(schema='agree.hypotheses/1', machine=machine, hypotheses={})
    for h in REPLAY + UNTESTED + [FRONT_END] + [Hypothesis('translation on the machine', 'page walks cost the real machine much less than the simulator charges', test_by='timing the kernels on huge pages (pair_hw.py does)')]:
        d['hypotheses'].setdefault(h.key, dict(claim=h.claim, status='untested', test_by=h.test_by or 'replaying timed cases whose sample is stable', history=[]))
    return d


def record(ledger, result, context):
    """adds the evidence of one evaluation; the status is the latest verdict that could judge. A cause that was ruled out and is now supported is marked reopened"""
    when = time.strftime('%Y-%m-%dT%H:%M:%S')
    for key, v in result['verdicts'].items():
        e = ledger['hypotheses'][key]
        e['last'] = v['verdict']
        if v['verdict'] in NO_VERDICT: continue
        before = e['status']
        e['history'].append(dict(when=when, context=context, verdict=v['verdict'], off=v['off'], fixed=len(v['fixed']), broken=v['broken'], cases=len(result['cases'])))
        e['status'] = v['verdict']; e['reopened'] = before == 'ruled out' and v['verdict'] in ('supported', 'explains a part')
    return ledger


def save(path, ledger): json.dump(ledger, open(path, 'w'), indent=1)


def crossed_out(ledger):
    """constants and structure choices whose EVERY cause is ruled out on this machine: the adaptation leaves them alone"""
    state = {}
    for h in REPLAY:
        dead = ledger['hypotheses'].get(h.key, {}).get('status') == 'ruled out'
        for k in h.knobs: state[k] = state.get(k, True) and dead
    return {k for k, dead in state.items() if dead}


def supported(ledger):
    return {k for k, e in ledger['hypotheses'].items() if e['status'] in ('supported', 'explains a part')}
