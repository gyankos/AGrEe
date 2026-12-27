#!/usr/bin/env python3
"""Cross-validation of the simulated machine against THIS machine. For each access-pattern case the real time is measured by probes.cpp (one process, pinned) and the same pattern is replayed
through the simulator built from machine_constants.json (build_machine.py). Cases are labelled
   calibration  the pattern the constants were derived from (a consistency check of the calibration, not evidence),
   heldout      patterns NOT used to derive any constant (the cross-validation): parallelism, 4 KiB pages vs huge pages, TLB reach, set conflicts, runs under compute, strides, bandwidth.
usage: validate_machine.py [--constants machine_constants.json] [--out validation_report.json] [--core N] [--quick] [--set name=value ...]
Output: one row per case (real ns, simulated ns, signed error), a summary per family, and the JSON report to send back. A relative error is sim/real - 1 (positive: the simulator is slower)."""
import argparse, json, os, random, statistics, sys, tempfile, time
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.path.insert(0, os.path.dirname(os.path.dirname(HERE)))
import calibrate_machine as cal, build_machine as bm, core_sim as cs, array_sim as asim
from machine_sim.hw import GatherDescriptor, LoopIteration

CAP = 250000          # simulated accesses per case (a Python simulator): bigger resident spans are replayed with fresh random addresses


def g(addr, n=1, stride=64, elem=64): return GatherDescriptor(addr, [n], [stride], elem)


def sim_chase(path, ov, span, chains, thp, rng, cap):
    hp, P, _ = bm.platform_from_constants(path, thp_enabled=bool(thp == 1), **ov); lines = max(2, span // 64)
    mk = lambda order: [LoopIteration([g(o * 64)], 0.0, 3, chains) for o in order]
    if lines <= cap: order = list(range(lines)); rng.shuffle(order); return hp, hp.run_loop(mk(order), warm=True)
    return hp, hp.run_loop(mk([rng.randrange(lines) for _ in range(cap)]), warm=True, warmup=mk([rng.randrange(lines) for _ in range(cap)]))      # fresh addresses: steady-state caches, TLBs and page-table lines


def sim_crowd(path, ov, span, s, k, chains, thp, rng, cap):
    """chase mode 4: random lines of the span confined to k of the 2^s sets (set bits [6, 6 + s)), `chains` independent chains"""
    hp, P, _ = bm.platform_from_constants(path, thp_enabled=bool(thp == 1), **ov); sets = 1 << s; step = max(1, sets // max(1, k)); L = span // 64
    pick = lambda: (lambda l: l - (l % sets) % step)(rng.randrange(L))
    mk = lambda n: [LoopIteration([g(pick() * 64)], 0.0, 3, chains) for _ in range(n)]
    n = min(cap, max(2, L // step))
    return hp, hp.run_loop(mk(n), warm=True, warmup=mk(n))


def sim_stride_chase(path, ov, K, stride, rng):
    hp, P, _ = bm.platform_from_constants(path, **ov); order = list(range(K)); rng.shuffle(order); seq = order * max(1, 20000 // K)
    return hp, hp.run_loop([LoopIteration([g(o * stride)], 0.0, 3, 1) for o in seq], warm=True)


def sim_pages(path, ov, N, thp, rng):
    hp, P, _ = bm.platform_from_constants(path, thp_enabled=bool(thp == 1), **ov); ps = hp.mem.mmu.effective_page_size(); order = list(range(N)); rng.shuffle(order); seq = order * max(1, 20000 // N)
    return hp, hp.run_loop([LoopIteration([g(i * ps + ((i * 2654435761) % (ps // 64)) * 64)], 0.0, 3, 1) for i in seq], warm=True)


def sim_runwalk(path, ov, mode, span, run, stride, fma, thp, rng, llc):
    hp, P, _ = bm.platform_from_constants(path, thp_enabled=bool(thp == 1), **ov); vb = int(json.load(open(path))['constants'].get('vector_bytes', {}).get('value', 64)); run = max(vb, run // vb * vb); nv = run // vb; slots = max(span // run, 1); n = 8192
    def mk():
        its = []
        for i in range(n):
            if mode == 0: off = rng.randrange(slots) * run
            elif mode == 1: off = (i * stride) % (slots * run)
            elif mode == 3: off = rng.randrange(max(1, slots * run // stride)) * stride
            else: st = max(stride, vb); off = (i % max(span // st, 1)) * st
            its.append(LoopIteration([g(off, nv, vb, vb)], nv * fma * hp.core.fma_latency_cycles, nv * (1 + fma) + 2, 0, waiting_uops=nv * fma))      # the FMA chain waits in the scheduler
        return its
    its = mk()
    if mode not in (0, 3): return hp, hp.run_loop(its, warm=True)
    ps = hp.mem.mmu.effective_page_size(); pte_lines = span // ps * hp.mem.mmu.pwc.pte_bytes // 64          # leaf page-table footprint in lines
    warm = []
    for _ in range(max(1, -(-4 * pte_lines // n))): warm += mk()                                            # steady state: the real probe repeats 5 x 65536 runs, so its page-table lines sit in the caches
    return hp, hp.run_loop(its, warm=True, warmup=warm)


def sim_stream(path, ov, rng):
    hp, P, _ = bm.platform_from_constants(path, **ov); n = 60000
    return hp, hp.run_loop([LoopIteration([g(i * 64)], 0.0, 3, 0) for i in range(n)], warm=False)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--constants', default='machine_constants.json'); ap.add_argument('--out', default='validation_report.json'); ap.add_argument('--core', default=None, help="default: the core the constants were calibrated on; 'auto' re-selects with bench_cores"); ap.add_argument('--shield', action='store_true', default=None); ap.add_argument('--governor', action='store_true', default=None)
    ap.add_argument('--quick', action='store_true'); ap.add_argument('--reps', type=int, default=3); ap.add_argument('--set', action='append', default=[]); ap.add_argument('--replay', default=None, help='earlier validation_report.json: re-score the simulator against its real times, no probes run'); ap.add_argument('--build', default=None, help='CMake build directory (default: the one the constants were calibrated with, else $LOGDS_BUILD / /tmp/cfg_new)'); a = ap.parse_args()
    ov = {k: bm.coerce(v) for k, v in (x.split('=') for x in a.set)}
    K = json.load(open(a.constants))
    if a.replay: return body(a, ov, K, None, json.load(open(a.replay)))     # simulator only: the real times come from an earlier report of the same machine
    core_arg = a.core if a.core is not None else K['meta'].get('core', 0)
    sys.path.insert(0, HERE); from pinning import pinned, tc
    if a.core is None and str(core_arg) != 'auto' and tc.bench_cores().wait_usable([int(core_arg)]):
        print(f'WARNING: cpu {core_arg}, where the constants were calibrated, cannot be used now: choosing another'); core_arg = 'auto'
        os.environ.pop('LOGDS_TIMING_CPU', None)
    with pinned(core_arg, a.shield, a.governor) as pin: body(a, ov, K, pin)


def cal_core_ops(C):
    """(probe name, class) of every execution-port class the calibration measured"""
    return [(n, c) for n, c in (*__import__('core_calibration').VEC, *__import__('core_calibration').SCALAR) if f'op_tp_ns_{c}' in C]


def body(a, ov, K, pin, replay=None):
    C = {k: v['value'] for k, v in K['constants'].items()}; T = K['tables']; core = pin.core if pin else K['meta'].get('core')
    if replay is None:
        if core != K['meta'].get('core'): print(f"WARNING: constants were calibrated on core {K['meta'].get('core')}, validating on core {core}")
        for w in cal.environment(core)['warnings']: print('WARNING:', w)
        calibrated = K['meta'].get('compiler', {}); exe, comp = cal.probe_binary(cal.build_dir(a.build or calibrated.get('build'))); M = cal.Machine(exe, comp, core, pin.prefix)
    else: M = None; seen = {(r['family'], r['label']): r for r in replay['rows']}
    if replay is None and calibrated.get('buildinfo') and calibrated['buildinfo'] != comp.get('buildinfo'): print(f"WARNING: constants calibrated with {calibrated['buildinfo']}, validating with {comp.get('buildinfo')}: compare like with like")
    rng = random.Random(11); cap = 60000 if a.quick else CAP
    l1, l2, llc = C['l1_size_bytes'], C['l2_size_bytes'], C['llc_size_bytes']; line = C['line']; thp_ok = '[never]' not in T.get('thp_mode', ''); H = 1 if thp_ok else 0
    far = int(min(16 * llc, 1 << 29)); dtlb, stlb = C.get('dtlb_l1_entries', 64), C.get('dtlb_l2_entries', 1024); ways = C.get('l1_assoc', 8); maxn = int(l2 // 128); cases = []
    def add(family, role, label, real_args, sim_fn): cases.append((family, role, label, real_args, sim_fn))
    spans = [l1 // 2, 4 * l1, l2 // 2, 4 * l2, llc // 2, 4 * llc, far]
    for s in (spans[:3] + spans[3:] if not a.quick else [spans[0], spans[2], spans[4], spans[6]]):
        if s // line <= cap or s >= 2 * llc: add('latency ladder (huge pages)', 'calibration', f'span {s >> 10} KiB', ('chase', 0, s, 0, 1, H), lambda s=s: sim_chase(a.constants, ov, s, 1, H, rng, cap))
    for s in ([4 * l2, llc // 2, 4 * llc, far] if not a.quick else [4 * l2, far]):
        if s // line <= cap or s >= 2 * llc: add('4 KiB pages vs huge', 'heldout', f'span {s >> 10} KiB, 4 KiB pages', ('chase', 0, s, 0, 1, 0), lambda s=s: sim_chase(a.constants, ov, s, 1, 0, rng, cap))
    for ch in ((2, 4, 8, 16, 32, 48) if not a.quick else (4, 16)):   # 32 and 48: the calibration sweep was still improving at 48 (MSHR / effective MLP limit)
        for s in ([4 * l2, far] if not a.quick else [far]):
            add('parallel chains', 'heldout', f'{ch} chains, span {s >> 10} KiB', ('chase', 0, s, 0, ch, 0), lambda s=s, ch=ch: sim_chase(a.constants, ov, s, ch, 0, rng, cap))
    for n in sorted({max(4, dtlb // 2), dtlb * 4, max(8, stlb // 2), stlb * 2, stlb * 8}):
        if n <= maxn: add('TLB reach', 'calibration' if n in (dtlb * 4, stlb * 2) else 'heldout', f'{n} pages', ('chase', 2, n, 0, 1, 0), lambda n=n: sim_pages(a.constants, ov, n, 0, rng))
    for K_, st in ((max(2, ways // 2), 4096), (ways + 1, 4096), (2 * ways, 4096), (2 * ways, 65536), (2 * ways, 1 << 20)):
        add('set conflicts', 'heldout', f'{K_} lines at stride {st}', ('chase', 1, K_, st, 1, 0), lambda K_=K_, st=st: sim_stride_chase(a.constants, ov, K_, st, rng))
    for s in ([l2 // 2, far] if not a.quick else [far]):
        for run in (64, 256):
            for f in (1, 4, 16): add('runs under compute', 'heldout', f'span {s >> 10} KiB run {run} fma {f}', ('runwalk', 0, s, run, 0, f, 2), lambda s=s, run=run, f=f: sim_runwalk(a.constants, ov, 0, s, run, 0, f, 2, rng, llc))
    for st in ((256, 4096, 65536) if not a.quick else (4096,)):
        for run in (64, 256): add('strided runs', 'heldout', f'stride {st} run {run}', ('runwalk', 1, far, run, st, 1, 2), lambda st=st, run=run: sim_runwalk(a.constants, ov, 1, far, run, st, 1, 2, rng, llc))
    # Discriminators for the strided-run error. Two families of hypotheses, each with its own rows, to be read side by side:
    #  (a) generic: order vs cache-set concentration ('strided starts, random order' below; the DRAM probe of the calibration for banks);
    #  (b) prefetcher-specific, from Intel's documented triggers (Optimization Reference Manual: IP-stride up to 2 KiB strides; streamer only on ascending/descending
    #      sequences inside one 4 KiB page; spatial prefetcher completes the 128-byte pair line). Other vendors' prefetchers differ, so read (b) per vendor:
    #      'pair line': 128-byte runs on the same starts; if the pair line is already being fetched, run 128 costs about what run 64 costs;
    #      'stride 256, random order': the one stride where the streamer can act; random order removes the sequence it needs.
    if not a.quick:
        for mode, st, lab in ((0, 0, 'random starts'), (1, 4096, 'stride 4096'), (1, 65536, 'stride 65536'), (3, 4096, 'stride 4096, random order'), (3, 65536, 'stride 65536, random order')):
            for run in (64, 128):
                add('pair line (run 128 vs 64)', 'heldout', f'{lab} run {run}', ('runwalk', mode, far, run, st, 1, 0), lambda mode=mode, st=st, run=run: sim_runwalk(a.constants, ov, mode, far, run, st, 1, 0, rng, llc))
        add('strided starts, random order', 'heldout', 'stride 256 run 64', ('runwalk', 3, far, 64, 256, 1, 0), lambda: sim_runwalk(a.constants, ov, 3, far, 64, 256, 1, 0, rng, llc))
    for st in ((4096, 65536) if not a.quick else ()):    # discriminator: the strided starts in RANDOM order keep the cache-set concentration of a power-of-two stride but lose the
        for thp in ((0, 1) if thp_ok else (0,)):       # sequential order (prefetchers, DRAM row / bank locality of the misses in flight). Slow like mode 1: sets; fast like random: order
            add('strided starts, random order', 'heldout', f'stride {st} run 64' + (', THP' if thp else ''), ('runwalk', 3, far, 64, st, 1, thp), lambda st=st, thp=thp: sim_runwalk(a.constants, ov, 3, far, 64, st, 1, thp, rng, llc))
    if thp_ok:      # discriminator: with huge pages the walks vanish; if real strided runs stay at the 4 KiB-page cost the limit is the fill/DRAM side, if they drop it is the walker side
        for st in ((4096, 65536) if not a.quick else ()):
            for run in (64, 256): add('strided runs, huge pages', 'heldout', f'stride {st} run {run}, THP', ('runwalk', 1, far, run, st, 1, 1), lambda st=st, run=run: sim_runwalk(a.constants, ov, 1, far, run, st, 1, 1, rng, llc))
    add('streaming read', 'calibration', f'span {far >> 20} MiB', ('bw', far, 2), lambda: sim_stream(a.constants, ov, rng))
    # core side, store path, software prefetch (probes.cpp op / iop / ports / branch / stream / sbuf / swpf / fault): the same loops through the simulator; the rule flags were chosen from the
    # calibration tables by core_calibration.py, the rows with other loop shapes (more filler between the loads, other distances) are held out
    for name, cls in cal_core_ops(C):
        add('execution ports (throughput)', 'calibration', f'{name} tp', ('iop' if name in ('idiv', 'bit', 'exp') else 'op', name, 'tp'), lambda name=name: cs.sim_ops(a.constants, ov, name, True))
        add('execution ports (dependent chain)', 'heldout', f'{name} lat', ('iop' if name in ('idiv', 'bit', 'exp') else 'op', name, 'lat'), lambda name=name: cs.sim_ops(a.constants, ov, name, False))
    if 'mispredict_penalty_ns' in C:
        for srt in (0, 1): add('branch misprediction', 'calibration', 'sorted bits' if srt else 'random bits', ('branch', 'sorted' if srt else 'random'), lambda srt=srt: cs.sim_branch(a.constants, ov, bool(srt)))
    if 'minor_fault_ns' in C: add('first touch', 'calibration', '4 KiB pages', ('fault', 64), lambda: cs.sim_fault(a.constants, ov))
    if T.get('stream') and not a.quick:
        for k, lab in ((1, 'store (read for ownership)'), (2, 'non-temporal store'), (3, 'read-modify-write')): add('store streams', 'calibration', lab, ('stream', k, T['stream_span'], 1), lambda k=k: cs.sim_stream(a.constants, ov, k))
    for d, nops in ((8, 384), (16, 384), (16, 512), (32, 512)) if not a.quick else ((16, 384),):
        add('software prefetch', 'heldout', f'distance {d}, {nops} NOPs', ('swpf', d, 3, nops, 1 << 28), lambda d=d, nops=nops: cs.sim_swpf(a.constants, ov, d, nops, 1 << 28, rng))
    add('software prefetch', 'heldout', 'no prefetch, 384 NOPs', ('swpf', 0, 3, 384, 1 << 28), lambda: cs.sim_swpf(a.constants, ov, 0, 384, 1 << 28, rng))
    # for-loop kernels over float arrays (probes.cpp `arrays`), the same probe-call programs through the simulator and through the pricer (measured tables only): working sets of 1/4 of each cache
    # level and 4 x LLC (the loops stream from DRAM), the column sum (strided inner loop), and a scale into FRESH memory (the first touch of a large batch: minor faults, 4 KiB pages)
    wsets = ('l1', 'l2', 'llc', 'dram') if not a.quick else ('l2', 'dram'); scale = 1024            # reported as ns per 1024 elements
    for kern in (0, 1, 2, 3, 4):
        for w, n in zip(wsets, asim.sizes(kern, C, wsets)):
            lab = f'{asim.KERNELS[kern]} n={n}' + (f' ({w})')
            for fam, fn_ in (('array loops (simulator)', lambda kern=kern, n=n: (lambda hp, c: (hp, c * scale))(*asim.sim_arrays(a.constants, ov, kern, n, False, cap))), ('array loops (pricer)', lambda kern=kern, n=n: (lambda hp, c: (hp, c * scale))(*asim.price_arrays(a.constants, kern, n, False)))):
                add(fam, 'heldout', lab, ('arrays', kern, n, 0, 5), fn_)
    for n in ((65536, 4194304, 33554432) if not a.quick else (4194304,)):
        for fam, fn_ in (('fresh output (simulator)', lambda n=n: (lambda hp, c: (hp, c * scale))(*asim.sim_arrays(a.constants, ov, 4, n, True, cap))), ('fresh output (pricer)', lambda n=n: (lambda hp, c: (hp, c * scale))(*asim.price_arrays(a.constants, 4, n, True)))):
            add(fam, 'heldout', f'scale into fresh memory n={n}', ('arrays', 4, n, 1, 5), fn_)
    rows = []; t0 = time.time()
    for family, role, label, args, fn in cases:
        if replay is not None:
            r0 = seen.get((family, label))
            if r0 is None: print(f'  skip {family} {label}: not in the replayed report'); continue
            real, spread = r0['real_ns'], r0.get('real_spread', 0)
        else:
            vals = sorted(v for v in (M.run(*args) for _ in range(a.reps)) if v)
            while vals and vals[-1] / vals[0] - 1 > 0.25 and len(vals) < max(9, a.reps):        # noisy: more repetitions (one process each), the median of all of them
                v = M.run(*args); vals = sorted(vals + [v]) if v else vals
                if not v: break
            if args[0] == 'arrays': vals = [v * scale for v in vals]
            real = vals[len(vals) // 2] if vals else None; spread = vals[-1] / vals[0] - 1 if vals else 0; nrep = len(vals)
            if real is None or real <= 0: print(f'  skip {family} {label}: probe unavailable'); continue
            if args[0] in ('bw', 'stream'): real = line / (real)              # GB/s -> ns per line
        hp, cyc = fn(); sim = hp.cycles_to_ns(cyc)
        if args[0] == 'chase' and args[1] == 0: pass
        rows.append(dict(family=family, role=role, label=label, real_ns=real, sim_ns=sim, err=sim / real - 1, real_spread=spread, reps=nrep if replay is None else r0.get('reps'))); print(f'{family:30s} {role:11s} {label:40s} real {real:9.2f}  sim {sim:9.2f}  {100 * (sim / real - 1):+7.1f}%  noise {100 * spread:4.0f}%{"  NOISY" if spread > 0.25 else ""}   ({time.time() - t0:.0f}s)', flush=True)
    print('\nsummary (median |error| / max |error|, signed median):')
    for role in ('calibration', 'heldout'):
        for fam in sorted({r['family'] for r in rows if r['role'] == role}):
            e = [r['err'] for r in rows if r['family'] == fam and r['role'] == role]; print(f'  {role:11s} {fam:30s} n={len(e):2d}  {100 * statistics.median(map(abs, e)):6.1f}% / {100 * max(map(abs, e)):6.1f}%   signed {100 * statistics.median(e):+6.1f}%')
    for role in ('calibration', 'heldout'):
        e = [abs(r['err']) for r in rows if r['role'] == role]
        if e: print(f'  ALL {role:11s} n={len(e)} median {100 * statistics.median(e):.1f}%  90th {100 * sorted(e)[int(0.9 * (len(e) - 1))]:.1f}%')
    json.dump(dict(meta=K['meta'], validated_on=(dict(replay_of=a.replay, **replay.get('validated_on', {})) if replay is not None else dict(compiler=M.compiler, **cal.environment(core), selected_by=pin.how, shielded=pin.shielded, governor_set=pin.governor)), overrides=ov, rows=rows), open(a.out, 'w'), indent=1); print('wrote', a.out)


if __name__ == '__main__': main()
