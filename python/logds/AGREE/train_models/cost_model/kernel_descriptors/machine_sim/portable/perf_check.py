"""Hardware-counter check of the strided-run anomaly (4 KiB pages, 4096-byte stride: 17-19 ns vs 9 ns random runs and 10 ns on huge pages).

Two questions, from the counters of the probe's TIMED LOOP only (the probe enables perf around it through perf's control FIFOs; allocation and first touch
are not counted):
  1. Line-fill-buffer exhaustion: does l1d_pend_miss.fb_full (cycles with the L1 fill buffers full) jump only for (4 KiB, stride 4096)?
  2. Page-walker stalls: does the average walk duration (dtlb_load_misses.walk_pending / walk_completed) grow for (4 KiB, stride 4096) compared with
     (4 KiB, random starts)? Then the walker is waiting on fill buffers / L2 / set-0 contention.

Rows (runwalk, 64-byte runs, 1 FMA, the validation's DRAM span):
  A  random starts, 4 KiB pages        B  stride 4096 in order, 4 KiB pages     C  stride 4096 random order, 4 KiB pages
  D  stride 4096 random order, huge    E  random starts, huge pages

Needs Linux perf with the core PMU (bare metal, or a VM with PMU passthrough) and perf_event_paranoid <= 2 (user-mode counting), else it retries through sudo.
Event names differ by generation: each is checked first, missing ones are reported and left out. Nothing on the machine is changed.

    python -I perf_check.py --constants machine_constants.json [--build DIR] [--core N] [--shield] [--reps 3] [--out perf_counters.json] [--span ...] [--apply]

--apply (run_all.sh, after the calibration, with --span calibration: a span no validation row uses, so the validation stays held out) turns two counters into
candidate machine parameters, each kept only if it beats the current value on CALIBRATION data (the current value is the fallback):
  pwc_walkers       <- walks in flight (dtlb_load_misses.walk_pending / walk_active, 4 KiB rows), rounded up; scored on the 4 KiB-page chain sweeps
  l1_fills_per_set  <- average L1 fill-buffer occupancy with every line in ONE L1 set (row D: stride 4096, huge pages, no walks); scored on the 4 KiB-page
                       spacing curve and the L1 set-crowding rows
and records the counters and verdicts in tables.perf. If perf or the events are unavailable nothing is changed.
"""
import argparse, json, os, shutil, statistics, subprocess, sys, tempfile
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import calibrate_machine as cal

EVENTS = ['cycles', 'instructions', 'l1d_pend_miss.fb_full', 'l1d_pend_miss.pending', 'l1d_pend_miss.pending_cycles', 'l1d_pend_miss.l2_stall',
          'dtlb_load_misses.walk_active', 'dtlb_load_misses.walk_completed', 'dtlb_load_misses.walk_pending', 'dtlb_load_misses.stlb_hit',
          'longest_lat_cache.miss', 'mem_load_retired.l3_miss']
# groups, one process each: 9 events at once exceed the programmable counters, perf multiplexes and the short timed loop left walk_pending <not counted>
GROUPS = [['cycles', 'instructions', 'l1d_pend_miss.fb_full', 'l1d_pend_miss.pending', 'l1d_pend_miss.pending_cycles', 'l1d_pend_miss.l2_stall'],
          ['cycles', 'dtlb_load_misses.walk_active', 'dtlb_load_misses.walk_completed', 'dtlb_load_misses.walk_pending', 'dtlb_load_misses.stlb_hit'],
          # where the slow walks fetch from: all LLC misses vs demand-load LLC misses; the excess per access is page-walker (or prefetch) traffic to DRAM
          ['cycles', 'longest_lat_cache.miss', 'mem_load_retired.l3_miss']]
TRIALS, NRUNS = 5, 1 << 16                                                     # the probe's timed loop: 5 trials x 65536 runs, one 64-byte line each


def resolve(prefix, names):
    """the spelling of each event this perf/CPU accepts (user-mode counting), or None"""
    out = {}
    for n in names:
        out[n] = None
        for cand in (f'{n}:u', f'cpu_core/{n}/u', n):
            r = subprocess.run(prefix + ['perf', 'stat', '-x,', '-e', cand, '--', 'true'], capture_output=True, text=True)
            if r.returncode == 0 and 'not supported' not in r.stderr and 'syntax error' not in r.stderr and 'Cannot' not in r.stderr: out[n] = cand; break
    return out


def measure(prefix, exe, core, args, evs):
    d = tempfile.mkdtemp(prefix='perfchk'); ctl, ack, outf = (os.path.join(d, x) for x in ('ctl', 'ack', 'out.csv'))
    os.mkfifo(ctl); os.mkfifo(ack)
    env = dict(os.environ, LOGDS_PROBE_CPU=str(core), LOGDS_PERF_CTL=ctl, LOGDS_PERF_ACK=ack)
    cmd = prefix + ['env', f'LOGDS_PROBE_CPU={core}', f'LOGDS_PERF_CTL={ctl}', f'LOGDS_PERF_ACK={ack}',
                    'perf', 'stat', '-x,', '-o', outf, '-D', '-1', '--control', f'fifo:{ctl},{ack}', '-e', ','.join(evs.values()), '--', exe, *map(str, args)]
    r = subprocess.run(cmd, capture_output=True, text=True, env=env, timeout=900)
    vals = {}; norm = lambda s: s.replace('cpu_core/', '').replace('/u', '').replace(':u', '').strip('/')
    byname = {norm(s): n for n, s in evs.items()}
    if os.path.exists(outf):
        for line in open(outf):
            f = line.strip().split(',')
            if len(f) < 3 or line.startswith('#'): continue
            n = byname.get(norm(f[2]))                                                # exact name: l1d_pend_miss.pending is not l1d_pend_miss.pending_cycles
            if n is None: continue
            try: vals[n] = float(f[0])
            except ValueError: vals[n] = None                                         # <not counted> / <not supported>
    ns = None
    for line in r.stdout.splitlines():
        if line.startswith('runwalk,'): ns = float(line.split(',')[1])
    shutil.rmtree(d, ignore_errors=True)
    return ns, vals, r.returncode, r.stderr.strip()[-300:]


def derive(v):
    """ratios from one group's counts; a counter that was not counted (None) gives None, never 0"""
    N = TRIALS * NRUNS
    def q(a, b):
        x, y = (v.get(a) if isinstance(a, str) else a), (v.get(b) if isinstance(b, str) else b)
        return x / y if x is not None and y else None
    return dict(fb_full_frac=q('l1d_pend_miss.fb_full', 'cycles'), fb_full_cycles_per_access=q('l1d_pend_miss.fb_full', N),
                lfb_occupancy=q('l1d_pend_miss.pending', 'l1d_pend_miss.pending_cycles'), l2_stall_frac=q('l1d_pend_miss.l2_stall', 'cycles'),
                walks_per_access=q('dtlb_load_misses.walk_completed', N), walk_cycles_per_walk=q('dtlb_load_misses.walk_pending', 'dtlb_load_misses.walk_completed'),
                walks_in_flight=q('dtlb_load_misses.walk_pending', 'dtlb_load_misses.walk_active'), walk_active_frac=q('dtlb_load_misses.walk_active', 'cycles'),
                cycles_per_access=q('cycles', N), llc_miss_per_access=q('longest_lat_cache.miss', N), demand_llc_miss_per_access=q('mem_load_retired.l3_miss', N),
                other_llc_miss_per_access=(None if v.get('longest_lat_cache.miss') is None or v.get('mem_load_retired.l3_miss') is None else (v['longest_lat_cache.miss'] - v['mem_load_retired.l3_miss']) / N))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--constants', default='machine_constants.json'); ap.add_argument('--build', default=None); ap.add_argument('--core', default=None)
    ap.add_argument('--shield', action='store_true', default=None); ap.add_argument('--reps', type=int, default=3); ap.add_argument('--out', default='perf_counters.json')
    ap.add_argument('--apply', action='store_true', help='use the counters as candidate parameters in machine_constants.json (see the module doc)'); ap.add_argument('--governor', action='store_true', default=None)
    ap.add_argument('--span', default='both', help="'validation' (16 x LLC, at most 512 MiB: where the strided rows are slow), 'calibration' (far_span), or 'both'"); a = ap.parse_args()
    if not shutil.which('perf'): print('perf not found (linux-tools / linux-perf package): nothing measured, the machine keeps its calibrated values'); return
    K = json.load(open(a.constants)); T = K['tables']; C = {k: v['value'] for k, v in K['constants'].items()}
    vspan = int(min(16 * C['llc_size_bytes'], 1 << 29)); cspan = T.get('far_span') or vspan    # the validation's span is the one where (4 KiB, 4096) costs 17-19 ns
    spans = {'validation': [vspan], 'calibration': [cspan], 'both': sorted({vspan, cspan}, reverse=True)}[a.span]
    exe, comp = cal.probe_binary(cal.build_dir(a.build or K['meta'].get('compiler', {}).get('build')))
    from pinning import pinned
    base = [('A random starts, 4 KiB', (0, 64, 0, 1, 0)), ('B stride 4096 in order, 4 KiB', (1, 64, 4096, 1, 0)),
            ('C stride 4096 random order, 4 KiB', (3, 64, 4096, 1, 0)), ('D stride 4096 random order, huge', (3, 64, 4096, 1, 1)),
            ('E random starts, huge', (0, 64, 0, 1, 1))]
    rows = [(f'{n} @{sp >> 20} MiB', (m, sp, *r)) for sp in spans for n, (m, *r) in base]
    with pinned(a.core if a.core is not None else K['meta'].get('core', 0), a.shield, a.governor) as pin:
        prefix = list(pin.prefix or ['taskset', '-c', str(pin.core)]); evs = resolve(prefix, EVENTS)
        if not any(evs[e] for e in EVENTS[2:]):                                   # nothing beyond the generic ones as a user: try as root (inside the pinned prefix)
            rp = cal.root_prefix(pin.prefix, pin.core); ev2 = resolve(rp, EVENTS)
            if sum(1 for x in ev2.values() if x) > sum(1 for x in evs.values() if x): prefix, evs = rp, ev2
        missing = [e for e, s in evs.items() if not s]; evs = {e: s for e, s in evs.items() if s}
        print(f'core {pin.core}; events: {", ".join(evs)}' + (f'; NOT available here: {", ".join(missing)}' if missing else ''))
        if not any(e in evs for e in ('l1d_pend_miss.fb_full', 'dtlb_load_misses.walk_pending')): print('neither fill-buffer nor walk events are available on this CPU / perf: nothing to decide, the machine keeps its calibrated values'); return
        res = {}
        for name, args in rows:
            runs = []
            for _ in range(a.reps):
                merged, nss = {}, []
                for grp in GROUPS:
                    sub = {e: evs[e] for e in grp if e in evs}
                    if len(sub) <= 1: continue
                    ns, vals, rc, err = measure(prefix, exe, pin.core, ['runwalk', *args], sub)
                    if ns is None or not vals: print(f'  {name}: perf run failed (exit {rc}): {err}'); continue
                    nss.append(ns); g = derive(vals)
                    for k, x in g.items():
                        if x is not None and merged.get(k) is None: merged[k] = x                    # each ratio from the group that holds both of its counters
                    merged.setdefault('_raw', []).append(vals)
                if nss: runs.append((statistics.median(nss), {k: x for k, x in merged.items() if k != '_raw'}, merged.get('_raw')))
            if not runs: continue
            med = lambda xs: statistics.median(xs) if xs else None
            keys = {k for r in runs for k in r[1]}
            d = {k: med([r[1][k] for r in runs if r[1].get(k) is not None]) for k in keys}
            res[name] = dict(ns=med([r[0] for r in runs]), **d, raw=[r[2] for r in runs])
            f = lambda x, p=2: '-' if x is None else f'{x:.{p}f}'
            print(f"  {name:36s} {f(res[name]['ns'])} ns | FB full {f(d.get('fb_full_frac'), 3)} of cycles, {f(d.get('fb_full_cycles_per_access'), 1)} cyc/access | "
                  f"LFB occupancy {f(d.get('lfb_occupancy'))} | walks/access {f(d.get('walks_per_access'), 3)}, {f(d.get('walk_cycles_per_walk'), 1)} cyc/walk, "
                  f"{f(d.get('walks_in_flight'))} in flight | L2 stall {f(d.get('l2_stall_frac'), 3)} | LLC misses/access {f(d.get('llc_miss_per_access'))} (demand {f(d.get('demand_llc_miss_per_access'))}, other {f(d.get('other_llc_miss_per_access'))})", flush=True)
    # verdicts (thresholds are stated, not tuned: a factor 2 for 'jumps sharply', 1.3 for 'grows')
    V = {}
    def ratio(x, y, k): return (x[k] / y[k]) if x and y and x.get(k) is not None and y.get(k) else None
    for sp in spans:
      A, B, Cc, D, E = (res.get(f'{n} @{sp >> 20} MiB') for n, _ in base); tag = f' @{sp >> 20} MiB'
      if A and Cc and D:
        rb = [r for r in (ratio(Cc, A, 'fb_full_frac'), ratio(Cc, D, 'fb_full_frac')) if r is not None]
        if rb: V['lfb_exhaustion_specific_to_4k_stride4096' + tag] = dict(ratio_vs_random_4k=ratio(Cc, A, 'fb_full_frac'), ratio_vs_stride4096_huge=ratio(Cc, D, 'fb_full_frac'), holds=all(r > 2 for r in rb))
        rw = ratio(Cc, A, 'walk_cycles_per_walk')
        if rw is not None: V['walker_stalls_in_4k_stride4096' + tag] = dict(walk_duration_ratio_vs_random_4k=rw, walks_per_access_ratio=ratio(Cc, A, 'walks_per_access'), holds=rw > 1.3)
        else: print(f'  walk verdict{tag}: walk_pending not counted for row A or C (see the raw counts)')
        ro = (Cc.get('other_llc_miss_per_access'), A.get('other_llc_miss_per_access'))
        if None not in ro: V['walks_fetch_from_dram_in_4k_stride4096' + tag] = dict(other_llc_misses_per_access_C=float(ro[0]), other_llc_misses_per_access_A=float(ro[1]), holds=ro[0] - ro[1] > 0.3)
    print('\nverdicts:')
    for k, v in V.items(): print(f'  {k}: {"YES" if v["holds"] else "no"}  ' + ', '.join(f'{a}={b:.2f}' for a, b in v.items() if isinstance(b, float)))
    if not V: print('  not enough rows measured to decide')
    json.dump(dict(meta=dict(core=pin.core, events=evs, missing=missing, reps=a.reps, spans=spans, groups=GROUPS, probe=comp.get('buildinfo')), rows=res, verdicts=V), open(a.out, 'w'), indent=1)
    print('wrote', a.out)
    if a.apply: apply(a.constants, res, V, spans, evs)


def apply(path, res, V, spans, evs):
    """counters -> candidate parameters, each kept only if it scores better than the current value on calibration data (the current value is the fallback)"""
    import math, random; import validate_machine as vm
    K = json.load(open(path)); C, T = K['constants'], K['tables']; sp = spans[0]; tag = f' @{sp >> 20} MiB'
    row = lambda n: res.get(n + tag) or {}
    T['perf'] = dict(span=sp, rows={k: {x: y for x, y in v.items() if x != 'raw'} for k, v in res.items()}, verdicts=V, events=evs)
    def put(name, value, prov, method): C[name] = dict(value=value, prov=prov, method=method); print(f'  {name:22s} {value!s:>14s}  [{prov}] {method}', flush=True)
    def save(): json.dump(K, open(path, 'w'), indent=1)
    save(); cap = 60000
    # walkers: the hardware has at least as many walkers as are on average busy while any is
    wf = [row(n).get('walks_in_flight') for n in ('A random starts, 4 KiB', 'B stride 4096 in order, 4 KiB', 'C stride 4096 random order, 4 KiB')]
    wf = [x for x in wf if x]
    if wf and T.get('chain_sweep_4k'):
        meas = max(1, math.ceil(max(wf) - 1e-9)); cur = C.get('pwc_walkers', {}).get('value') or 4
        groups = [(T['far_span'], T['chain_sweep_4k'])] + ([tuple(T['chain_sweep_4k_llc'])] if T.get('chain_sweep_4k_llc') else [])
        def score(w):
            pts = [(s, k, v) for s, g in groups for k, v in g]
            return 100 * sum(abs((lambda hp, c: hp.cycles_to_ns(c))(*vm.sim_chase(path, {'pwc.walkers': w}, s, k, 0, random.Random(11), max(cap, s // 64 + 1) if s // 64 <= vm.CAP else cap)) / v - 1) for s, k, v in pts) / len(pts)
        sc = {cur: score(cur)} if meas == cur else {cur: score(cur), meas: score(meas)}
        if meas != cur and sc[meas] < sc[cur]: put('pwc_walkers', meas, 'measured (perf)', f'walks in flight {max(wf):.2f} (dtlb_load_misses.walk_pending / walk_active), rounded up; beats the fitted {cur} on the 4 KiB-page chains: mean |err| {sc}')
        else:
            C.setdefault('pwc_walkers', dict(value=cur, prov='default', method='')); C['pwc_walkers']['method'] += f'; perf: {max(wf):.2f} walks in flight -> {meas}, not better on the 4 KiB-page chains (mean |err| {sc}), kept'
            print(f'  pwc_walkers            {cur!s:>14s}  kept: perf says {max(wf):.2f} walks in flight -> {meas}, not better on the 4 KiB-page chains (mean |err| {sc})', flush=True)
        save()
    # fills one L1 set accepts: occupancy when every line lands in the same L1 set and nothing walks
    occ = row('D stride 4096 random order, huge').get('lfb_occupancy')
    if occ and T.get('spacing_curve_4k'):
        meas = max(1, round(occ)); far = T['far_span']
        pts = [(sp_ // 64, v) for sp_, v in T['spacing_curve_4k']]
        crowd = [(k, v) for k, v in T.get('set_crowding', {}).get('L1', []) if v]
        def score(n):
            ov = {'l1_fills_per_set': n}
            e = [abs((lambda hp, c: hp.cycles_to_ns(c))(*vm.sim_crowd(path, ov, far, max(0, (l).bit_length() - 1), 1, 24, 0, random.Random(11), 30000)) / v - 1) for l, v in pts]
            e += [abs((lambda hp, c: hp.cycles_to_ns(c))(*vm.sim_crowd(path, ov, far, 6, k, 24, 1, random.Random(11), 30000)) / v - 1) for k, v in crowd]
            # and the huge-page spacing curve: a per-set limit that only stands in for the 4 KiB walk effect overshoots on huge pages (run 12: stride 4096 huge, +64 %)
            e += [abs((lambda hp, c: hp.cycles_to_ns(c))(*vm.sim_crowd(path, ov, far, max(0, (sp_ // 64).bit_length() - 1), 1, 24, 1, random.Random(11), 30000)) / v - 1) for sp_, v in T.get('spacing_curve', [])]
            return 100 * sum(e) / len(e)
        sc = {0: score(0), meas: score(meas)}
        if sc[meas] < sc[0]: put('l1_fills_per_set', meas, 'measured (perf)', f'L1 fill-buffer occupancy {occ:.2f} with every line in one L1 set (stride 4096, huge pages); beats no limit on the spacing curves (4 KiB and huge pages) and the L1 crowding rows: mean |err| {sc}')
        else: put('l1_fills_per_set', 0, 'fitted', f'perf: occupancy {occ:.2f} in one L1 set -> {meas}, not better than no limit on the spacing curves (4 KiB and huge pages) and the L1 crowding rows (mean |err| {sc}): kept off')
        save()
    print('applied to', path)


if __name__ == '__main__': main()
