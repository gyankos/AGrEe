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

    python -I perf_check.py --constants machine_constants.json [--build DIR] [--core N] [--shield] [--reps 3] [--out perf_counters.json]
"""
import argparse, json, os, shutil, statistics, subprocess, sys, tempfile
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import calibrate_machine as cal

EVENTS = ['cycles', 'instructions', 'l1d_pend_miss.fb_full', 'l1d_pend_miss.pending', 'l1d_pend_miss.pending_cycles', 'l1d_pend_miss.l2_stall',
          'dtlb_load_misses.walk_active', 'dtlb_load_misses.walk_completed', 'dtlb_load_misses.walk_pending', 'dtlb_load_misses.stlb_hit']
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
    g = lambda k: v.get(k) or 0.0; N = TRIALS * NRUNS; out = {}
    if g('cycles'): out['fb_full_frac'] = g('l1d_pend_miss.fb_full') / g('cycles') if 'l1d_pend_miss.fb_full' in v else None
    out['fb_full_cycles_per_access'] = g('l1d_pend_miss.fb_full') / N if 'l1d_pend_miss.fb_full' in v else None
    out['lfb_occupancy'] = g('l1d_pend_miss.pending') / g('l1d_pend_miss.pending_cycles') if g('l1d_pend_miss.pending_cycles') else None
    out['l2_stall_frac'] = g('l1d_pend_miss.l2_stall') / g('cycles') if g('cycles') and 'l1d_pend_miss.l2_stall' in v else None
    out['walks_per_access'] = g('dtlb_load_misses.walk_completed') / N if 'dtlb_load_misses.walk_completed' in v else None
    out['walk_cycles_per_walk'] = g('dtlb_load_misses.walk_pending') / g('dtlb_load_misses.walk_completed') if g('dtlb_load_misses.walk_completed') else None
    out['walks_in_flight'] = g('dtlb_load_misses.walk_pending') / g('dtlb_load_misses.walk_active') if g('dtlb_load_misses.walk_active') else None
    out['walk_active_frac'] = g('dtlb_load_misses.walk_active') / g('cycles') if g('cycles') and 'dtlb_load_misses.walk_active' in v else None
    out['cycles_per_access'] = g('cycles') / N if g('cycles') else None
    return out


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--constants', default='machine_constants.json'); ap.add_argument('--build', default=None); ap.add_argument('--core', default=None)
    ap.add_argument('--shield', action='store_true', default=None); ap.add_argument('--reps', type=int, default=3); ap.add_argument('--out', default='perf_counters.json'); a = ap.parse_args()
    if not shutil.which('perf'): sys.exit('perf not found (linux-tools / linux-perf package): nothing measured')
    K = json.load(open(a.constants)); T = K['tables']; C = {k: v['value'] for k, v in K['constants'].items()}
    far = T.get('far_span') or int(min(16 * C['llc_size_bytes'], 1 << 29))
    exe, comp = cal.probe_binary(cal.build_dir(a.build or K['meta'].get('compiler', {}).get('build')))
    from pinning import pinned
    rows = [('A random starts, 4 KiB', (0, far, 64, 0, 1, 0)), ('B stride 4096 in order, 4 KiB', (1, far, 64, 4096, 1, 0)),
            ('C stride 4096 random order, 4 KiB', (3, far, 64, 4096, 1, 0)), ('D stride 4096 random order, huge', (3, far, 64, 4096, 1, 1)),
            ('E random starts, huge', (0, far, 64, 0, 1, 1))]
    with pinned(a.core if a.core is not None else K['meta'].get('core', 0), a.shield, None) as pin:
        prefix = list(pin.prefix or ['taskset', '-c', str(pin.core)]); evs = resolve(prefix, EVENTS)
        if not any(evs[e] for e in EVENTS[2:]):                                   # nothing beyond the generic ones as a user: try as root (inside the pinned prefix)
            rp = cal.root_prefix(pin.prefix, pin.core); ev2 = resolve(rp, EVENTS)
            if sum(1 for x in ev2.values() if x) > sum(1 for x in evs.values() if x): prefix, evs = rp, ev2
        missing = [e for e, s in evs.items() if not s]; evs = {e: s for e, s in evs.items() if s}
        print(f'core {pin.core}; events: {", ".join(evs)}' + (f'; NOT available here: {", ".join(missing)}' if missing else ''))
        if not any(e in evs for e in ('l1d_pend_miss.fb_full', 'dtlb_load_misses.walk_pending')): sys.exit('neither fill-buffer nor walk events are available on this CPU / perf: nothing to decide')
        res = {}
        for name, args in rows:
            runs = []
            for _ in range(a.reps):
                ns, vals, rc, err = measure(prefix, exe, pin.core, ['runwalk', *args], evs)
                if ns is None or not vals: print(f'  {name}: perf run failed (exit {rc}): {err}'); continue
                runs.append((ns, derive(vals), vals))
            if not runs: continue
            med = lambda xs: statistics.median(xs) if xs else None
            d = {k: med([r[1][k] for r in runs if r[1].get(k) is not None]) for k in runs[0][1]}
            res[name] = dict(ns=med([r[0] for r in runs]), **d, raw=[r[2] for r in runs])
            f = lambda x, p=2: '-' if x is None else f'{x:.{p}f}'
            print(f"  {name:36s} {f(res[name]['ns'])} ns | FB full {f(d.get('fb_full_frac'), 3)} of cycles, {f(d.get('fb_full_cycles_per_access'), 1)} cyc/access | "
                  f"LFB occupancy {f(d.get('lfb_occupancy'))} | walks/access {f(d.get('walks_per_access'), 3)}, {f(d.get('walk_cycles_per_walk'), 1)} cyc/walk, "
                  f"{f(d.get('walks_in_flight'))} in flight | L2 stall {f(d.get('l2_stall_frac'), 3)}", flush=True)
    # verdicts (thresholds are stated, not tuned: a factor 2 for 'jumps sharply', 1.3 for 'grows')
    V = {}; A, B, Cc, D, E = (res.get(n) for n, _ in rows)
    def ratio(x, y, k): return (x[k] / y[k]) if x and y and x.get(k) is not None and y.get(k) else None
    if A and Cc and D:
        rb = [r for r in (ratio(Cc, A, 'fb_full_frac'), ratio(Cc, D, 'fb_full_frac')) if r is not None]
        if rb: V['lfb_exhaustion_specific_to_4k_stride4096'] = dict(ratio_vs_random_4k=ratio(Cc, A, 'fb_full_frac'), ratio_vs_stride4096_huge=ratio(Cc, D, 'fb_full_frac'), holds=all(r > 2 for r in rb))
        rw = ratio(Cc, A, 'walk_cycles_per_walk')
        if rw is not None: V['walker_stalls_in_4k_stride4096'] = dict(walk_duration_ratio_vs_random_4k=rw, walks_per_access_ratio=ratio(Cc, A, 'walks_per_access'), holds=rw > 1.3)
    print('\nverdicts:')
    for k, v in V.items(): print(f'  {k}: {"YES" if v["holds"] else "no"}  ' + ', '.join(f'{a}={b:.2f}' for a, b in v.items() if isinstance(b, float)))
    if not V: print('  not enough rows measured to decide')
    json.dump(dict(meta=dict(core=pin.core, events=evs, missing=missing, reps=a.reps, far_span=far, probe=comp.get('buildinfo')), rows=res, verdicts=V), open(a.out, 'w'), indent=1)
    print('wrote', a.out)


if __name__ == '__main__': main()
