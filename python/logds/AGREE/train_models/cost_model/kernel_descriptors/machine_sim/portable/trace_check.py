"""TRACE PROTOCOL (correctness test of hw.py on a machine, independent of the probe-call front end).
For each array kernel and working-set size: (1) time the real probe (ns per 1024 elements), (2) record the ORDERED memory trace of the same probe with valgrind lackey (true addresses, order, issuing instruction),
(3) replay that trace through hw.py built from machine_constants.json, (4) report replay vs real. A disagreement here is hw.py + constants, never the walker / probe-call instantiation.
Both runs are forced to the vector width valgrind emulates (LOGDS_PROBE_NO_AVX512=1: valgrind has no AVX-512). Needs valgrind and objdump; the traces are deleted after each case (they are GBs).
    trace_check.py --probe build/probe_machine --constants machine_constants.json [--core N] [--shield] [--governor] [--out trace_check.json] [--sizes l2,llc,dram] [--kernels 0,1,2,4]"""
import argparse, contextlib, glob, json, os, re, shutil, statistics, subprocess, sys, tempfile
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import array_sim as A, trace_replay as T

OPS = {0: ({'FP_ADD': 4}, {'FP_ADD': 1}, 1), 1: ({'FMA': 4}, {'FMA': 1}, 2), 2: ({'FMA': 4}, {}, 2), 4: ({'FMA': 4}, {}, 1)}      # per iteration: counts, chain, arrays read
VERSION = 'trace_check v4 (cold and warm replay, self-diagnosing rows)'
SYM = {0: 'ArrSum', 1: 'ArrDot', 2: 'ArrAxpy', 4: 'ArrScale'}

def function_range_unused(probe, name):
    """(start, end) of probes::N_AVX2::<name> in the binary"""
    out = subprocess.run(['nm', '-C', '-S', probe], capture_output=True, text=True).stdout
    for ln in out.splitlines():
        m = re.match(r'([0-9a-f]+) ([0-9a-f]+) [Tt] probes::N_AVX2::' + name + r'\(', ln)
        if m: return int(m[1], 16), int(m[1], 16) + int(m[2], 16) - 1
    raise SystemExit(f'{name} (AVX2 variant) not found in {probe}')

def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--probe', required=True); ap.add_argument('--constants', required=True); ap.add_argument('--core', default=None, help="default: the core the constants were calibrated on (as run_all.sh / validate_machine.py)")
    ap.add_argument('--shield', action='store_true', default=None); ap.add_argument('--governor', action='store_true', default=None)
    ap.add_argument('--tracer', choices=('dynamorio', 'valgrind'), default=None, help='ordered-trace tool: DynamoRIO drmemtrace (runs the real binary, any vector width; default when --drrun / $DYNAMORIO_HOME / drrun on PATH is found) or valgrind lackey (AVX2 variant of a non -xHost build)'); ap.add_argument('--drrun', default=os.environ.get('DRRUN'), help='path of DynamoRIO\'s drrun')
    ap.add_argument('--out', default='trace_check.json'); ap.add_argument('--sizes', default='l2,llc,dram'); ap.add_argument('--kernels', default='0,1,2,4'); ap.add_argument('--reps', type=int, default=5)
    a = ap.parse_args(); K = json.load(open(a.constants)); C = {k: v['value'] for k, v in K['constants'].items()}
    drrun = a.drrun or os.environ.get('DYNAMORIO_HOME') and os.path.join(os.environ['DYNAMORIO_HOME'], 'bin64', 'drrun') or shutil.which('drrun')
    tracer = a.tracer or ('dynamorio' if drrun and os.path.exists(drrun) else 'valgrind')
    if tracer == 'valgrind': os.environ['LOGDS_PROBE_NO_AVX512'] = '1'      # valgrind has no AVX-512: both the timed and the traced run use the AVX2 variant; DynamoRIO runs the real binary at its native width
    cases = [(k, w, A.sizes(k, C, [w])[0]) for k in (int(x) for x in a.kernels.split(',')) for w in a.sizes.split(',')]
    from pinning import pinned; from calibrate_machine import Machine                                                      # the project's pinning (bench_cores core, shield, governor, job prefix) and probe runner, as run_all.sh
    real = {}
    with pinned(a.core if a.core is not None else K['meta'].get('core', 0), a.shield, a.governor) as pin:                 # phase 1: ALL timings, nothing else running (the traces are heavy)
        M = Machine(a.probe, {}, pin.core, pin.prefix)
        for k, w, n in cases:
            v = [M.run('arrays', k, n, 0, 3) for _ in range(a.reps)]; v = [x for x in v if x]; real[(k, w)] = statistics.median(v) * 1024 if v else None
    rows = []; tenv = {e: v for e, v in os.environ.items() if e not in ('LOGDS_PROBE_CPU', 'LOGDS_TIMING_CPU')}                # traced runs: not timed, not pinned
    if tracer == 'dynamorio':
        if not (drrun and os.path.exists(drrun)): raise SystemExit('--tracer dynamorio needs --drrun <DynamoRIO>/bin64/drrun (or $DYNAMORIO_HOME)')
        tenv.pop('LOGDS_PROBE_NO_AVX512', None)                                                                                # DynamoRIO executes the real binary: the native vector width, as in the timings

    @contextlib.contextmanager
    def traced(k, n, cap_records, stats=None):
        """(normalised trace lines of the probe, in_exe predicate, module base or None); nothing large is kept on disk (the offline trace is deleted on exit)"""
        if tracer == 'valgrind':
            pr = subprocess.Popen(['valgrind', '--tool=lackey', '--trace-mem=yes', '--log-fd=1', a.probe, 'arrays', str(k), str(n), '0', '1'], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, env=tenv)
            try: yield pr.stdout, (lambda p: low <= p < end), bias, pr
            finally: pr.kill(); pr.wait()
        else:
            with tempfile.TemporaryDirectory() as d:
                run = subprocess.run([drrun, '-t', 'drcachesim', '-offline', '-outdir', d, '-max_trace_size', str(2 << 30), '--', a.probe, 'arrays', str(k), str(n), '0', '1'], capture_output=True, text=True, env=tenv)
                dirs = [x for x in glob.glob(os.path.join(d, 'drmemtrace.*.dir'))]
                if stats is not None: stats.update(rc=run.returncode, stderr=(run.stderr or '')[-300:], dirs=len(dirs), raw_bytes=sum(os.path.getsize(os.path.join(r, f)) for dd in dirs for r, _, fs in os.walk(dd) for f in fs))
                if run.returncode or not dirs: yield iter(()), None, 0, run; return
                mods = T.dynamorio_modules(os.path.join(dirs[0], 'raw', 'modules.log'), os.path.realpath(a.probe)) or T.dynamorio_modules(os.path.join(dirs[0], 'raw', 'modules.log'), a.probe)
                base = min(m[0] for m in mods) if mods else 0
                if stats is not None: stats.update(modules=len(mods), base=hex(base))
                pr = subprocess.Popen([drrun, '-t', 'drcachesim', '-indir', dirs[0], '-simulator_type', 'view'] + (['-exit_after_records', str(cap_records)] if cap_records else []), stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)      # the view tool writes to stderr: one pipe, read by the consumer
                try: yield T.dynamorio_lines(pr.stdout), (lambda p: any(s <= p < e for s, e in mods)), base, pr
                finally: pr.kill(); pr.wait()
    if tracer == 'valgrind': bias, low, end = T.probe_image(a.probe)
    diag = []; loops = {}
    for k in sorted({c[0] for c in cases}):                                                                                 # the kernel loop of each kernel (no symbols needed): from a SMALL trace of the same probe, as an offset from the executable's base
        with traced(k, 65536, 0) as (lines, in_exe, base, pr):
            lo, hi, rep = T.find_loop(lines, in_exe)
        err = '' if tracer == 'dynamorio' else (getattr(pr, 'stderr', '') if isinstance(getattr(pr, 'stderr', ''), str) else '')
        diag.append(f'[{tracer}] kernel {k}: rc={pr.returncode}; {rep}; stderr tail: {str(err)[-300:]!r}'); loops[k] = (None, None) if lo is None else (lo - base, hi - base)
    diag.insert(0, VERSION); open(os.path.splitext(a.out)[0] + '_diag.txt', 'w').write('\n'.join(diag) + '\n')
    if any('Please verify that both the operating system and the processor support' in d for d in diag): raise SystemExit('the probe binary requires host CPU features (icpx -xHost / -march=native: the Intel runtime checks CPUID for ADX etc. at start-up, valgrind\'s virtual CPU does not report them). Use the DynamoRIO tracer (--tracer dynamorio --drrun <DynamoRIO>/bin64/drrun) or a GCC trace build of probe_machine.\n' + '\n'.join(diag))
    if any(v[0] is None for v in loops.values()): raise SystemExit('could not locate the kernel loop in the trace; send ' + os.path.splitext(a.out)[0] + '_diag.txt\n' + '\n'.join(diag))
    for k, w, n in cases:                                                                                                   # phase 2: traces (streamed, capped) and replays
        st = {}
        with traced(k, n, 400_000_000, st) as (lines, in_exe, base, pr):
            its = T.parse_stream(lines, loops[k][0] + base, loops[k][1] + base)
        if len(its) < 64: rows.append(dict(kernel=A.KERNELS[k], size=w, n=n, real_ns_per_1024=real[(k, w)], version=VERSION, trace_stats=st, error=f'trace has {len(its)} loop iterations: the loop was not found')); continue
        cnt, ch, narr = OPS[k]; elems = sum(g[2] for g in its[0] if g[0] == 'L') / 4 / narr
        hp, c = T.replay(its, {'counts': cnt, 'chain': ch}, a.constants); sim = hp.cycles_to_ns(c) * 1024 / elems
        hw_, cw = T.replay(its, {'counts': cnt, 'chain': ch}, a.constants, warm=True); simw = hw_.cycles_to_ns(cw) * 1024 / elems
        rows.append(dict(kernel=A.KERNELS[k], size=w, n=n, core=pin.core, real_ns_per_1024=round(real[(k, w)], 2), replay_ns_per_1024=round(sim, 2), error_pct=round(100 * (sim / real[(k, w)] - 1), 1), replay_warm_ns_per_1024=round(simw, 2), error_warm_pct=round(100 * (simw / real[(k, w)] - 1), 1), iterations=len(its), accesses_per_iteration=len(its[0])))
        print(rows[-1], flush=True)
    json.dump(rows, open(a.out, 'w'), indent=1)

if __name__ == '__main__': main()
