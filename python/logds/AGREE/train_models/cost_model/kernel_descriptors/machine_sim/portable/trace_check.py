"""TRACE PROTOCOL (correctness test of hw.py on a machine, independent of the probe-call front end).
For each array kernel and working-set size: (1) time the real probe (ns per 1024 elements), (2) record the ORDERED memory trace of the same probe with valgrind lackey (true addresses, order, issuing instruction),
(3) replay that trace through hw.py built from machine_constants.json, (4) report replay vs real. A disagreement here is hw.py + constants, never the walker / probe-call instantiation.
Both runs are forced to the vector width valgrind emulates (LOGDS_PROBE_NO_AVX512=1: valgrind has no AVX-512). Needs valgrind and objdump; the traces are deleted after each case (they are GBs).
    trace_check.py --probe build/probe_machine --constants machine_constants.json [--core N] [--shield] [--governor] [--out trace_check.json] [--sizes l2,llc,dram] [--kernels 0,1,2,4]"""
import argparse, json, os, re, statistics, subprocess, sys, tempfile
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import array_sim as A, trace_replay as T

OPS = {0: ({'FP_ADD': 4}, {'FP_ADD': 1}, 1), 1: ({'FMA': 4}, {'FMA': 1}, 2), 2: ({'FMA': 4}, {}, 2), 4: ({'FMA': 4}, {}, 1)}      # per iteration: counts, chain, arrays read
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
    ap.add_argument('--out', default='trace_check.json'); ap.add_argument('--sizes', default='l2,llc,dram'); ap.add_argument('--kernels', default='0,1,2,4'); ap.add_argument('--reps', type=int, default=5)
    a = ap.parse_args(); K = json.load(open(a.constants)); C = {k: v['value'] for k, v in K['constants'].items()}; C['vector_bytes'] = 32      # the AVX2 variant is what both runs execute
    os.environ['LOGDS_PROBE_NO_AVX512'] = '1'; cases = [(k, w, A.sizes(k, C, [w])[0]) for k in (int(x) for x in a.kernels.split(',')) for w in a.sizes.split(',')]
    from pinning import pinned; from calibrate_machine import Machine                                                      # the project's pinning (bench_cores core, shield, governor, job prefix) and probe runner, as run_all.sh
    real = {}
    with pinned(a.core if a.core is not None else K['meta'].get('core', 0), a.shield, a.governor) as pin:                 # phase 1: ALL timings, nothing else running (the traces are heavy)
        M = Machine(a.probe, {}, pin.core, pin.prefix)
        for k, w, n in cases:
            v = [M.run('arrays', k, n, 0, 3) for _ in range(a.reps)]; v = [x for x in v if x]; real[(k, w)] = statistics.median(v) * 1024 if v else None
    rows = []; tenv = {e: v for e, v in os.environ.items() if e not in ('LOGDS_PROBE_CPU', 'LOGDS_TIMING_CPU')}                # traced runs: not timed, not pinned
    def lackey(k, n, sink):
        """(valgrind lackey on the probe, its stdout lines handed to sink; nothing is written to disk)"""
        pr = subprocess.Popen(['valgrind', '--tool=lackey', '--trace-mem=yes', '--log-fd=1', a.probe, 'arrays', str(k), str(n), '0', '1'], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True, env=tenv)
        try: return sink(pr.stdout)
        finally: pr.kill(); pr.wait()
    diag = []; loops = {}
    with tempfile.TemporaryDirectory() as d:                                                                              # the kernel loop of each kernel (no symbols needed): from a SMALL trace of the same probe
        for k in sorted({c[0] for c in cases}):
            small = os.path.join(d, f'small{k}.out'); vg = subprocess.run(['valgrind', '--tool=lackey', '--trace-mem=yes', f'--log-file={small}', a.probe, 'arrays', str(k), '65536', '0', '1'], capture_output=True, text=True, env=tenv)
            lo, hi, rep = T.find_loop(small); diag.append(f'kernel {k}: valgrind rc={vg.returncode}; {rep}; stderr tail: {(vg.stderr or "")[-300:]!r}'); loops[k] = (lo, hi)
    open(os.path.splitext(a.out)[0] + '_diag.txt', 'w').write('\n'.join(diag) + '\n')
    if any('Please verify that both the operating system and the processor support' in d for d in diag): raise SystemExit('the probe binary requires host CPU features (icpx -xHost / -march=native: the Intel runtime checks CPUID for ADX etc. at start-up, valgrind\'s virtual CPU does not report them). Build a TRACE build of probe_machine with GCC and pass it as --probe:\n  cmake -S <repo> -B <build_trace> -DCMAKE_CXX_COMPILER=g++ -DCMAKE_C_COMPILER=gcc -DLOGDS_MARCH_NATIVE=OFF -DCMAKE_BUILD_TYPE=Release && cmake --build <build_trace> --target probe_machine -j4\n(Highway then dispatches to AVX2; the timings come from the same binary as the traces.)\n' + '\n'.join(diag))
    if any(v[0] is None for v in loops.values()): raise SystemExit('could not locate the kernel loop in the lackey trace; send ' + os.path.splitext(a.out)[0] + '_diag.txt\n' + '\n'.join(diag))
    for k, w, n in cases:                                                                                                   # phase 2: traces (streamed, capped) and replays
        lo, hi = loops[k]; its = lackey(k, n, lambda f: T.parse_stream(f, lo, hi))
        if len(its) < 64: rows.append(dict(kernel=A.KERNELS[k], size=w, n=n, real_ns_per_1024=real[(k, w)], error=f'trace has {len(its)} loop iterations: the loop was not found')); continue
        cnt, ch, narr = OPS[k]; elems = sum(g[2] for g in its[0] if g[0] == 'L') / 4 / narr
        hp, c = T.replay(its, {'counts': cnt, 'chain': ch}, a.constants); sim = hp.cycles_to_ns(c) * 1024 / elems
        rows.append(dict(kernel=A.KERNELS[k], size=w, n=n, core=pin.core, real_ns_per_1024=round(real[(k, w)], 2), replay_ns_per_1024=round(sim, 2), error_pct=round(100 * (sim / real[(k, w)] - 1), 1), iterations=len(its), accesses_per_iteration=len(its[0])))
        print(rows[-1], flush=True)
    json.dump(rows, open(a.out, 'w'), indent=1)

if __name__ == '__main__': main()
