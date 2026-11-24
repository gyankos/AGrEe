"""TRACE PROTOCOL (correctness test of hw.py on a machine, independent of the probe-call front end).
For each array kernel and working-set size: (1) time the real probe (ns per 1024 elements), (2) record the ORDERED memory trace of the same probe with valgrind lackey (true addresses, order, issuing instruction),
(3) replay that trace through hw.py built from machine_constants.json, (4) report replay vs real. A disagreement here is hw.py + constants, never the walker / probe-call instantiation.
Both runs are forced to the vector width valgrind emulates (LOGDS_PROBE_NO_AVX512=1: valgrind has no AVX-512). Needs valgrind and objdump; the traces are deleted after each case (they are GBs).
    trace_check.py --probe build/probe_machine --constants machine_constants.json [--cpu N] [--out trace_check.json] [--sizes l2,llc,dram] [--kernels 0,1,2,4]"""
import argparse, json, os, re, statistics, subprocess, sys, tempfile
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import array_sim as A, trace_replay as T

OPS = {0: ({'FP_ADD': 4}, {'FP_ADD': 1}, 1), 1: ({'FMA': 4}, {'FMA': 1}, 2), 2: ({'FMA': 4}, {}, 2), 4: ({'FMA': 4}, {}, 1)}      # per iteration: counts, chain, arrays read
SYM = {0: 'ArrSum', 1: 'ArrDot', 2: 'ArrAxpy', 4: 'ArrScale'}

def function_range(probe, name):
    """(start, end) of probes::N_AVX2::<name> in the binary"""
    out = subprocess.run(['nm', '-C', '-S', probe], capture_output=True, text=True).stdout
    for ln in out.splitlines():
        m = re.match(r'([0-9a-f]+) ([0-9a-f]+) [Tt] probes::N_AVX2::' + name + r'\(', ln)
        if m: return int(m[1], 16), int(m[1], 16) + int(m[2], 16) - 1
    raise SystemExit(f'{name} (AVX2 variant) not found in {probe}')

def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--probe', required=True); ap.add_argument('--constants', required=True); ap.add_argument('--cpu', default=os.environ.get('LOGDS_PROBE_CPU', '0'))
    ap.add_argument('--out', default='trace_check.json'); ap.add_argument('--sizes', default='l2,llc,dram'); ap.add_argument('--kernels', default='0,1,2,4'); ap.add_argument('--reps', type=int, default=5)
    a = ap.parse_args(); C = {k: v['value'] for k, v in json.load(open(a.constants))['constants'].items()}; C['vector_bytes'] = 32      # the AVX2 variant is what both runs execute
    env = dict(os.environ, LOGDS_PROBE_NO_AVX512='1', LOGDS_PROBE_CPU=str(a.cpu)); tenv = {k: v for k, v in env.items() if k != 'LOGDS_PROBE_CPU'}; rows = []   # the timed run is pinned (taskset + LOGDS_PROBE_CPU); the traced run is not timed
    for k in (int(x) for x in a.kernels.split(',')):
        lo, hi = function_range(a.probe, SYM[k])
        for w in a.sizes.split(','):
            n = A.sizes(k, C, [w])[0]; t = [float(subprocess.run(['taskset', '-c', str(a.cpu), a.probe, 'arrays', str(k), str(n), '0', '3'], capture_output=True, text=True, env=env).stdout.split(',')[1]) for _ in range(a.reps)]
            real = statistics.median(t) * 1024
            with tempfile.TemporaryDirectory() as d:
                log = os.path.join(d, 'lk.out')
                subprocess.run(['valgrind', '--tool=lackey', '--trace-mem=yes', f'--log-file={log}', a.probe, 'arrays', str(k), str(n), '0', '1'], capture_output=True, env=tenv)
                its = T.parse(log, lo, hi)
            if not its: rows.append(dict(kernel=A.KERNELS[k], size=w, n=n, real=real, error='no trace')); continue
            cnt, ch, narr = OPS[k]; elems = sum(s for g in its[0] for s in [g[2]] if g[0] == 'L') / 4 / narr
            hp, c = T.replay(its, {'counts': cnt, 'chain': ch}, a.constants); sim = hp.cycles_to_ns(c) * 1024 / elems
            rows.append(dict(kernel=A.KERNELS[k], size=w, n=n, real_ns_per_1024=round(real, 2), replay_ns_per_1024=round(sim, 2), error_pct=round(100 * (sim / real - 1), 1), iterations=len(its), accesses_per_iteration=len(its[0])))
            print(rows[-1], flush=True)
    json.dump(rows, open(a.out, 'w'), indent=1)

if __name__ == '__main__': main()
