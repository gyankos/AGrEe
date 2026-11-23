"""Measure the fixed cost of one short inner loop (start/epilogue of a vectorised loop of length `inner` <= 16) with the interchange kernel of results/probe_ndreduce_plans.cpp: B ns per (outer,reduction) pair at resident size, median over inner in {2,4,8,16} and red=64. Writes `param loop_start_ns`.
usage: calibrate_loopstart.py <machine.conf> <ndp binary> [core]"""
import subprocess, sys, statistics
import os as _os, sys as _sys; _sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__))); import timing_core as tc
conf, exe = sys.argv[1], sys.argv[2]; core = tc.cpu(sys.argv[3] if len(sys.argv) > 3 else None); v = []
for inner in (2, 4, 8, 16):
    for _ in range(3):
        o = subprocess.run([*tc.prefix(core), exe, '64', '16', '64', str(inner), '2'], capture_output=True, text=True).stdout.split('|')[1].split(); v.append(float(o[1]) / (64 * 16 * 64))
x = statistics.median(v); lines = [l for l in open(conf) if not l.startswith('param loop_start_ns')]; open(conf, 'w').write(''.join(lines) + f'param loop_start_ns {x:.3f}\n'); print('loop_start_ns', round(x, 3))
