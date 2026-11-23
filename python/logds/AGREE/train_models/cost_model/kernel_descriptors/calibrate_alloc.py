"""First-touch + unmap cost of a fresh mmap'd output (what FloatBuf::zeroed does for blocks >= 1 MiB): ns per 4 KiB page vs region size, from results/probe_alloc_curve.cpp in `mmap` mode (the default malloc mode is NOT used: glibc's dynamic mmap
threshold makes repeated allocate/free reuse the heap and never fault).  Writes `param page_ns_<log2 bytes>` (median of 3 processes per size).  usage: calibrate_alloc.py <machine.conf> <probe binary> [core]"""
import subprocess, sys, statistics, math
import os as _os, sys as _sys; _sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__))); import timing_core as tc
conf, exe = sys.argv[1], sys.argv[2]; core = tc.cpu(sys.argv[3] if len(sys.argv) > 3 else None); out = []
for lg in (20, 21, 22, 23, 24, 26):
    v = [float(subprocess.run([*tc.prefix(core), exe, 'mmap', str(1 << lg)], capture_output=True, text=True).stdout.split()[2]) / ((1 << lg) // 4096) for _ in range(3)]
    out.append((lg, statistics.median(v)))
lines = [l for l in open(conf) if not l.startswith('param page_ns_')]; open(conf, 'w').write(''.join(lines) + ''.join(f'param page_ns_{lg} {x:.1f}\n' for lg, x in out)); print(out)
