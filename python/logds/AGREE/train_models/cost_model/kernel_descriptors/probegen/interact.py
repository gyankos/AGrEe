"""Factorial interaction campaign: the real DotCellsVec loop with one property changed at a time (cells_variant 0..7) over (n, W), one process per case on core 0,
bracketed by clock_ref, tagged with the machine id. Usage: interact.py out.csv [--reps 3]. Variants: see cells_variant_ns in csf_simd.cpp."""
import csv, os, re, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from profiling.core import Context
import reprofile
conf = os.environ.get('MACHINE_CONF', '/home/claude/agree/config/machine.conf'); ctx = Context(conf)
reprofile.ensure_profile(ctx.probe)
reps = int(sys.argv[sys.argv.index('--reps') + 1]) if '--reps' in sys.argv else 3
import clockref
MACH = reprofile.machine_id(ctx.probe)
def clk(): return clockref.clock(ctx.probe)
with open(sys.argv[1], 'w', newline='') as f:
    w = csv.writer(f); w.writerow(['variant', 'nnz', 'n', 'W', 'ns_per_gather', 'clock_ref', 'machine'])
    for n in (16, 64, 256):
        for W in (1024, 32768, 262144, 4194304):
            if 8 * n * W > (5 << 30): continue      # two tables would exceed the RAM cap (~7 GB incl. the index tables)
            for v in range(8):
                xs = []
                for _ in range(reps):
                    c0 = clk(); y = float(ctx.run_probe('cells_variant', v, 20000, n, W).strip().split(',')[-1]); c1 = clk(); xs.append((y, (c0 + c1) / 2))
                xs.sort(); y, c = xs[len(xs) // 2]; w.writerow([v, 20000, n, W, y, c, MACH]); f.flush(); print(v, n, W, round(y, 2), flush=True)
