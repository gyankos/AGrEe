"""Per-machine constants of the tiled transpose copy (sddmm.cpp move_last): (1) L1 associativity from the dependent-load chase (results/probe_l1ways_chase.cpp: first K at stride 4 KiB whose latency exceeds 2x the K=4 latency) -> `param l1_ways`;
(2) ns per element of the clone (results/probe_move_last.cpp, warm destination) with a conflict-free destination stride (L=64, Bq=256) -> `copy_ns_el_clean` and with a 4 KiB destination stride (L=1024, Bq=256) -> `copy_ns_el_conflict` (median of 3 processes).
usage: calibrate_copy.py <machine.conf> <chase binary> <move_last binary> [core]"""
import re, subprocess, sys, statistics
import os as _os, sys as _sys; _sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__))); import timing_core as tc
conf, chase, ml = sys.argv[1], sys.argv[2], sys.argv[3]; core = tc.cpu(sys.argv[4] if len(sys.argv) > 4 else None)
rows = [re.match(r'stride (\d+) KiB K=(\d+) ([\d.]+) ns', l) for l in subprocess.run([*tc.prefix(core), chase], capture_output=True, text=True).stdout.splitlines()]
r4 = {int(g.group(2)): float(g.group(3)) for g in rows if g and int(g.group(1)) == 4}; base = r4[4]; ways = max(k for k in sorted(r4) if k <= min(k2 for k2 in r4 if r4[k2] > 2 * base) - 0) if False else None
first = min(k for k in sorted(r4) if r4[k] > 2 * base); ways = max(k for k in r4 if k < first)
def ns_el(L):
    v = []
    for _ in range(3): o = subprocess.run([*tc.prefix(core), ml, '1', str(L), '256'], capture_output=True, text=True).stdout.split('|'); n = L * 256; v.append(float(o[1].split()[0]) / n)
    return statistics.median(v)
clean, conf_ns = ns_el(64), ns_el(1024)
lines = [l for l in open(conf) if not re.match(r'param (l1_ways|copy_ns_el_clean|copy_ns_el_conflict) ', l)]
open(conf, 'w').write(''.join(lines) + f'param l1_ways {ways}\nparam copy_ns_el_clean {clean:.3f}\nparam copy_ns_el_conflict {conf_ns:.3f}\n'); print('l1_ways', ways, 'clean', round(clean, 3), 'conflict', round(conf_ns, 3))
