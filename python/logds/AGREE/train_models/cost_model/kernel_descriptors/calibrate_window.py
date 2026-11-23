#!/usr/bin/env python3
"""Calibrate the SEQUENTIAL-START WEIGHTS ON THE MACHINE THIS RUNS ON: how much of the random-start cost a run start pays as a function of the forward GAP between the end of the previous run and its own start (hardware prefetch / next-line overlap).
usage: calibrate_window.py <machine.conf> <out machine.conf> [core]
The curve is measured for several SPANS (the size of the array the starts are spread over: 16 KiB ... 512 MiB), because what a random start costs relative to a continuation depends on the memory level the array lives in: in an L1/L2-resident
array a random start is no slower than a continuation and the rule below gives weight 1 (no advantage), exactly where a binary random/sequential flag over-credits short forward jumps.
results/probe_window.cpp times one run start for forward gaps 0 .. 64 KiB (monotone sequence) and for random starts (minimum over interleaved rounds). The weight of a gap is  w(g) = (cost(g) - cost(0)) / (cost_random - cost(0)),  clipped to [0, 1] and made
monotone (running maximum): 0 = streamed like a continuation, 1 = a full random start. No threshold: a start's weight is read off the measured curve (log2-linear interpolation; backward jumps and gaps past the largest measured one weigh 1).
A start exactly at the end of the previous run (gap 0) is a longer run, not a start: weight 0 by construction. If random starts cost less than 1.5x a continuation at that span, separate starts have no advantage there and every gap > 0 weighs 1. Writes `param seq_w_<span>_<gap> <w>` (+ the raw curve as comments) into <out>; probegen/spans.py refuses to derive random-start fractions without them."""
import math, os, subprocess, sys
import os as _os, sys as _sys; _sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__))); import timing_core as tc
HERE = os.path.dirname(os.path.abspath(__file__))
conf, out = sys.argv[1:3]; core = tc.cpu(sys.argv[3] if len(sys.argv) > 3 else None)
exe = os.path.join(os.path.dirname(os.path.abspath(out)), 'probe_window.bin')
import toolchain; COMPILER = toolchain.compile_cxx(os.path.join(HERE, 'results', 'probe_window.cpp'), exe, 'c++20')   # compiler: $LOGDS_CXX / $CXX / the build's CMakeCache / g++
SPANS = [1 << 14, 1 << 16, 1 << 18, 1 << 20, 1 << 23, 1 << 26, 1 << 29]


def one_run(span):
    curve, rnd = {}, None
    for l in subprocess.run([*tc.prefix(core), exe, str(span)], capture_output=True, text=True, check=True).stdout.strip().splitlines():
        k, g, v = l.split()
        if k == 'gap': curve[int(g)] = float(v)
        else: rnd = float(v)
    return curve, rnd


def weights(curve, rnd, min_adv=1.5):
    gs = sorted(curve); c0 = curve[gs[0]]
    if rnd < min_adv * c0: return {g: (0.0 if g == 0 else 1.0) for g in gs}      # no advantage on this machine / at this span: every separate start weighs 1
    out, run = {}, 0.0
    for g in gs: run = max(run, min(1.0, max(0.0, (curve[g] - c0) / (rnd - c0)))); out[g] = run
    out[0] = 0.0                                                                   # a start exactly at the end of the previous run is not a start (a longer run): weight 0 by construction
    return out


W = {}; RAW = {}
for span in SPANS:
    runs = [one_run(span) for _ in range(3)]                  # one process per run; the weights are normalised inside each run (frequency drift cancels), then the median over runs
    ws = [weights(c, r) for c, r in runs]; W[span] = {g: sorted(x[g] for x in ws)[len(ws) // 2] for g in ws[0]}
    RAW[span] = ({g: sorted(c[g] for c, _ in runs)[1] for g in runs[0][0]}, sorted(r for _, r in runs)[1])
lines = [l for l in open(conf).read().splitlines() if not l.startswith('param seq_w_') and not l.startswith('param seq_window_bytes') and not l.startswith('# window_probe')]
for span in SPANS:
    c, r = RAW[span]; lines += [f'# window_probe span {span} gap {g} ns/run {v:.3f}' for g, v in sorted(c.items())] + [f'# window_probe span {span} random ns/run {r:.3f}'] + [f'param seq_w_{span}_{g} {v:.4f}' for g, v in sorted(W[span].items())]
open(out, 'w').write('\n'.join(lines) + '\n')
for span in SPANS: print(f'span {span:>10d}: continuation {RAW[span][0][0]:6.2f} ns, random {RAW[span][1]:6.2f} ns  weights', {g: round(v, 2) for g, v in sorted(W[span].items()) if g in (64, 256, 4096, 65536)})
