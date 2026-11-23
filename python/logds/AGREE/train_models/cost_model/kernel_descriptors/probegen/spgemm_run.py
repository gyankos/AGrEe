#!/usr/bin/env python3
"""Times spgemm::multiply on the legacy cases (results/gustavson_*.txt: same recipe, skew 0) plus a SKEW grid (log-normal row lengths, same mean), through probe_spgemm: one process per run, pinned, median of 3 processes per case.
Writes one JSON line per case (params, the 3 timings, the stdout fields, the stderr sketches) so scoring never needs the arrays again.   usage: spgemm_run.py <probe_spgemm> <out.jsonl> [core]"""
import json, os, re, subprocess, sys
import os as _os, sys as _sys; _sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))); import timing_core as tc
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
exe, out = sys.argv[1:3]; core = tc.cpu(sys.argv[3] if len(sys.argv) > 3 else None)
cases = []
for f in ('gustavson_corners_v1.txt', 'gustavson_heldout_v1.txt', 'gustavson_controlled_v1.txt'):
    for l in open(os.path.join(HERE, 'results', f)):
        g = re.match(r'M=(\d+) K=(\d+) N=(\d+) ra=(\d+) rb=(\d+) ', l)
        if g: cases.append(tuple(map(int, g.groups())) + (0.0, 0.0))
for (M, K, N, ra, rb) in ((2000, 65536, 4096, 8, 8), (2000, 65536, 16384, 8, 8), (2000, 65536, 65536, 8, 8), (2000, 4096, 262144, 8, 8)):      # bitmap / mixed / list regimes by the per-row test N/64 < 8 f
    for sA, sB in ((0.0, 1.0), (1.0, 0.0), (1.0, 1.0), (2.0, 1.0)): cases.append((M, K, N, ra, rb, sA, sB))
seen = set(); todo = [c for c in cases if not (c in seen or seen.add(c))]
done = set()
if os.path.exists(out):
    for l in open(out): done.add(tuple(json.loads(l)['case']))
with open(out, 'a') as fo:
    for c in todo:
        if c in done: continue
        ts, line, err = [], None, None
        for _ in range(3):
            r = subprocess.run([*tc.prefix(core), exe] + [str(x) for x in c], capture_output=True, text=True)
            if r.returncode: line = None; break
            mm = re.search(r'\| numeric (\d+) ns', r.stdout)
            ts.append(int(mm.group(1))); line = r.stdout.strip(); err = r.stderr
        if line is None: print('FAILED', c, flush=True); continue
        fo.write(json.dumps(dict(case=list(c), numeric_ns=sorted(ts)[1], all_ns=ts, stdout=line, stderr=err)) + '\n'); fo.flush(); print(c, sorted(ts)[1], flush=True)
