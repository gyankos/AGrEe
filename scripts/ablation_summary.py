#!/usr/bin/env python3
"""ablation_summary.py abl_7.md abl_8.md ... : the per-split tables of ablation.py pooled into one markdown table (sums of ms, means of the per-sample metrics, range of the mean ratio)."""
import re, sys
import numpy as np
rows = {}
for f in sys.argv[1:]:
    for l in open(f).read().splitlines()[2:]:
        c = [x.strip() for x in l.strip('|').split('|')]
        key = re.sub(r', depth [^,)]+|, leaf \d+', '', c[0]); key = re.sub(r'\(\d+ experts.*?\)', '', key).strip()
        rows.setdefault(key, []).append(dict(n=int(c[1]), ms=float(c[2]), orc=float(c[3]), ratio=float(c[5].strip('x')), best=float(c[6].strip('%')), w5=float(c[7].strip('%')), fail=int(c[8]), rms=float(c[9].split('/')[0]), rorc=float(c[9].split('/')[1])))
print(f'| level | picked ms / oracle ms ({len(sys.argv) - 1} splits) | regret | mean ratio (range) | best pick | within 5% | failing picks | picks that ran: ms / oracle ms (regret) |\n|---|---|---|---|---|---|---|---|')
for k, v in rows.items():
    ms, orc = sum(x['ms'] for x in v), sum(x['orc'] for x in v)
    print(f"| {k} | {ms:.0f} / {orc:.0f} | {100 * (ms / orc - 1):+.0f}% | x{np.mean([x['ratio'] for x in v]):.3f} ({min(x['ratio'] for x in v):.3f}-{max(x['ratio'] for x in v):.3f}) | {np.mean([x['best'] for x in v]):.1f}% | {np.mean([x['w5'] for x in v]):.1f}% | {sum(x['fail'] for x in v)} | {sum(x['rms'] for x in v):.0f} / {sum(x['rorc'] for x in v):.0f} ({100 * (sum(x['rms'] for x in v) / sum(x['rorc'] for x in v) - 1):+.0f}%) |")
