#!/usr/bin/env python3
"""Within-run comparison of the C++ engines with and without the learned prior (all engines of a row come from ONE interleaved run, so machine drift cancels).
usage: compare_prior.py DIR/all.csv > table.md
Rows are (suite, case, phase). Engines: auto, auto+prior, auto+bound, auto+bound+prior, auto+bound+open, auto+bound+open+prior.
  ratio = time(without prior) / time(with prior)  (> 1: the prior is faster); geometric mean per group; wins/losses counted beyond +-5 % (the run-to-run jitter).
  regret = time / min over the engines of the row - 1 (mean over the group)."""
import csv, sys, math, statistics as st, collections
D = collections.defaultdict(list); attrs = {}
for r in csv.DictReader(open(sys.argv[1])):
    if not r["impl"].startswith("logds"): continue
    D[(r["suite"], r["case"], r["phase"], r["engine"].replace("+bound+bound", "+bound"))].append(float(r["median_ms"])); attrs[(r["suite"], r["case"])] = r["attrs"]
rows = collections.defaultdict(dict)
for (s, c, ph, e), v in D.items(): rows[(s, c, ph)][e] = st.median(v)
def group(s, c):
    a = dict(x.split("=") for x in attrs[(s, c)].split(";") if "=" in x)
    return a.get("workload", c) if s == "einsum_sparse" else "sweep:" + a.get("sweep", "?").split("+")[0]
def gm(x): return math.exp(sum(math.log(v) for v in x) / len(x)) if x else float("nan")
PAIRS = [("auto", "auto+prior"), ("auto+bound", "auto+bound+prior"), ("auto+bound+open", "auto+bound+open+prior")]
print("| suite | group | rows | " + " | ".join(f"{a} / {b}" for a, b in PAIRS) + " | best engine of the run (most often) |\n|---|---|---|" + "---|" * (len(PAIRS) + 1))
G = collections.defaultdict(list)
for k, e in rows.items(): G[(k[0], group(k[0], k[1]))].append(e)
tot = collections.defaultdict(list)
for (s, g), L in sorted(G.items()):
    cells = []
    for a, b in PAIRS:
        r = [e[a] / e[b] for e in L if a in e and b in e]
        for x in r: tot[(a, b)].append(x)
        cells.append(f"{gm(r):.2f}x ({sum(x > 1.05 for x in r)}+/{sum(x < 0.95 for x in r)}-)" if r else "-")
    best = collections.Counter(min(e, key=e.get) for e in L if e).most_common(1)[0][0]
    print(f"| {s} | {g} | {len(L)} | " + " | ".join(cells) + f" | {best} |")
print("\n**All rows**: " + "; ".join(f"{a} / {b} = {gm(tot[(a, b)]):.2f}x ({sum(x > 1.05 for x in tot[(a, b)])} faster, {sum(x < 0.95 for x in tot[(a, b)])} slower, {len(tot[(a, b)])} rows)" for a, b in PAIRS))
eng = collections.defaultdict(list)
for e in rows.values():
    m = min(e.values())
    for k, v in e.items(): eng[k].append(v / m - 1)
print("\n| engine | mean regret vs best engine of the row | max |\n|---|---|---|")
for k, v in sorted(eng.items()): print(f"| {k} | {100 * st.mean(v):.0f}% | {100 * max(v):.0f}% |")
