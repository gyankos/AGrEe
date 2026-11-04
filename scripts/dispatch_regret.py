#!/usr/bin/env python3
"""Regret of the dispatcher from bench_coo output: auto vs min(auto_join, auto_dense), measured on the same COO-in / COO-out pipeline.
usage: dispatch_regret.py bench.csv"""
import csv, sys, math, collections
rows = list(csv.DictReader(open(sys.argv[1])))
T, E, PLAN = {}, {}, {}
for r in rows:
    k = (r["workload"], float(r["density"]))
    if r["variant"] in ("auto", "auto_join", "auto_dense") and r["phase"] == "total":
        T[(k, r["variant"])] = float(r["median_ms"]); E[(k, r["variant"])] = float(r["err_u"] or 0)
    if r["variant"] == "auto_plan": PLAN[k] = r["phase"]
keys = sorted({k for k, _ in T})
print("%-8s %-6s %-12s %9s %9s %9s %7s  %s" % ("work", "dens", "chosen", "auto", "join", "dense", "regret", "err_u auto/join/dense"))
reg, right, tot, worst = [], 0, 0, (1, None)
for k in keys:
    a, j, d = T.get((k, "auto")), T.get((k, "auto_join")), T.get((k, "auto_dense"))
    cand = [x for x in (j, d) if x is not None]
    best = min(cand); r = a / best
    ch = PLAN.get(k, "?")
    ideal = "sparse_join" if j is not None and (d is None or j <= d) else "dense"
    ok = (ch == "sparse_join") == (ideal == "sparse_join") or r < 1.1
    reg.append(r); tot += 1; right += ok
    if r > worst[0]: worst = (r, k)
    print("%-8s %-6g %-12s %9.2f %9.2f %9s %7.2f  %.1f/%.1f/%s" % (k[0], k[1], ch, a, j, "%.2f" % d if d else "skip", r, E[(k, "auto")], E[(k, "auto_join")], "%.1f" % E[(k, "auto_dense")] if d else "-"))
g = math.exp(sum(math.log(x) for x in reg) / len(reg))
print("\ndecisions within 10%% of the best of the two: %d/%d   geo-mean regret %.3f   worst %.2f at %s" % (right, tot, g, worst[0], worst[1]))
