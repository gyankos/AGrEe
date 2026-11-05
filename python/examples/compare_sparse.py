#!/usr/bin/env python3
"""Join the C++ sweeps (bench_engine CSVs, legacy/auto engines) with the PyTorch ones (bench_sparse_pytorch.py): median over repetitions, spread, ratios.
    compare_sparse.py --py py_sparse.csv --cpp cpp_1.csv cpp_2.csv cpp_3.csv [--out table.csv]
ratio < 1: the C++ side is faster than the best PyTorch variant. 'spread' = (max-min)/median over the repetitions of the quantity it follows."""
import argparse, csv, collections, statistics as st

ap = argparse.ArgumentParser(); ap.add_argument("--py", required=True); ap.add_argument("--cpp", nargs="+", required=True); ap.add_argument("--out", default="")
ap.add_argument('--all-variants', action='store_true', help='also count PyTorch variants fed a pre-converted sparse tensor'); a = ap.parse_args(); FAIR = not a.all_variants
py = collections.defaultdict(lambda: collections.defaultdict(list))
for r in csv.DictReader(open(a.py)): py[(r["workload"], int(r["n"]), float(r["density"]), r["phase"])][r["variant"]].append(float(r["median_ms"]))
cpp = collections.defaultdict(lambda: collections.defaultdict(list))
for f in a.cpp:
    for r in csv.DictReader(open(f)): cpp[(r["workload"], int(r["n"]), float(r["density"]), r["phase"])][r["engine"]].append(float(r["median_ms"]))
def med(v): return st.median(v)
def spr(v): return (max(v) - min(v)) / med(v) if len(v) > 1 else 0.0
rows = []
for k in sorted(cpp):
    if k not in py: continue
    pv = {v: med(x) for v, x in py[k].items()}
    if not pv: continue
    fair = {v: t for v, t in pv.items() if not (v.startswith("sparse_") and not v.endswith("_conv"))}   # the operand arrives dense (as in the C++ tape): variants that hold a pre-converted sparse tensor are excluded
    pf = min(fair, key=fair.get)
    pb = pf if FAIR else min(pv, key=pv.get)
    c = {e: med(x) for e, x in cpp[k].items()}
    best_e = min(c, key=c.get)
    rows.append(dict(workload=k[0], n=k[1], density=k[2], phase=k[3], py_best=pb, py_ms=round(pv[pb], 3), py_spread=round(spr(py[k][pb]), 2),
                     cpp_legacy_ms=round(c["legacy"], 3), cpp_auto_ms=round(c["auto"], 3), cpp_best=best_e, cpp_best_ms=round(c[best_e], 3), cpp_spread=round(spr(cpp[k][best_e]), 2),
                     ratio_best=round(c[best_e] / pv[pb], 3), ratio_legacy=round(c["legacy"] / pv[pb], 3), ratio_auto=round(c["auto"] / pv[pb], 3)))
if a.out:
    with open(a.out, "w", newline="") as fh: w = csv.DictWriter(fh, rows[0].keys()); w.writeheader(); w.writerows(rows)
for ph in ("fwd", "fwd_bwd"):
    R = [r for r in rows if r["phase"] == ph]
    print(f"== {ph}: {len(R)} points; C++ best-of-engines faster than best PyTorch at {sum(r['ratio_best'] < 1 for r in R)}; legacy at {sum(r['ratio_legacy'] < 1 for r in R)}; auto at {sum(r['ratio_auto'] < 1 for r in R)}")
    print(f"   sum ms: python-best {sum(r['py_ms'] for r in R):.1f}  legacy {sum(r['cpp_legacy_ms'] for r in R):.1f}  auto {sum(r['cpp_auto_ms'] for r in R):.1f}")
    for r in R:
        if r["ratio_best"] >= 1 or r["ratio_best"] > 0.9: print(f"   {r['workload']:8s} n={r['n']:<5d} d={r['density']:<6g} py {r['py_best']:<13s} {r['py_ms']:>8.3f} (±{r['py_spread']:.2f})  cpp {r['cpp_best']:<6s} {r['cpp_best_ms']:>8.3f} (±{r['cpp_spread']:.2f})  x{r['ratio_best']:.2f}")
