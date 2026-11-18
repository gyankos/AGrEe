#!/usr/bin/env python3
"""Summarise a merged results CSV (scripts/run_experiments.sh -> all.csv): per suite / case / phase the best PyTorch row against every C++ (impl, engine) row (medians over
repetitions), the ratio C++/PyTorch (< 1: C++ faster) and a precision flag. Rows whose err_out / err_grad exceed --tol are listed first: a time without matching numbers does not count.

    compare_results.py all.csv [--tol 1e-3] [--pyvariants eager,script,...] [--csv table.csv]
`--pyvariants` restricts the PyTorch variants that count as "best" (default: all except *_pre, which hold a pre-converted sparse tensor the C++ tape cannot be given yet).
"""
import argparse, csv, collections, statistics as st

ap = argparse.ArgumentParser(); ap.add_argument("csv"); ap.add_argument("--tol", type=float, default=1e-3); ap.add_argument("--pyvariants", default=""); ap.add_argument("--csv-out", default="")
a = ap.parse_args()
rows = list(csv.DictReader(open(a.csv)))
bad = [r for r in rows if any(r[k] not in ("", "nan") and float(r[k]) > a.tol for k in ("err_out", "err_grad"))]
for r in bad[:20]: print(f"PRECISION {r['suite']} {r['case']} {r['impl']}/{r['variant']}/{r['engine']}: err_out {r['err_out']} err_grad {r['err_grad']}")
g = collections.defaultdict(list)
for r in rows: g[(r["suite"], r["case"], r["phase"], r["impl"], r["variant"], r["engine"])].append(float(r["median_ms"]))
med = {k: st.median(v) for k, v in g.items()}
allowed = set(a.pyvariants.split(",")) if a.pyvariants else None
by = collections.defaultdict(lambda: {"py": {}, "cpp": {}})
for (su, ca, ph, im, va, en), t in med.items():
    if im == "pytorch":
        if (allowed and va not in allowed) or (not allowed and va.endswith("_pre")): continue
        by[(su, ca, ph)]["py"][va] = t
    else: by[(su, ca, ph)]["cpp"][f"{im}/{en}"] = t
out, wins = [], collections.Counter()
for (su, ca, ph), d in sorted(by.items()):
    if not d["py"] or not d["cpp"]: continue
    pv = min(d["py"], key=d["py"].get); cb = min(d["cpp"], key=d["cpp"].get)
    out.append(dict(suite=su, case=ca, phase=ph, py_best=pv, py_ms=d["py"][pv], cpp_best=cb, cpp_ms=d["cpp"][cb], ratio=d["cpp"][cb] / d["py"][pv],
                    **{k: d["cpp"].get(k, "") for k in sorted({x for v in by.values() for x in v["cpp"]})}))
    wins[(su, ph, out[-1]["ratio"] < 1)] += 1
for (su, ph, w), n in sorted(wins.items()): print(f"{su:24s} {ph:8s} C++ {'faster' if w else 'slower'} at {n}")
for su in sorted({r['suite'] for r in out}):
    for ph in ("fwd", "fwd_bwd"):
        R = [r for r in out if r["suite"] == su and r["phase"] == ph]
        if R: print(f"{su:24s} {ph:8s} sum ms: python best {sum(r['py_ms'] for r in R):9.2f}   C++ best {sum(r['cpp_ms'] for r in R):9.2f}   worst ratio {max(r['ratio'] for r in R):.2f} ({max(R, key=lambda r: r['ratio'])['case']})")
if a.csv_out and out:
    with open(a.csv_out, "w", newline="") as fh: w = csv.DictWriter(fh, out[0].keys()); w.writeheader(); w.writerows(out)
