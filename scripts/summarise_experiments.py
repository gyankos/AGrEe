#!/usr/bin/env python3
"""Per-group speed-up and regret tables of the three experiments, all engines.   summarise_experiments.py DIR [DIR ...] > summary.md
Reads DIR/all.csv of each directory (rows are merged; the median over repetitions is used; a row's engines must come from one interleaved run). Rows are (suite, case, phase).
C++ engines (column `engine`): legacy | auto-cold (compiled-in models, no feedback) | auto (warm: full engine) | auto+bound (warm, sparse inputs bound as COO).
Python: fair = variants that convert dense data inside the timing (or are dense); pre = torch sparse tensors built OUTSIDE the timing.
  speed-up        = reference / engine, geometric mean over the group (> 1: C++ faster)
  regret (auto)   = auto / min(legacy, auto-cold, auto) - 1 : what the full engine costs against the best dense-input C++ engine for that row (auto+bound needs sparse input data, so it is not an alternative for the same input)
  regret vs all   = auto / min(all C++ engines, python fair) - 1   : against everything available without pre-built sparse tensors"""
import csv, sys, math, statistics as st, collections
D = collections.defaultdict(list); attrs = {}
for d in sys.argv[1:]:
    for r in csv.DictReader(open(d + "/all.csv")):
        k = (r["suite"], r["case"], r["phase"], r["impl"], r["variant"], r["engine"]); D[k].append(float(r["median_ms"])); attrs[(r["suite"], r["case"])] = r["attrs"]
def group(suite, case):
    a = dict(x.split("=") for x in attrs[(suite, case)].split(";") if "=" in x)
    return a.get("workload", case) if suite == "einsum_sparse" else "sweep:" + a.get("sweep", "?").split("+")[0]
def gm(x): return math.exp(sum(math.log(v) for v in x) / len(x)) if x else float("nan")
ENG = ["legacy", "auto-cold", "auto", "auto+bound"]
rows_by = collections.defaultdict(lambda: collections.defaultdict(dict))   # impl -> (suite,case,phase) -> engine/python -> ms
py = collections.defaultdict(dict)
for (s, c, ph, impl, var, eng), v in D.items():
    m = st.median(v)
    if impl == "pytorch": py[(s, c, ph)][var] = m
    elif impl.startswith("logds"): rows_by[impl][(s, c, ph)][eng.replace("+bound+bound", "+bound")] = m
for impl in sorted(rows_by):
    print(f"\n## C++ backend {impl}\n")
    print("| suite | group | rows | " + " | ".join(f"{e} vs py fair" for e in ENG) + " | auto vs py pre | auto vs legacy | regret auto vs best C++ (mean/max) | regret auto vs all (mean/max) | auto wins vs py fair | sum auto ms | sum py fair ms |")
    print("|---|---|---|" + "---|" * (len(ENG) + 7))
    G = collections.defaultdict(list)
    for key, eng in rows_by[impl].items():
        if "auto" not in eng or "legacy" not in eng or key not in py: continue
        fair = [v for n, v in py[key].items() if not n.endswith("_pre")]
        if not fair: continue
        G[(key[0], group(key[0], key[1]))].append((eng, min(fair), min(py[key].values())))
    for (s, g), L in sorted(G.items()):
        def sp(e):
            x = [f / en[e] for en, f, _ in L if e in en]; return f"{gm(x):.2f}x" if x else "-"
        best = [min(v for e, v in en.items() if e in ("legacy", "auto-cold", "auto")) for en, f, b in L]; au = [en["auto"] for en, f, b in L]
        rc = [a / b - 1 for a, b in zip(au, best)]; ra = [a / min(b, f) - 1 for a, b, (en, f, _) in zip(au, best, L)]
        print(f"| {s} | {g} | {len(L)} | " + " | ".join(sp(e) for e in ENG) + f" | {gm([b / en['auto'] for en, f, b in L]):.2f}x | {gm([en['legacy'] / en['auto'] for en, f, b in L]):.2f}x | "
              f"{100*st.mean(rc):.1f}% / {100*max(rc):.1f}% | {100*st.mean(ra):.1f}% / {100*max(ra):.1f}% | {sum(a <= f for a, (en, f, _) in zip(au, L))}/{len(L)} | {sum(au):.1f} | {sum(f for _, f, _ in L):.1f} |")

# ---- single-node einsum suite per workload x phase, std backend: the questions "are star / chain3 / spmm / batched solved?" ----
impl = "logds-std"; print("\n## einsum suite, std: per workload and phase (geometric mean over its 9 points; > 1 = C++ faster)\n")
print("| workload | phase | legacy vs py fair | auto vs py fair | auto vs py pre | auto+bound vs py pre | auto vs legacy | points where auto > 1.1x slower than py fair |")
print("|---|---|---|---|---|---|---|---|")
W = collections.defaultdict(list)
for key, eng in rows_by[impl].items():
    if key[0] == "einsum_sparse" and key in py and "auto" in eng and "auto+bound" in eng:
        fair = [v for n, v in py[key].items() if not n.endswith("_pre")]; W[(group(*key[:2]), key[2])].append((eng, min(fair), min(py[key].values()), key[1]))
for (wl, ph), L in sorted(W.items()):
    bad = [c.split("_", 1)[1] for en, f, b, c in L if en["auto"] > 1.1 * f]
    print(f"| {wl} | {ph} | {gm([f/en['legacy'] for en,f,b,c in L]):.2f}x | {gm([f/en['auto'] for en,f,b,c in L]):.2f}x | {gm([b/en['auto'] for en,f,b,c in L]):.2f}x | {gm([b/en['auto+bound'] for en,f,b,c in L]):.2f}x | {gm([en['legacy']/en['auto'] for en,f,b,c in L]):.2f}x | {', '.join(bad) or '-'} |")
