#!/usr/bin/env python3
"""The route-timing queries of experiment 3 (1d): the 36 cases of python/logds/AGREE/data_gen/gen_experiments.py --suite einsum, with EXACTLY their shapes (gen_experiments.einsum_tensors) and densities,
as tune_routes `add-eq` queries (forward einsum; --backward 1 also times the gradient einsum of every operand). Output: queries.tsv  (idx, case_id, workload, n, density, name, equation, specs...)."""
import argparse, csv, itertools

def grid(quick=False):
    g = [(w, n, d) for n in ((512, 2048) if quick else (512, 2048, 8192)) for d in (0.1, 0.01, 0.001) for w in ("spmm", "chain3")]
    g += [("star", n, d) for n in ((64, 512) if quick else (64, 512, 4096)) for d in (0.3, 0.1, 0.01)]
    g += [("batched", n, d) for n in ((64, 256) if quick else (64, 256, 1024)) for d in (0.1, 0.01, 0.001)]
    return g

def query(wl, n, d):
    S = lambda dims: "S:" + "x".join(map(str, dims)) + f":{d:g}"; D = lambda dims: "D:" + "x".join(map(str, dims))
    if wl == "spmm":    return "bi,ih->bh", [S((1024, n)), D((n, 64))]
    if wl == "chain3":  return "bi,ih,hk->bk", [S((1024, n)), D((n, 64)), D((64, 32))]
    if wl == "star":    return "sbx,sby,sbz->s", [S((n, 8, 16)), S((n, 8, 16)), S((n, 8, 16))]
    return "bik,bkj->bij", [S((8, n, 128)), D((8, 128, 32))]

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("out"); ap.add_argument("--quick", action="store_true"); a = ap.parse_args()
    with open(a.out, "w", newline="") as f:
        w = csv.writer(f, delimiter="\t")
        for i, (wl, n, d) in enumerate(grid(a.quick)):
            eq, specs = query(wl, n, d); name = "eq|" + eq.replace(",", "+") + "|" + "&".join(specs)    # same naming as gen_structural_dataset: the structure is derivable from the name
            w.writerow([i, f"{wl}_n{n}_d{d:g}", wl, n, d, name, eq] + specs)
    print(f"{len(grid(a.quick))} queries -> {a.out}")

if __name__ == "__main__": main()
