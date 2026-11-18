#!/usr/bin/env python3
"""The EXACT tensors of experiment 3 as a `tune_routes measure` case directory: manifest2.csv + <case>.o<k>.{dims,keys,vals}.npy (sparse operand, COO) / <case>.o<k>.npy (dense operand), symlinked to the files that
python/logds/AGREE/data_gen/gen_experiments.py --suite einsum wrote (experiments/tensors/<case>/). Operands the generator stored only dense but that the query treats as sparse (star: P2, P3) get their COO files written here, in the same format.
usage: make_exp3_cases.py --exp experiments --out exp3/cases"""
import argparse, csv, os
import numpy as np

EQ = {"spmm": ("bi,ih->bh", "SD", ["X", "W"]), "chain3": ("bi,ih,hk->bk", "SDD", ["X", "W1", "W2"]), "star": ("sbx,sby,sbz->s", "SSS", ["X", "P2", "P3"]), "batched": ("bik,bkj->bij", "SD", ["X", "D"])}

def link(src, dst):
    if os.path.lexists(dst): os.remove(dst)
    os.symlink(os.path.abspath(src), dst)

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--exp", required=True); ap.add_argument("--out", required=True); a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
    import yaml; cases = yaml.safe_load(open(os.path.join(a.exp, "einsum.yaml")))["cases"]; rows = []
    for c in cases:
        cid, wl = c["id"], c["attrs"]["workload"]; eq, roles, names = EQ[wl]; tdir = os.path.join(a.exp, c["tensors"])
        for k, (nm, role) in enumerate(zip(names, roles)):
            pre = os.path.join(a.out, f"{cid}.o{k}")
            if role == "D": link(os.path.join(tdir, nm + ".npy"), pre + ".npy"); continue
            if all(os.path.exists(os.path.join(tdir, f"{nm}.{s}.npy")) for s in ("dims", "keys", "vals")):
                for s in ("dims", "keys", "vals"): link(os.path.join(tdir, f"{nm}.{s}.npy"), f"{pre}.{s}.npy")
            else:      # sparse in the query, stored dense by the generator: COO from the dense array (row-major keys, like gen_experiments)
                arr = np.load(os.path.join(tdir, nm + ".npy")); keys = np.flatnonzero(arr.reshape(-1)).astype(np.int64)
                for s, v in (("dims", np.array(arr.shape, np.int64)), ("keys", keys), ("vals", arr.reshape(-1)[keys].astype(np.float32))):
                    if os.path.lexists(f"{pre}.{s}.npy"): os.remove(f"{pre}.{s}.npy")
                    np.save(f"{pre}.{s}.npy", v)
        rows.append([cid, wl, eq, len(roles), c["attrs"]["n"], 0, c["attrs"]["density"], 0, 0, roles, "dense"])
    with open(os.path.join(a.out, "manifest2.csv"), "w", newline="") as f:
        w = csv.writer(f); w.writerow(["case", "family", "eq", "rank", "n", "numel", "density", "nnz", "R", "roles", "delivery"]); w.writerows(rows)
    print(f"{len(rows)} cases -> {a.out}")

if __name__ == "__main__": main()
