#!/usr/bin/env python3
"""Tensor inventory of generated experiments: one row per (suite, case, tensor): rank, dims, numel, nnz, density, role.
    tensor_table.py EXP_DIR OUT.csv [OUT.md]"""
import csv, os, sys, yaml, numpy as np
exp, out = sys.argv[1], sys.argv[2]
rows, cache = [], {}
def stat(f):
    r = os.path.realpath(f)
    if r not in cache:
        a = np.load(r, mmap_mode="r"); nnz = int(np.count_nonzero(a)); cache[r] = (list(a.shape), int(a.size), nnz)
    return cache[r]
for suite in ("jit", "jit_memory", "einsum"):
    cfg = yaml.safe_load(open(os.path.join(exp, suite + ".yaml")))
    for c in cfg["cases"]:
        mp = yaml.safe_load(open(os.path.join(exp, c["model"]))); td = os.path.join(exp, c["tensors"])
        role = {i["name"]: "input" for i in mp["inputs"]}
        role.update({p["name"]: ("parameter" if p.get("requires_grad", True) else "constant") for p in mp["parameters"] if "init" not in p})
        for n, r in role.items():
            f = os.path.join(td, n + ".npy")
            if not os.path.exists(f): continue
            sh, numel, nnz = stat(f)
            rows.append(dict(suite=suite, case=c["id"], tensor=n, role=r, rank=len(sh), dims="x".join(map(str, sh)), numel=numel, nnz=nnz, density=f"{nnz / numel:.4g}"))
with open(out, "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
if len(sys.argv) > 3:
    L = ["| suite | case | tensor | role | rank | dims | nnz | density |", "|---|---|---|---|---|---|---|---|"]
    for r in rows:
        if r["suite"] == "jit" and r["tensor"] not in ("X",) : continue          # the weights of jit are the same files as jit_memory's: listed below as groups
        if r["suite"] == "jit_memory" and r["tensor"] not in ("X", "P"): continue
        L.append(f"| {r['suite']} | {r['case']} | {r['tensor']} | {r['role']} | {r['rank']} | {r['dims']} | {r['nnz']} | {r['density']} |")
    open(sys.argv[3], "w").write("\n".join(L) + "\n")
print(len(rows), "tensor rows")
