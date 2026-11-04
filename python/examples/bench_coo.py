#!/usr/bin/env python3
"""PyTorch side of bench_coo (same workloads / sizes / densities as src/examples/bench_coo.cpp).

    python bench_coo.py --threads 1 --min-time 0.15 --csv pytorch_coo.csv [--scale 1.0] [--only matmul,star]

Rows (CPU, float32, median of repeated runs):
  dense_einsum        torch.einsum on dense tensors                       -> the real PyTorch baseline (the only einsum PyTorch supports)
  densify_einsum      sparse COO -> to_dense() inside the timed call, then torch.einsum
  coo_ingest          torch.sparse_coo_tensor(indices, values).coalesce() from unsorted triplets (compare with the C++ ingest rows)
  sparse_coo_einsum   torch.einsum with a sparse COO operand        -> reported as `unsupported` with the exact PyTorch error
  sparse_csr_einsum   same with CSR                                 -> `unsupported`
  sparse_mm           torch.sparse.mm / bmm, pre-converted COO, only where the equation IS a (batched) matmul (matmul, batched)
"""
import argparse
import csv
import numpy as np
import statistics
import time

import torch

WORKLOADS = lambda sc: [
    ("matmul", "bi,ij->bj", ["bi", "ij"], "DP", dict(b=int(2048 * sc), i=int(512 * sc), j=int(256 * sc))),
    ("batched", "bij,bjk->bik", ["bij", "bjk"], "DP", dict(b=int(32 * sc), i=64, j=64, k=64)),
    ("chain3", "bi,ia,ac->bc", ["bi", "ia", "ac"], "DPP", dict(b=int(1024 * sc), i=int(512 * sc), a=64, c=64)),
    ("star", "sa,sb,sc->s", ["sa", "sb", "sc"], "DSS", dict(s=int(4096 * sc), a=64, b=64, c=64)),
    ("triangle", "ij,jk,ki->", ["ij", "jk", "ki"], "SSS", dict(i=int(500 * sc), j=int(500 * sc), k=int(500 * sc))),
    ("mttkrp", "ijk,jr,kr->ir", ["ijk", "jr", "kr"], "DPP", dict(i=int(128 * sc), j=int(128 * sc), k=int(128 * sc), r=32)),
    ("ttm", "abc,cd->abd", ["abc", "cd"], "DP", dict(a=int(96 * sc), b=int(96 * sc), c=int(96 * sc), d=32)),
    ("outer2", "ab,cd->abcd", ["ab", "cd"], "SS", dict(a=int(48 * sc), b=int(48 * sc), c=int(48 * sc), d=int(48 * sc))),
]


def measure(f, min_time):
    for _ in range(2):
        f()
    t = []
    start = time.perf_counter()
    while len(t) < 5 or time.perf_counter() - start < min_time:
        a = time.perf_counter()
        f()
        t.append((time.perf_counter() - a) * 1e3)
        if len(t) >= 300:
            break
    return statistics.median(t), min(t), len(t)


def make(shape, density, seed):
    g = torch.Generator().manual_seed(seed)
    v = torch.rand(shape, generator=g) * 2 - 1
    m = torch.rand(shape, generator=g) < density
    return torch.where(m, v, torch.zeros_like(v))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--min-time", type=float, default=0.15)
    ap.add_argument("--scale", type=float, default=1.0)
    ap.add_argument("--only", default="")
    ap.add_argument("--densities", default="1,0.3,0.1,0.03,0.01,0.003")
    ap.add_argument("--csv", default="pytorch_coo.csv")
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    dens = [float(x) for x in a.densities.split(",")]
    only = set(filter(None, a.only.split(",")))
    f = open(a.csv, "w", newline="")
    w = csv.writer(f)
    w.writerow(["workload", "eq", "density", "engine", "variant", "phase", "threads", "reps", "median_ms", "min_ms", "out_nnz", "check_err", "err_u"])

    def row(name, eq, d, var, ph, t, nnz=0, err=0.0, err_u=""):
        w.writerow([name, eq, d, "torch", var, ph, a.threads, t[2], f"{t[0]:.6f}", f"{t[1]:.6f}", nnz, err, err_u])
        f.flush()

    def unsupported(name, eq, d, var, msg):
        w.writerow([name, eq, d, "torch", var, "total", a.threads, 0, "unsupported", "unsupported", 0, msg.replace("\n", " ")[:120], ""])
        f.flush()

    for name, eq, labels, roles, size in WORKLOADS(a.scale):
        if only and name not in only:
            continue
        for d in dens:
            ts = []
            for k, lab in enumerate(labels):
                ts.append(make([size[c] for c in lab], 1.0 if roles[k] == "P" else d, 1000 + 31 * k))
            sp_idx = [k for k in range(len(labels)) if roles[k] != "P"]
            ref = torch.einsum(eq, *ts)
            # exact reference in float64 (value and sum of |terms|); err_u = max |got - exact| / (u * sum|terms|), u = 2^-24
            xs = [t.double().numpy() for t in ts]
            ex = np.einsum(eq, *xs, optimize=True)
            asum = np.einsum(eq, *[np.abs(x) for x in xs], optimize=True)
            u = 2.0 ** -24

            def err_u(got):
                g = got.double().numpy() if hasattr(got, "double") else np.asarray(got, dtype=np.float64)
                e = np.abs(g - ex)
                ok = asum > 0
                return float(np.max(e[ok] / (u * asum[ok]))) if ok.any() else 0.0

            row(name, eq, d, "dense_einsum", "total", measure(lambda: torch.einsum(eq, *ts), a.min_time), ref.numel(), 0.0, err_u(ref))
            coos = {k: ts[k].to_sparse() for k in sp_idx}
            row(name, eq, d, "densify_einsum", "total", measure(lambda: torch.einsum(eq, *[coos[k].to_dense() if k in coos else ts[k] for k in range(len(ts))]), a.min_time), ref.numel())
            # ingest from unsorted triplets
            trip = {}
            for k in sp_idx:
                c = coos[k].coalesce()
                perm = torch.randperm(c.indices().shape[1], generator=torch.Generator().manual_seed(7))
                trip[k] = (c.indices()[:, perm].clone(), c.values()[perm].clone(), list(ts[k].shape))
            row(name, eq, d, "coo_ingest", "ingest", measure(lambda: [torch.sparse_coo_tensor(i, v, s).coalesce() for (i, v, s) in trip.values()], a.min_time), sum(v[1].numel() for v in trip.values()))
            # sparse einsum: measured, not assumed
            for var, conv in (("sparse_coo_einsum", lambda t: t.to_sparse()), ("sparse_csr_einsum", lambda t: t.to_sparse_csr() if t.dim() == 2 else None)):
                try:
                    args = []
                    for k in range(len(ts)):
                        if k in coos:
                            c = conv(ts[k])
                            if c is None:
                                raise RuntimeError("CSR needs rank 2")
                            args.append(c)
                        else:
                            args.append(ts[k])
                    torch.einsum(eq, *args)
                    unsupported(name, eq, d, var, "SUPPORTED?? (unexpected)")
                except Exception as e:  # noqa: BLE001 - the message is the result
                    unsupported(name, eq, d, var, f"{type(e).__name__}: {e}")
            # sparse.mm where the equation is a matmul
            if name == "matmul":
                A, B = coos[0], ts[1]
                try:
                    r = torch.sparse.mm(A, B)
                    err = float((r - ref).abs().max() / max(1.0, float(ref.abs().max())))
                    row(name, eq, d, "sparse_mm", "total", measure(lambda: torch.sparse.mm(A, B), a.min_time), r.numel(), err, err_u(r))
                except Exception as e:  # noqa: BLE001
                    unsupported(name, eq, d, "sparse_mm", f"{type(e).__name__}: {e}")
            print(name, d, "done", flush=True)
    f.close()


if __name__ == "__main__":
    main()
