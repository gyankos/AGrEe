#!/usr/bin/env python3
"""PyTorch side of the einsum benchmark (same workloads, sizes and densities as src/examples/bench_einsum.cpp).

    python bench_einsum.py --threads 1 --min-time 0.15 --csv pytorch_einsum.csv [--scale 1.0] [--only matmul,star]

Variants (all CPU, float32, median of repeated steps after warm-up):
  eager        torch.einsum on dense tensors, forward / forward + backward (sum().backward())
  script       the same function through torch.jit.script
  sparse_coo   torch.sparse (COO, pre-converted; conversion NOT timed) for the workloads PyTorch can express with sparse matmul
               (matmul, batched, chain3, ttm). It is the strongest sparse baseline PyTorch offers; star / triangle / mttkrp / outer2 have none.
Roles as in the C++ driver: D = data input (sparse, no grad), P = dense parameter, S = sparse-valued parameter.
"""
import argparse
import csv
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
    ("outer2", "ab,cd->abcd", ["ab", "cd"], "DD", dict(a=int(48 * sc), b=int(48 * sc), c=int(48 * sc), d=int(48 * sc))),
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
        if len(t) >= 400:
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
    ap.add_argument("--csv", default="pytorch_einsum.csv")
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    rows = []
    for name, eq, labels, roles, size in WORKLOADS(a.scale):
        if a.only and name not in a.only:
            continue
        for d in [float(x) for x in a.densities.split(",")]:
            ts = []
            for k, (lab, role) in enumerate(zip(labels, roles)):
                t = make([size[c] for c in lab], 1.0 if role == "P" else d, 1000 + 31 * k)
                if role != "D":
                    t.requires_grad_(True)
                ts.append(t)
            has_grad = any(r != "D" for r in roles)

            def fwd_eager():
                with torch.no_grad():
                    return torch.einsum(eq, ts)

            def fb_eager():
                for t in ts:
                    t.grad = None
                torch.einsum(eq, ts).sum().backward()

            variants = [("eager", fwd_eager, fb_eager)]
            src = f"def f({', '.join(f'x{i}' for i in range(len(ts)))}):\n    return torch.einsum('{eq}', [{', '.join(f'x{i}' for i in range(len(ts)))}])\n"
            try:
                import tempfile
                import importlib.util
                import os
                with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False) as fh:
                    fh.write("import torch\nfrom typing import List\n" + src.replace("def f(" + ", ".join(f"x{i}" for i in range(len(ts))) + "):", "def f(" + ", ".join(f"x{i}: torch.Tensor" for i in range(len(ts))) + ") -> torch.Tensor:"))
                spec = importlib.util.spec_from_file_location("einsum_script_mod", fh.name)
                mod = importlib.util.module_from_spec(spec)
                spec.loader.exec_module(mod)
                sf = torch.jit.script(mod.f)

                def fwd_s():
                    with torch.no_grad():
                        return sf(*ts)

                def fb_s():
                    for t in ts:
                        t.grad = None
                    sf(*ts).sum().backward()

                variants.append(("script", fwd_s, fb_s))
                os.unlink(fh.name)
            except Exception as e:  # noqa: BLE001
                print("script variant skipped:", e)

            # strongest sparse baseline PyTorch offers (pre-converted COO, conversion not timed)
            sp = None
            if name in ("matmul", "batched", "chain3", "ttm"):
                X = ts[0].detach()
                Xs = X.reshape(-1, X.shape[-1]).to_sparse() if name in ("matmul", "chain3", "ttm") else X.to_sparse()
                if name == "matmul":
                    sp = (lambda: torch.sparse.mm(Xs, ts[1]),)
                elif name == "chain3":
                    sp = (lambda: torch.sparse.mm(Xs, ts[1]) @ ts[2],)
                elif name == "ttm":
                    sp = (lambda: torch.sparse.mm(Xs, ts[1]),)
                else:
                    sp = (lambda: torch.bmm(Xs, ts[1]),)
                f1 = sp[0]

                def fwd_sp():
                    with torch.no_grad():
                        return f1()

                def fb_sp():
                    for t in ts:
                        t.grad = None
                    f1().sum().backward()

                variants.append(("sparse_coo", fwd_sp, fb_sp))
            for vname, ff, fb in variants:
                m, mn, n = measure(ff, a.min_time)
                rows.append([name, eq, d, "pytorch", vname, "native", "fwd", a.threads, n, m, mn, "n/a", 0])
                if has_grad:
                    m, mn, n = measure(fb, a.min_time)
                    rows.append([name, eq, d, "pytorch", vname, "native", "fwd_bwd", a.threads, n, m, mn, "n/a", 0])
            print(name, d, "done", flush=True)
    with open(a.csv, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["workload", "eq", "density", "engine", "variant", "mode", "phase", "threads", "reps", "median_ms", "min_ms", "path", "check_err"])
        w.writerows(rows)


if __name__ == "__main__":
    main()
