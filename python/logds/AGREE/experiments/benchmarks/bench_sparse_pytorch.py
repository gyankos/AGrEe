#!/usr/bin/env python3
"""PyTorch side of the sparse-tensor experiments: the same four workloads as src/examples/bench_engine.cpp (spmm, chain3, star, batched),
same shapes and densities, forward and forward+backward, one thread. Variants: dense torch.einsum (the sparse operand held dense) and
torch.sparse (COO operand, torch.sparse.mm / bmm / sum). The tensors are drawn like the C++ ones (values uniform in [-1,1] at the given density; dense parameters
normal), not bit-identical - the cost does not depend on the values.

    taskset -c 0 python bench_sparse_pytorch.py --csv py_sparse.csv [--reps 3] [--min-time 0.25]

CSV: workload,n,density,variant,phase,rep,median_ms
"""
import argparse, csv, sys, time
import torch

torch.set_num_threads(1)


def sparse_t(shape, density, gen):
    m = torch.rand(shape, generator=gen) < density
    return (torch.rand(shape, generator=gen) * 2 - 1) * m


def timeit(f, min_time):
    f(); f()
    ts, tot = [], 0.0
    while tot < min_time or len(ts) < 5:
        t0 = time.perf_counter(); f(); dt = time.perf_counter() - t0
        ts.append(dt * 1e3); tot += dt
        if len(ts) > 2000: break
    ts.sort()
    return ts[len(ts) // 2]


def cases(wl, n, d, gen):
    """-> {variant: (forward(), params)}"""
    out = {}
    if wl == "spmm":
        Bt, I, H = 1024, n, 64
        X = sparse_t((Bt, I), d, gen); W = (torch.randn(I, H, generator=gen) * 0.05).requires_grad_()
        out["dense_einsum"] = (lambda: torch.einsum("bi,ih->bh", X, W), [W])
        Xs = X.to_sparse()
        out["sparse_mm"] = (lambda: torch.sparse.mm(Xs, W), [W])
        Xc = X.to_sparse_csr()
        out["sparse_csr"] = (lambda: torch.sparse.mm(Xc, W), [W])
        out["sparse_mm_conv"] = (lambda: torch.sparse.mm(X.to_sparse(), W), [W])   # the operand arrives dense (as in the C++ tape): conversion is inside the timing
        out["sparse_csr_conv"] = (lambda: torch.sparse.mm(X.to_sparse_csr(), W), [W])
    elif wl == "chain3":
        Bt, I, H, K = 1024, n, 64, 32
        X = sparse_t((Bt, I), d, gen); W1 = (torch.randn(I, H, generator=gen) * 0.05).requires_grad_(); W2 = (torch.randn(H, K, generator=gen) * 0.1).requires_grad_()
        out["dense_einsum"] = (lambda: torch.einsum("bi,ih,hk->bk", X, W1, W2), [W1, W2])
        out["dense_einsum_opt"] = (lambda: torch.einsum("bi,ih,hk->bk", X, W1, W2, optimize=True) if False else torch.einsum("bi,ih->bh", X, W1) @ W2, [W1, W2])
        Xs = X.to_sparse()
        out["sparse_mm"] = (lambda: torch.sparse.mm(Xs, W1) @ W2, [W1, W2])
        out["sparse_mm_conv"] = (lambda: torch.sparse.mm(X.to_sparse(), W1) @ W2, [W1, W2])
    elif wl == "star":
        S, Bd, Xd = n, 8, 16
        X = sparse_t((S, Bd, Xd), d, gen); P2 = sparse_t((S, Bd, Xd), d, gen).requires_grad_(); P3 = sparse_t((S, Bd, Xd), d, gen).requires_grad_()
        out["dense_einsum"] = (lambda: torch.einsum("sbx,sby,sbz->s", X, P2, P3), [P2, P3])
        out["dense_sum_prod"] = (lambda: (X.sum(2) * P2.sum(2) * P3.sum(2)).sum(1), [P2, P3])   # b is shared by the three operands: sum_b (sum_x X)(sum_y P2)(sum_z P3)
        Xs = X.to_sparse()
        out["sparse_sum"] = (lambda: (torch.sparse.sum(Xs, dim=2).to_dense() * P2.sum(2) * P3.sum(2)).sum(1), [P2, P3])
        out["sparse_sum_conv"] = (lambda: (torch.sparse.sum(X.to_sparse(), dim=2).to_dense() * P2.sum(2) * P3.sum(2)).sum(1), [P2, P3])
    elif wl == "batched":
        Bb, I, K, J = 8, n, 128, 32
        X = sparse_t((Bb, I, K), d, gen); D = (torch.randn(Bb, K, J, generator=gen) * 0.1).requires_grad_()
        out["dense_einsum"] = (lambda: torch.einsum("bik,bkj->bij", X, D), [D])
        out["dense_bmm"] = (lambda: torch.bmm(X, D), [D])
        Xs = X.to_sparse()
        out["sparse_bmm"] = (lambda: torch.bmm(Xs, D), [D])
        out["sparse_bmm_conv"] = (lambda: torch.bmm(X.to_sparse(), D), [D])
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default="py_sparse.csv"); ap.add_argument("--reps", type=int, default=3); ap.add_argument("--min-time", type=float, default=0.25)
    ap.add_argument("--grid", default="full")
    a = ap.parse_args()
    grid = []
    for n in (512, 2048, 8192):
        for d in (0.1, 0.01, 0.001):
            grid += [("spmm", n, d), ("chain3", n, d)]
    for n in (64, 512, 4096):
        for d in (0.3, 0.1, 0.01): grid.append(("star", n, d))
    for n in (64, 256, 1024):
        for d in (0.1, 0.01, 0.001): grid.append(("batched", n, d))
    with open(a.csv, "w", newline="") as fh:
        w = csv.writer(fh); w.writerow(["workload", "n", "density", "variant", "phase", "rep", "median_ms"])
        for wl, n, d in grid:
            gen = torch.Generator().manual_seed(1)
            cs = cases(wl, n, d, gen)
            ref = cs["dense_einsum"][0]().detach()
            for var, (fwd, params) in cs.items():
                try:
                    o = fwd().detach()   # every variant must compute the same function as torch.einsum, or it is not timed
                    if not torch.allclose(o, ref, rtol=1e-3, atol=1e-3 * float(ref.abs().max()) + 1e-6): print(f"MISMATCH {wl} {n} {d} {var}: max err {float((o - ref).abs().max()):.3g}", file=sys.stderr); continue
                    for rep in range(a.reps):
                        tf = timeit(lambda: fwd().detach(), a.min_time)
                        def fb():
                            for p in params: p.grad = None
                            fwd().sum().backward()
                        tb = timeit(fb, a.min_time)
                        w.writerow([wl, n, d, var, "fwd", rep, f"{tf:.5f}"]); w.writerow([wl, n, d, var, "fwd_bwd", rep, f"{tb:.5f}"]); fh.flush()
                except Exception as e:
                    print(f"skip {wl} {n} {d} {var}: {str(e)[:90]}", file=sys.stderr)
            print(wl, n, d, "done", file=sys.stderr)


main()
