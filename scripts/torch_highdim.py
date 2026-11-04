"""PyTorch rows for the high-dimensional benchmark (same cases as src/examples/bench_highdim.cpp), measured, never assumed.

Every (case, route) runs in its OWN subprocess with an address-space limit (RLIMIT_AS = what the interpreter already maps + --extra-gb), so a route that needs 655 GB fails with a
real allocation error (status `oom`, with the time until it failed) instead of taking the machine down. Routes:
  dense_einsum  torch.einsum on a dense input tensor (the input is allocated as zeros, scattered, then contracted)
  sparse_mm     torch.sparse.mm(S[prefix, C], P) with S a sparse COO tensor (result is DENSE [prefix, r])
  einsum_sparse torch.einsum on sparse COO operands (recorded as `unsupported` with the exception text)
Output CSV: case,route,status,time_ms,input_bytes_analytic,output_bytes_analytic,rlimit_gb,detail
"""
import argparse, csv, os, resource, subprocess, sys, time

CASES = {  # name: (equation, dims_a, nnz_a, dims_b(or None for dense parameter), nnz_b, r)
    "hd5_ttm":   ("abcde,ef->abcdf", [24] * 5, 197503, [24, 32], 0),
    "hd6_nm24":  ("abcdef,fg->abcdeg", [12, 12, 12, 12, 12, 16], 1990656, [16, 32], 0),
    "hd7_ttm":   ("abcdefg,gr->abcdefr", [40] * 7, 300000, [40, 16], 0),
    "hd9_ttm":   ("abcdefghi,ij->abcdefghj", [100] * 9, 200000, [100, 8], 0),
    "hd6_x_sparse": ("abcdef,fgh->abcdegh", [50] * 6, 200000, [50, 50, 50], 2000),
    "hd6_huge":  ("abcdef,fgh->abcdegh", [50] * 6, 200000, [50, 50, 50], 100000),
}

def prod(v):
    p = 1
    for x in v: p *= x
    return p

def child(case, route, extra_gb):
    import torch
    torch.set_num_threads(1)
    with open("/proc/self/status") as f:
        vm = next(int(l.split()[1]) for l in f if l.startswith("VmSize:")) * 1024
    lim = vm + int(extra_gb * 2**30)
    resource.setrlimit(resource.RLIMIT_AS, (lim, lim))
    eq, da, nnz, db, nnz_b = CASES[case]
    g = torch.Generator().manual_seed(1)
    numel = prod(da)
    idx = torch.randint(0, numel, (nnz,), generator=g, dtype=torch.int64).unique()
    vals = torch.rand(len(idx), generator=g) * 2 - 1
    C = da[-1]
    t0 = time.perf_counter()
    try:
        if route == "dense_einsum":
            D = torch.zeros(numel); D[idx] = vals
            D = D.view(*da)
            P = torch.rand(*db, generator=g) if nnz_b == 0 else None
            if P is None: raise NotImplementedError("second operand is sparse: dense form would be %d elements" % prod(db))
            fn = lambda: torch.einsum(eq, D, P)
        elif route == "sparse_mm":
            if nnz_b: raise NotImplementedError("torch.sparse.mm needs a dense right operand; second operand is sparse")
            rows = numel // C
            coords = torch.stack([idx // C, idx % C])
            S = torch.sparse_coo_tensor(coords, vals, (rows, C)).coalesce()
            P = torch.rand(C, prod(db[1:]), generator=g)
            fn = lambda: torch.sparse.mm(S, P)
        elif route == "einsum_sparse":
            rows = numel // C
            coords = torch.stack([idx // C, idx % C])
            S = torch.sparse_coo_tensor(coords, vals, (rows, C)).coalesce()
            S2 = torch.sparse_coo_tensor(torch.stack([torch.arange(C), torch.arange(C)]), torch.ones(C), (C, C)).coalesce()
            fn = lambda: torch.einsum("ab,bc->ac", S, S2)
        t0 = time.perf_counter()
        fn()                       # first call (may raise: that is the measurement)
        first = (time.perf_counter() - t0) * 1e3
        ts = []
        for _ in range(7 if first < 2000 else 1):   # warm median
            a = time.perf_counter(); fn(); ts.append((time.perf_counter() - a) * 1e3)
        ts.sort()
        print("ok %.3f" % ts[len(ts) // 2])
    except NotImplementedError as e:
        print("unsupported %.3f %s" % ((time.perf_counter() - t0) * 1e3, str(e)[:160].replace("\n", " ")))
    except (RuntimeError, MemoryError) as e:
        msg = str(e).replace("\n", " ")[:160]
        kind = "oom" if ("memory" in msg.lower() or "alloc" in msg.lower() or isinstance(e, MemoryError)) else "unsupported"
        print("%s %.3f %s" % (kind, (time.perf_counter() - t0) * 1e3, msg))

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--child", nargs=2)
    ap.add_argument("--extra-gb", type=float, default=3.0)
    ap.add_argument("--csv", default="torch_highdim.csv")
    a = ap.parse_args()
    if a.child:
        child(a.child[0], a.child[1], a.extra_gb); sys.exit(0)
    with open(a.csv, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["case", "route", "status", "time_ms", "input_bytes_analytic", "output_bytes_analytic", "rlimit_gb", "detail"])
        for case, (eq, da, nnz, db, nnz_b) in CASES.items():
            for route in ("dense_einsum", "sparse_mm", "einsum_sparse"):
                if route == "einsum_sparse" and case != "hd5_ttm": continue
                res = subprocess.run([sys.executable, __file__, "--child", case, route, "--extra-gb", str(a.extra_gb)], capture_output=True, text=True)
                line = (res.stdout.strip().splitlines() or [""])[-1]
                if res.returncode != 0 or not line:
                    status, t, detail = ("oom" if res.returncode in (-9, -11, 134, 137) else "error"), "", (res.stderr.strip().splitlines() or [f"exit {res.returncode}"])[-1][:160]
                else:
                    parts = line.split(" ", 2)
                    status, t, detail = parts[0], parts[1], parts[2] if len(parts) > 2 else ""
                inb = prod(da) * 4
                outb = prod(da[:-1]) * prod(db[1:]) * 4 if nnz_b == 0 else prod(da[:-1]) * prod(db[1:]) * 4
                w.writerow([case, route, status, t, inb, outb, a.extra_gb, detail]); f.flush()
                print(case, route, status, t, detail[:80], flush=True)
