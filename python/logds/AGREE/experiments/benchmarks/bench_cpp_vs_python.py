#!/usr/bin/env python3
"""End-to-end comparison: the FULL C++ logds::AGREE pipeline (native `bench_scalability` driver, no Python in the loop)
against the FULL Python PyTorch pipeline (eager, TorchScript, TorchScript + CPU fuser), same network, same sweeps.

    python bench_cpp_vs_python.py --cpp-bin build/bench_scalability --cpp-libs /path/libtorch/lib:/path/mkl/lib \
        --python-torch /path/venv/bin/python --threads 1 2 --csv cpp_vs_python.csv

* The C++ driver (src/examples/bench_scalability.cpp) builds the network with TapeBuilder, runs forward / forward+backward for
  numcpp / std / torch backends, plain and JIT, plus LibTorch eager from C++ for reference. Nothing crosses a language boundary.
* PyTorch runs through bench_scalability.py --engine pytorch (Python, torch.nn-free tensor code, eager / script / script_fused).
* Both sides use the median of repeated steps (warm-up first) and the same thread count.
* Output (one row per sweep point and thread count): the Python timings, the best Python variant, every C++ timing and
  the ratio  best-C++ / best-Python  (< 1: the C++ pipeline is faster) plus the ratio to eager PyTorch.
"""
import argparse
import csv
import os
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
IN_DIM, OUT_DIM = 64, 16


def sweeps(quick):
    if quick:
        return [("batch", 2, 32, b) for b in (8, 64, 256)] + [("width", 2, w, 32) for w in (16, 64)] + [("depth", d, 32, 32) for d in (1, 4)]
    return ([("batch", 4, 128, b) for b in (8, 32, 128, 512, 2048, 8192)] + [("width", 4, w, 128) for w in (16, 32, 64, 128, 256, 512)] +
            [("depth", d, 64, 64) for d in (1, 2, 4, 8, 16, 32)])


def run_cpp(args, depth, width, batch, threads):
    env = dict(os.environ, OMP_NUM_THREADS=str(threads), MKL_NUM_THREADS=str(threads), OPENBLAS_NUM_THREADS=str(threads),
               OMP_WAIT_POLICY="passive", MKL_THREADING_LAYER="GNU")
    if args.cpp_libs:
        env["LD_LIBRARY_PATH"] = args.cpp_libs
    cmd = [args.cpp_bin, "--depth", str(depth), "--width", str(width), "--batch", str(batch), "--threads", str(threads), "--min-time", str(args.min_time)]
    out = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=args.timeout)
    rows = {}
    for line in out.stdout.splitlines():
        p = line.split(",")
        if len(p) >= 10 and p[0] != "engine":
            rows[(p[0], p[1], p[2])] = (float(p[8]), float(p[9]))  # (median, min) ms
    return rows


def run_python_torch(args, threads, workdir):
    csv_path = os.path.join(workdir, f"pytorch_t{threads}.csv")
    env = {k: v for k, v in os.environ.items() if k != "LD_LIBRARY_PATH"}
    env["OMP_WAIT_POLICY"] = "passive"
    cmd = [args.python_torch, os.path.join(HERE, "bench_scalability.py"), "--engine", "pytorch", "--csv", csv_path, "--workdir", workdir,
           "--threads", str(threads), "--min-time", str(args.min_time), "--max-time", "4"]
    if args.quick:
        cmd.append("--quick")
    subprocess.run(cmd, env=env, check=True, capture_output=True, text=True)
    res = {}
    with open(csv_path) as f:
        for r in csv.DictReader(f):
            key = (int(r["depth"]), int(r["width"]), int(r["batch"]), r["variant"], r["phase"])
            res[key] = float(r["t_median_ms"])
    return res


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cpp-bin", required=True)
    ap.add_argument("--cpp-libs", default="", help="LD_LIBRARY_PATH for the C++ binary (libtorch, MKL / OpenBLAS)")
    ap.add_argument("--python-torch", default=sys.executable, help="python with torch installed")
    ap.add_argument("--threads", type=int, nargs="+", default=[1])
    ap.add_argument("--min-time", type=float, default=0.3)
    ap.add_argument("--timeout", type=float, default=600)
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--csv", default="cpp_vs_python.csv")
    args = ap.parse_args()

    rows_out = []
    cpp_cols = [("numcpp", "plain"), ("numcpp", "jit"), ("std", "plain"), ("std", "jit"), ("torch", "plain"), ("torch", "jit"), ("libtorch-eager", "autograd")]
    with tempfile.TemporaryDirectory() as wd:
        for thr in args.threads:
            py = run_python_torch(args, thr, wd)
            for sweep, d, w, b in sweeps(args.quick):
                cpp = run_cpp(args, d, w, b, thr)
                for phase in ("fwd", "fwd_bwd"):
                    row = {"sweep": sweep, "depth": d, "width": w, "batch": b, "threads": thr, "phase": phase}
                    pyv = {v: py.get((d, w, b, v, phase)) for v in ("eager", "script", "script_fused")}
                    for v, t in pyv.items():
                        row[f"python_torch_{v}_ms"] = t
                    pyv = {k: v for k, v in pyv.items() if v}
                    best_name = min(pyv, key=pyv.get) if pyv else ""
                    row["python_best"] = best_name
                    row["python_best_ms"] = pyv.get(best_name)
                    cppv = {}
                    for eng, var in cpp_cols:
                        t = cpp.get((eng, var, phase))
                        row[f"cpp_{eng}_{var}_ms"] = t[0] if t else None
                        if t and eng != "libtorch-eager":
                            cppv[f"{eng}/{var}"] = t[0]
                    cb = min(cppv, key=cppv.get) if cppv else ""
                    row["cpp_best"] = cb
                    row["cpp_best_ms"] = cppv.get(cb)
                    if cb and best_name:
                        row["ratio_cpp_best_over_python_best"] = round(cppv[cb] / pyv[best_name], 3)
                        row["ratio_cpp_best_over_python_eager"] = round(cppv[cb] / pyv["eager"], 3) if "eager" in pyv else None
                    rows_out.append(row)
                    if phase == "fwd_bwd":
                        print(f"{sweep:5s} L={d:<2d} H={w:<3d} B={b:<5d} thr={thr}  python best {best_name:12s} {pyv.get(best_name, float('nan')):9.3f} ms | "
                              f"C++ best {cb:12s} {cppv.get(cb, float('nan')):9.3f} ms | x {row.get('ratio_cpp_best_over_python_best')}", flush=True)
    fields = []
    for r in rows_out:
        for k in r:
            if k not in fields:
                fields.append(k)
    with open(args.csv, "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=fields)
        wr.writeheader()
        wr.writerows(rows_out)
    fb = [r for r in rows_out if r["phase"] == "fwd_bwd" and r.get("ratio_cpp_best_over_python_best") is not None]
    wins = sum(1 for r in fb if r["ratio_cpp_best_over_python_best"] < 1.0)
    print(f"\nfull C++ logds pipeline faster than the best full Python PyTorch variant (fwd+bwd): {wins} of {len(fb)} points")
    print(f"wrote {args.csv}")


if __name__ == "__main__":
    main()
