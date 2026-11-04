#!/usr/bin/env python3
"""Scalability benchmark on CPU: logds.AGREE (numcpp / std / torch backends, plain and JIT) against PyTorch (eager, TorchScript).

The SAME network is built in both worlds from the same numpy weights and run forward / forward+backward:

    x0 = Linear(X)                                   (B, D) -> (B, H)
    layer l = 1..L:
        z  = Linear(x, W_l, b_l)
        a  = GELU(z) * 0.5 + 0.1                     (pointwise chain behind a matmul: the JIT fuses it)
        su = Sigmoid(Linear(a, Wu_l, bu_l))
        sv = Tanh(Linear(a, Wv_l, bv_l))
        x  = x + su * sv * a                         (Hadamard tree + CellWiseSum: the merge pass applies with clipping off)
    out = Linear(x, Wout, bout)                      (B, O); backward with an all-ones gradient on `out`

Engines run in SEPARATE processes (two libTorch copies - pip's and the one logds was linked against - must not share a process).
`--engine all` (default) spawns both workers, merges their CSV fragments and prints a summary; each engine can also be run alone:

    python bench_scalability.py --csv scalability.csv                       # everything, default sweeps
    python bench_scalability.py --quick --csv quick.csv                     # tiny smoke grid
    python bench_scalability.py --engine pytorch --csv torch_only.csv       # one engine (python with torch)
    python bench_scalability.py --engine logds --logds-path build/python    # one engine (python with logds)

Fairness notes (also recorded per row in the CSV):
  * threads: every engine gets `--threads` intra-op threads (default 1): torch.set_num_threads for PyTorch / the torch backend, and
    OpenMP + BLAS threads for the std and numcpp backends (`set_threads`; effective only if the module was built with LOGDS_OPENMP).
    The `blas` column records the GEMM provider behind each logds backend (openblas, mkl or builtin-blocked).
  * gradients: by default logds runs with gradient clipping OFF (`--grad-clip off`) so its backward equals PyTorch's (the default 2/5 clipping is
    a deliberate stabiliser that changes the numbers); `err_grad` shows the difference with the PyTorch gradients.
  * the logds loop re-binds nothing between iterations: X is set once, `forward({})` + `backward_with_external_grad` are timed. The all-ones
    output gradient crosses the Python boundary each iteration (a (B, O) float32 copy), as any caller would do.
  * PyTorch variants: eager; TorchScript (default executor); TorchScript with the CPU fuser enabled (`script_fused`); optionally torch.compile.
    TorchScript variants get warm-up iterations so that the profiling executor has specialised the graph before timing starts.
"""
import argparse
import csv
import math
import os
import statistics
import subprocess
import sys
import tempfile
import time
import warnings

import numpy as np

FIELDS = ["engine", "backend", "variant", "phase", "sweep", "depth", "width", "batch", "in_dim", "out_dim", "threads", "reps",
          "t_median_ms", "t_min_ms", "t_mean_ms", "t_std_ms", "samples_per_s", "build_ms", "err_fwd", "err_grad", "blas", "note"]

IN_DIM, OUT_DIM = 64, 16


# ----------------------------------------------------------------------------------------------------------------- configurations
def sweeps(quick):
    if quick:
        return {"batch": [(2, 32, b) for b in (8, 64, 256)], "width": [(2, w, 32) for w in (16, 64, 128)], "depth": [(d, 32, 32) for d in (1, 4, 8)]}
    return {
        "batch": [(4, 128, b) for b in (8, 32, 128, 512, 2048, 8192)],
        "width": [(4, w, 128) for w in (16, 32, 64, 128, 256, 512)],
        "depth": [(d, 64, 64) for d in (1, 2, 4, 8, 16, 32)],
    }


def make_params(depth, width, seed=0):
    rng = np.random.RandomState(seed)
    f = np.float32
    P = {"Win": (rng.randn(IN_DIM, width) / math.sqrt(IN_DIM)).astype(f), "bin": np.zeros((1, width), f)}
    for l in range(depth):
        for k in ("W", "Wu", "Wv"):
            P[f"{k}{l}"] = (rng.randn(width, width) / math.sqrt(width) * 0.5).astype(f)
        for k in ("b", "bu", "bv"):
            P[f"{k}{l}"] = (0.01 * rng.randn(1, width)).astype(f)
    P["Wout"] = (rng.randn(width, OUT_DIM) / math.sqrt(width)).astype(f)
    P["bout"] = np.zeros((1, OUT_DIM), f)
    return P


def make_input(batch, seed=1):
    return np.random.RandomState(seed).randn(batch, IN_DIM).astype(np.float32)


def timeit(step, min_time, min_reps, max_reps, max_time, warmup):
    for _ in range(warmup):
        step()
    ts = []
    t_start = time.perf_counter()
    while True:
        t0 = time.perf_counter()
        step()
        t1 = time.perf_counter()
        ts.append(t1 - t0)
        total = t1 - t_start
        if len(ts) >= max_reps or total >= max_time or (total >= min_time and len(ts) >= min_reps):
            break
    return ts


def row(**kw):
    r = {k: "" for k in FIELDS}
    r.update(kw)
    return r


def stats_row(base, ts, batch):
    med = statistics.median(ts)
    base.update(reps=len(ts), t_median_ms=f"{med * 1e3:.4f}", t_min_ms=f"{min(ts) * 1e3:.4f}", t_mean_ms=f"{statistics.mean(ts) * 1e3:.4f}",
                t_std_ms=f"{(statistics.pstdev(ts) if len(ts) > 1 else 0.0) * 1e3:.4f}", samples_per_s=f"{batch / med:.1f}")
    return base


# ----------------------------------------------------------------------------------------------------------------- pytorch worker
def run_pytorch(args, cfgs, writer, workdir):
    import torch

    warnings.filterwarnings("ignore")
    torch.set_num_threads(args.threads)
    F = torch.nn.functional

    class Layer(torch.nn.Module):
        def __init__(self, P, l):
            super().__init__()
            for k in ("W", "b", "Wu", "bu", "Wv", "bv"):
                setattr(self, k, torch.nn.Parameter(torch.from_numpy(P[f"{k}{l}"].copy())))

        def forward(self, x):
            z = x @ self.W + self.b
            a = F.gelu(z, approximate="tanh") * 0.5 + 0.1
            su = torch.sigmoid(a @ self.Wu + self.bu)
            sv = torch.tanh(a @ self.Wv + self.bv)
            return x + su * sv * a

    class Net(torch.nn.Module):
        def __init__(self, P, depth):
            super().__init__()
            self.Win = torch.nn.Parameter(torch.from_numpy(P["Win"].copy()))
            self.bin = torch.nn.Parameter(torch.from_numpy(P["bin"].copy()))
            self.layers = torch.nn.ModuleList([Layer(P, l) for l in range(depth)])
            self.Wout = torch.nn.Parameter(torch.from_numpy(P["Wout"].copy()))
            self.bout = torch.nn.Parameter(torch.from_numpy(P["bout"].copy()))

        def forward(self, x):
            x = x @ self.Win + self.bin
            for layer in self.layers:
                x = layer(x)
            return x @ self.Wout + self.bout

    variants = ["eager", "script", "script_fused"] + (["compile"] if args.with_compile else [])
    for (sweep, depth, width, batch) in cfgs:
        P = make_params(depth, width)
        xnp = make_input(batch)
        x = torch.from_numpy(xnp)
        key = f"{depth}_{width}_{batch}"
        ref = None
        for variant in variants:
            torch._C._jit_override_can_fuse_on_cpu(variant == "script_fused")
            torch._C._jit_set_texpr_fuser_enabled(variant == "script_fused")
            net = Net(P, depth)
            base = dict(engine="pytorch", backend="pytorch", variant=variant, sweep=sweep, depth=depth, width=width, batch=batch, in_dim=IN_DIM,
                        out_dim=OUT_DIM, threads=args.threads)
            t0 = time.perf_counter()
            try:
                if variant.startswith("script"):
                    model = torch.jit.script(net)
                elif variant == "compile":
                    model = torch.compile(net)
                else:
                    model = net
                warm = args.jit_warmup if variant != "eager" else args.warmup
                for _ in range(warm):  # specialisation / compilation happens here
                    out = model(x)
                    out.backward(torch.ones_like(out))
            except Exception as e:  # keep going: record the failure
                writer.writerow(row(**base, phase="fwd_bwd", note=f"FAILED {type(e).__name__}: {str(e)[:80]}"))
                continue
            build_ms = (time.perf_counter() - t0) * 1e3
            ones = torch.ones(batch, OUT_DIM)

            def fwd():
                model(x)

            def fwd_bwd():
                for q in net.parameters():
                    q.grad = None
                out = model(x)
                out.backward(ones)

            fwd_bwd()
            if ref is None:  # eager is the reference for the numbers; saved for the logds worker
                ref = dict(out=model(x).detach().numpy().copy(), g_Win=net.Win.grad.numpy().copy(), g_Wout=net.Wout.grad.numpy().copy())
                np.savez(os.path.join(workdir, f"ref_{key}.npz"), **ref)
            err_f = float(np.abs(model(x).detach().numpy() - ref["out"]).max())
            err_g = float(max(np.abs(net.Win.grad.numpy() - ref["g_Win"]).max(), np.abs(net.Wout.grad.numpy() - ref["g_Wout"]).max()))
            for phase, step in (("fwd", fwd), ("fwd_bwd", fwd_bwd)):
                if phase not in args.phases:
                    continue
                ts = timeit(step, args.min_time, args.min_reps, args.max_reps, args.max_time, 1)
                writer.writerow(stats_row(row(**base, phase=phase, build_ms=f"{build_ms:.1f}", err_fwd=f"{err_f:.2e}", err_grad=f"{err_g:.2e}"), ts, batch))
        print(f"[pytorch] {sweep:<5} depth={depth:<3} width={width:<4} batch={batch:<5} done", flush=True)


# ----------------------------------------------------------------------------------------------------------------- logds worker
def build_logds(agree, backend, P, depth, width, grad_clip_off):
    b = agree.TapeBuilder(backend)
    if grad_clip_off:
        b.set_grad_clip(None, None)
    b.register_input("X", ["B", IN_DIM])
    for k, v in P.items():
        b.register_parameter(k, v)
    b.add_operation("Linear", "x0", ["X", "Win", "bin"])
    x = "x0"
    for l in range(depth):
        b.add_operation("Linear", f"z{l}", [x, f"W{l}", f"b{l}"])
        b.add_operation("GELU", f"g{l}", [f"z{l}"])
        b.add_operation("ScalarAlgebra", f"m{l}", [f"g{l}"], mode="MUL", scalar=0.5)
        b.add_operation("ScalarAlgebra", f"a{l}", [f"m{l}"], mode="ADD", scalar=0.1)
        b.add_operation("Linear", f"u{l}", [f"a{l}", f"Wu{l}", f"bu{l}"])
        b.add_operation("Sigmoid", f"su{l}", [f"u{l}"])
        b.add_operation("Linear", f"v{l}", [f"a{l}", f"Wv{l}", f"bv{l}"])
        b.add_operation("Tanh", f"sv{l}", [f"v{l}"])
        b.add_operation("HadamardProduct", f"h1_{l}", [f"su{l}", f"sv{l}"])
        b.add_operation("HadamardProduct", f"h2_{l}", [f"h1_{l}", f"a{l}"])
        b.add_operation("CellWiseSum", f"x{l + 1}", [x, f"h2_{l}"])
        x = f"x{l + 1}"
    b.add_operation("Linear", "out", [x, "Wout", "bout"])
    return b


def run_logds(args, cfgs, writer, workdir):
    from logds import AGREE as agree
    from logds.AGREE import _core

    if hasattr(_core, "set_torch_threads"):
        _core.set_torch_threads(args.threads)
    provider = "n/a"
    if hasattr(_core, "set_threads"):
        _core.set_threads(args.threads)  # OpenMP + BLAS threads of the std / numcpp backends
        provider = _core.gemm_provider()
    backends = [b for b in ("numcpp", "std", "torch") if _has_backend(agree, b)]
    print(f"[logds] backends: {backends}", flush=True)
    for (sweep, depth, width, batch) in cfgs:
        P = make_params(depth, width)
        xnp = make_input(batch)
        key = f"{depth}_{width}_{batch}"
        refp = os.path.join(workdir, f"ref_{key}.npz")
        ref = np.load(refp) if os.path.exists(refp) else None
        ones = np.ones((batch, OUT_DIM), np.float32)
        for backend in backends:
            for variant in ("plain", "jit"):
                base = dict(engine="logds", backend=backend, variant=variant, sweep=sweep, depth=depth, width=width, batch=batch, in_dim=IN_DIM,
                            out_dim=OUT_DIM, threads=args.threads, blas=("libtorch" if backend == "torch" else provider))
                try:
                    t0 = time.perf_counter()
                    builder = build_logds(agree, backend, P, depth, width, args.grad_clip == "off")
                    tape = builder.build(variant == "jit")
                    tape.set_verbose(False)
                    tape.forward({"X": xnp})
                    tape.backward_with_external_grad("out", ones)
                    build_ms = (time.perf_counter() - t0) * 1e3
                except Exception as e:
                    writer.writerow(row(**base, phase="fwd_bwd", note=f"FAILED {type(e).__name__}: {str(e)[:80]}"))
                    continue
                err_f = err_g = float("nan")
                if ref is not None:
                    err_f = float(np.abs(np.asarray(tape.tensor_data("out")) - ref["out"]).max())
                    err_g = float(max(np.abs(np.asarray(tape.tensor_grad("Win")) - ref["g_Win"]).max(),
                                      np.abs(np.asarray(tape.tensor_grad("Wout")) - ref["g_Wout"]).max()))
                tape.set_tensor_data("X", xnp)  # bound once: the timed loop does not re-convert the input

                def fwd():
                    tape.forward({})

                def fwd_bwd():
                    tape.forward({})
                    tape.backward_with_external_grad("out", ones)

                note = ""
                if variant == "jit":
                    note = f"jit nodes: {tape.jit_report()[0]}" if tape.jit_report() else ""
                for phase, step in (("fwd", fwd), ("fwd_bwd", fwd_bwd)):
                    if phase not in args.phases:
                        continue
                    ts = timeit(step, args.min_time, args.min_reps, args.max_reps, args.max_time, args.warmup)
                    writer.writerow(stats_row(row(**base, phase=phase, build_ms=f"{build_ms:.1f}", err_fwd=f"{err_f:.2e}", err_grad=f"{err_g:.2e}", note=note), ts, batch))
        print(f"[logds]   {sweep:<5} depth={depth:<3} width={width:<4} batch={batch:<5} done", flush=True)


def _has_backend(agree, name):
    try:
        agree.TapeBuilder(name)
        return True
    except Exception:
        return False


# ----------------------------------------------------------------------------------------------------------------- orchestration
def summary(rows):
    """For each configuration: the best TorchScript time against the best logds time, per phase."""
    by = {}
    for r in rows:
        if not r["t_median_ms"]:
            continue
        k = (r["sweep"], int(r["depth"]), int(r["width"]), int(r["batch"]), r["threads"], r["phase"])
        by.setdefault(k, []).append(r)
    wins = total = 0
    print("\nconfiguration (fwd+bwd, ms)                  best TorchScript        best logds              logds/TorchScript")
    for k in sorted(by, key=lambda t: (t[0], t[1], t[2], t[3], t[5])):
        if k[5] != "fwd_bwd":
            continue
        rs = by[k]
        ts = [r for r in rs if r["variant"] in ("script", "script_fused")]
        lg = [r for r in rs if r["engine"] == "logds"]
        if not ts or not lg:
            continue
        bt = min(ts, key=lambda r: float(r["t_median_ms"]))
        bl = min(lg, key=lambda r: float(r["t_median_ms"]))
        eg = [r for r in rs if r["variant"] == "eager"]
        ratio = float(bl["t_median_ms"]) / float(bt["t_median_ms"])
        eager_note = f"  (eager {float(eg[0]['t_median_ms']):.3f})" if eg else ""
        total += 1
        wins += ratio < 1.0
        print(f"{k[0]:<6} L={k[1]:<3} H={k[2]:<4} B={k[3]:<5} thr={k[4]:<2}  {bt['variant']:<13}{float(bt['t_median_ms']):>9.3f}   "
              f"{bl['backend'] + '/' + bl['variant']:<12}{float(bl['t_median_ms']):>9.3f}   x{ratio:>6.2f} {'<-- logds faster' if ratio < 1 else ''}{eager_note}")
    if total:
        print(f"\nlogds (best backend/variant) is faster than the best TorchScript in {wins} of {total} configurations (fwd+bwd).")


def spawn(args, engine, csv_path, workdir, threads):
    cmd = [args.pytorch_python if engine == "pytorch" else args.logds_python, os.path.abspath(__file__), "--engine", engine, "--csv", csv_path, "--workdir", workdir,
           "--threads", str(threads), "--min-time", str(args.min_time), "--min-reps", str(args.min_reps), "--max-reps", str(args.max_reps), "--max-time", str(args.max_time),
           "--warmup", str(args.warmup), "--jit-warmup", str(args.jit_warmup), "--phases", ",".join(args.phases), "--grad-clip", args.grad_clip,
           "--sweeps", ",".join(args.sweeps)]
    if args.quick:
        cmd.append("--quick")
    if args.with_compile:
        cmd.append("--with-compile")
    env = dict(os.environ, OMP_WAIT_POLICY=os.environ.get("OMP_WAIT_POLICY", "passive"), OMP_NUM_THREADS=str(threads), MKL_NUM_THREADS=str(threads), OPENBLAS_NUM_THREADS=str(threads))
    if engine == "logds" and args.logds_path:
        env["PYTHONPATH"] = os.pathsep.join([os.path.abspath(args.logds_path), env.get("PYTHONPATH", "")])
    print("$", " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True, env=env)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--engine", choices=["all", "logds", "pytorch"], default="all")
    ap.add_argument("--csv", default="scalability.csv")
    ap.add_argument("--workdir", default=None, help="reference outputs shared by the two workers (default: a temp dir)")
    ap.add_argument("--quick", action="store_true", help="tiny grid for smoke tests")
    ap.add_argument("--sweeps", default="batch,width,depth", help="comma list of: batch, width, depth")
    ap.add_argument("--threads", default="1", help="intra-op threads; a comma list runs the whole benchmark once per value")
    ap.add_argument("--phases", default="fwd,fwd_bwd")
    ap.add_argument("--min-time", type=float, default=0.25, help="seconds of measurement per entry (at least --min-reps repetitions)")
    ap.add_argument("--min-reps", type=int, default=5)
    ap.add_argument("--max-reps", type=int, default=1000)
    ap.add_argument("--max-time", type=float, default=8.0, help="hard cap of seconds per entry")
    ap.add_argument("--warmup", type=int, default=2)
    ap.add_argument("--jit-warmup", type=int, default=6, help="warm-up iterations of the TorchScript / compile variants")
    ap.add_argument("--grad-clip", choices=["off", "default"], default="off", help="logds gradient clipping policy (off = same gradients as PyTorch)")
    ap.add_argument("--with-compile", action="store_true", help="also time torch.compile (needs a C++ compiler; slow to warm up)")
    ap.add_argument("--pytorch-python", default=sys.executable, help="interpreter that has torch (orchestrator mode)")
    ap.add_argument("--logds-python", default=sys.executable, help="interpreter that can import logds.AGREE (orchestrator mode)")
    ap.add_argument("--logds-path", default=None, help="directory to add to PYTHONPATH for the logds worker, e.g. build/python")
    args = ap.parse_args()
    args.phases = args.phases.split(",")
    args.sweeps = args.sweeps.split(",")
    cfgs = [(s, *c) for s, lst in sweeps(args.quick).items() if s in args.sweeps for c in lst]

    if args.engine != "all":  # worker
        workdir = args.workdir or tempfile.mkdtemp(prefix="bench_")
        os.makedirs(workdir, exist_ok=True)
        args.threads = int(args.threads)
        with open(args.csv, "w", newline="") as f:
            w = csv.DictWriter(f, FIELDS)
            w.writeheader()
            (run_pytorch if args.engine == "pytorch" else run_logds)(args, cfgs, w, workdir)
        return

    workdir = args.workdir or tempfile.mkdtemp(prefix="bench_")
    os.makedirs(workdir, exist_ok=True)
    rows = []
    for t in [int(x) for x in str(args.threads).split(",")]:
        for engine in ("pytorch", "logds"):  # pytorch first: it writes the reference outputs
            frag = os.path.join(workdir, f"{engine}_t{t}.csv")
            spawn(args, engine, frag, workdir, t)
            with open(frag) as f:
                rows += list(csv.DictReader(f))
    with open(args.csv, "w", newline="") as f:
        w = csv.DictWriter(f, FIELDS)
        w.writeheader()
        w.writerows(rows)
    print(f"\nwrote {len(rows)} rows to {args.csv}")
    summary(rows)


if __name__ == "__main__":
    main()
