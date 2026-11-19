#!/usr/bin/env python3
"""THE Python entry point of the benchmarks: the twin of src/examples/bench_yaml.cpp. Same config / model / tensors files, same CSV schema (rows merge with cat):
suite,case,attrs,impl,variant,engine,phase,threads,reps,median_ms,min_ms,err_out,err_grad,extra

    bench_yaml.py --config experiments/jit.yaml --list
    bench_yaml.py --config experiments/jit_memory.yaml --case L4_H128_B128 --variants eager,script,script_fused --csv out.csv
    bench_yaml.py --model experiments/models/jit_L4.yaml --tensors experiments/tensors/L4_H128_B128 [--reference DIR | none]

Variants: eager (the model interpreted op by op), script (torch.jit.trace of the same function, profiling executor warmed up), script_fused (the same with the CPU fuser).
Precision first: the output and the parameter gradients are compared with the float64 reference before anything is timed.
"""
import argparse, atexit, csv, os, shutil, statistics, sys, tempfile, time
import numpy as np
if "TORCHINDUCTOR_CACHE_DIR" not in os.environ:      # cold compile: no on-disk Inductor / FX-graph cache shared between runs
    _ic = tempfile.mkdtemp(prefix="inductor_"); os.environ["TORCHINDUCTOR_CACHE_DIR"] = _ic; os.environ.setdefault("TORCHINDUCTOR_FX_GRAPH_CACHE", "0"); atexit.register(shutil.rmtree, _ic, True)
import torch

from logds.AGREE.experiments.commons.yaml_model import Model, load_yaml

COLS = "suite,case,attrs,impl,variant,engine,phase,threads,reps,median_ms,min_ms,err_out,err_grad,extra".split(",")


def measure(step, min_time, warm=3):
    for _ in range(warm): step()
    ts, t0 = [], time.perf_counter()
    while True:
        a = time.perf_counter(); step(); b = time.perf_counter(); ts.append((b - a) * 1e3)
        if ((b - t0) >= min_time and len(ts) >= 5) or (b - t0) > 6.0 or len(ts) >= 20000: break
    return statistics.median(ts), min(ts), len(ts)


def rel_err(got, ref): return float(np.max(np.abs(got - ref)) / max(float(np.max(np.abs(ref))), 1e-6))


def hand_variants(m):
    """Hand-written / torch.sparse alternatives for a model that is ONE EinsteinSum node (the single-node sparse suite). The sparse ones convert the dense input INSIDE the
    timing (the operand arrives dense, as in the C++ tape); `*_pre` hold a pre-converted tensor. Every variant is checked against the interpreter's output before it is timed."""
    ops = m.spec["operations"]
    if len(ops) != 1 or ops[0]["type"] != "EinsteinSum": return {}
    eq = ops[0]["params"]["equation"]; v = {**m.inputs, **m.params}; ins = [v[i] for i in ops[0]["inputs"]]; out = {}
    if eq == "bi,ih->bh":
        X, W = ins; Xp = X.to_sparse()
        out.update(dense_mm=lambda: X @ W, sparse_mm_conv=lambda: torch.sparse.mm(X.to_sparse(), W), sparse_csr_conv=lambda: torch.sparse.mm(X.to_sparse_csr(), W), sparse_mm_pre=lambda: torch.sparse.mm(Xp, W))
    elif eq == "bi,ih,hk->bk":
        X, W1, W2 = ins; Xp = X.to_sparse()
        out.update(dense_chain=lambda: (X @ W1) @ W2, sparse_mm_conv=lambda: torch.sparse.mm(X.to_sparse(), W1) @ W2, sparse_mm_pre=lambda: torch.sparse.mm(Xp, W1) @ W2)
    elif eq == "sbx,sby,sbz->s":
        X, P2, P3 = ins; Xp = X.to_sparse()
        out.update(dense_sum_prod=lambda: (X.sum(2) * P2.sum(2) * P3.sum(2)).sum(1),   # b is shared: sum_b (sum_x X)(sum_y P2)(sum_z P3)
                   sparse_sum_conv=lambda: (torch.sparse.sum(X.to_sparse(), dim=2).to_dense() * P2.sum(2) * P3.sum(2)).sum(1),
                   sparse_sum_pre=lambda: (torch.sparse.sum(Xp, dim=2).to_dense() * P2.sum(2) * P3.sum(2)).sum(1))
    elif eq == "bik,bkj->bij":
        X, D = ins; Xp = X.to_sparse()
        out.update(dense_bmm=lambda: torch.bmm(X, D), sparse_bmm_conv=lambda: torch.bmm(X.to_sparse(), D), sparse_bmm_pre=lambda: torch.bmm(Xp, D))
    if "X" in m.params and out:   # X is a trainable parameter with a fixed mask: the best hand-written PyTorch holds it as a sparse LEAF (values require grad; the gradient is a sparse tensor on the stored cells)
        def leaf(T):
            s = T.detach().to_sparse().coalesce(); return torch.sparse_coo_tensor(s.indices(), s.values().clone().requires_grad_(), s.shape)
        for k in [k for k in out if k.endswith("_pre")]: del out[k]   # a pre-built to_sparse() of a parameter holds one autograd graph that cannot be replayed; the sparse leaf below is the pre-built form
        Xl = leaf(v["X"]); X = v["X"]
        if eq == "bi,ih->bh": out["sparse_mm_leaf"] = lambda: torch.sparse.mm(Xl, ins[1])
        elif eq == "bi,ih,hk->bk": out["sparse_mm_leaf"] = lambda: torch.sparse.mm(Xl, ins[1]) @ ins[2]
        elif eq == "bik,bkj->bij": out["sparse_bmm_leaf"] = lambda: torch.bmm(Xl, ins[1])
        elif eq == "sbx,sby,sbz->s": out["sparse_sum_leaf"] = lambda: (torch.sparse.sum(Xl, dim=2).to_dense() * ins[1].sum(2) * ins[2].sum(2)).sum(1)
    return out


def params_extra(a, threads):
    """Run parameters as 'key=value|...' (same keys as the C++ bench_yaml extra column; what Python cannot set is the library default, marked n/a)."""
    cpu = "?"
    try:
        for line in open("/proc/cpuinfo"):
            if line.startswith("model name"): cpu = line.split(":", 1)[1].strip(); break
    except OSError: pass
    try: aff = len(os.sched_getaffinity(0))
    except AttributeError: aff = os.cpu_count()
    cfg = torch.__config__.show().lower()
    gemm = "MKL" if "mkl" in cfg else ("OpenBLAS" if "openblas" in cfg else "torch-default")
    kv = [("machine", f"{cpu} ; threads {os.cpu_count()}"), ("cpu_affinity", aff), ("OMP_NUM_THREADS", os.environ.get("OMP_NUM_THREADS", "(unset)")),
          ("MKL_NUM_THREADS", os.environ.get("MKL_NUM_THREADS", "(unset)")), ("gemm", gemm), ("build", "release"), ("torch", torch.__version__), ("dtype", "float32"),
          ("torch_threads", threads), ("route_models", "n/a"), ("learned_prior", "n/a"), ("sparse_params", a.sparse_params or "-"), ("grad_pattern", "n/a"),
          ("forced_route", "n/a"), ("open_gate", "n/a"), ("min_time", a.min_time)]
    return "|".join(f"{k}={str(v).replace('|', ';').replace(',', ';')}" for k, v in kv)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config"); ap.add_argument("--case"); ap.add_argument("--list", action="store_true"); ap.add_argument("--model"); ap.add_argument("--tensors"); ap.add_argument("--reference")
    ap.add_argument("--variants", default="eager,script,script_fused"); ap.add_argument("--hand", action="store_true", help="also time the hand-written / torch.sparse variants of single-node einsum models"); ap.add_argument("--phases", default="fwd,fwd_bwd"); ap.add_argument("--min-time", type=float, default=-1)
    ap.add_argument("--sparse-params", default="", help="comma list: parameters also kept as torch sparse tensors; adds the variant eager_sparse_pre (config defaults.sparse_params is the default)"); ap.add_argument("--threads", type=int, default=-1); ap.add_argument("--csv", default=""); ap.add_argument("--dump", default="")
    a = ap.parse_args()
    cfg, case, base = None, None, "."
    if a.config:
        cfg = load_yaml(a.config); base = os.path.dirname(os.path.abspath(a.config))
        if a.list:
            for c in cfg["cases"]: print(c["id"])
            return
        case = next((c for c in cfg["cases"] if c["id"] == a.case), None)
        if case is None: sys.exit(f"case '{a.case}' not found in {a.config}")
    elif not (a.model and a.tensors): sys.exit("need --config (--list | --case id) or --model + --tensors")
    mpath = a.model or os.path.join(base, case["model"]); tdir = a.tensors or os.path.join(base, case["tensors"])
    rdir = None if a.reference == "none" else (a.reference or (os.path.join(base, case["reference"]) if case and case.get("reference") else None))
    d = (cfg or {}).get("defaults", {}) or {}
    min_time = a.min_time if a.min_time >= 0 else d.get("min_time", 0.3); threads = a.threads if a.threads > 0 else d.get("threads", 1)
    torch.set_num_threads(threads)
    m = Model(mpath, tdir, dtype=torch.float32)
    suite = (cfg or {}).get("suite", "adhoc"); cname = case["id"] if case else os.path.basename(os.path.normpath(tdir))
    attrs = ";".join(f"{k}={v}" for k, v in (case or {}).get("attrs", {}).items())
    ext = m.external_grad(m.forward())
    plist = list(m.params.values())

    def fwd(): return m.forward()
    def fwd_bwd():
        for p in plist: p.grad = None
        out = m.forward(); out.backward(ext)
    # ---- precision first ----
    fwd_bwd(); err_out = err_grad = float("nan")
    if rdir and os.path.exists(os.path.join(rdir, "out.npy")):
        err_out = rel_err(m.forward().detach().numpy(), np.load(os.path.join(rdir, "out.npy")))
        err_grad = max(rel_err(p.grad.numpy(), np.load(os.path.join(rdir, f"grad_{n}.npy"))) for n, p in m.params.items())
    if a.dump:
        os.makedirs(a.dump, exist_ok=True); np.save(os.path.join(a.dump, f"{cname}_out.npy"), m.forward().detach().numpy())
        for n, p in m.params.items(): np.save(os.path.join(a.dump, f"{cname}_grad_{n}.npy"), p.grad.numpy())
    fresh = not a.csv or not os.path.exists(a.csv) or os.path.getsize(a.csv) == 0
    out = open(a.csv, "a", newline="") if a.csv else sys.stdout
    w = csv.writer(out)
    pe = params_extra(a, threads)
    if fresh: w.writerow(COLS)
    hv = hand_variants(m)
    names = [v for v in a.variants.split(",") if v and v != "none"] + (list(hv) if a.hand else [])
    ref_out = m.forward().detach()
    spn = [x for x in (a.sparse_params or ",".join(d.get("sparse_params", []))).split(",") if x]
    if spn: names.append("eager_sparse_pre")
    sxn = [x for x in d.get("sparse_inputs", []) if x]   # config defaults.sparse_inputs: inputs that arrive sparse; adds eager_sparse_x_pre (X, P pre-converted) and eager_sparse_x_conv (X converted in every call)
    if sxn: names += ["eager_sparse_x_pre", "eager_sparse_x_conv"]
    for var in names:
        if var in ("eager_sparse_pre", "eager_sparse_x_pre", "eager_sparse_x_conv"):
            m.use_sparse(spn)
            if var != "eager_sparse_pre": m.use_sparse_inputs(sxn, convert_each_call=(var == "eager_sparse_x_conv"))
            def f_fwd(): return m.forward()
            def f_fb():
                for p in plist: p.grad = None
                m.forward().backward(ext)
            o = m.forward().detach()
            if not torch.allclose(o, ref_out, rtol=1e-3, atol=1e-3 * float(ref_out.abs().max()) + 1e-6): print(f"MISMATCH {cname} {var} (not timed)", file=sys.stderr); m.sparse = {}; m.sparse_in = {}; continue
            f_fb()
            eo = eg = float("nan")
            if rdir and os.path.exists(os.path.join(rdir, "out.npy")):
                eo = rel_err(o.numpy(), np.load(os.path.join(rdir, "out.npy"))); eg = max(rel_err(p.grad.numpy(), np.load(os.path.join(rdir, f"grad_{n}.npy"))) for n, p in m.params.items())
            for ph in a.phases.split(","):
                med, mn, reps = measure(f_fwd if ph == "fwd" else f_fb, min_time)
                w.writerow([suite, cname, attrs, "pytorch", var, "-", ph, threads, reps, f"{med:.6g}", f"{mn:.6g}", f"{eo:.6g}", f"{eg:.6g}", pe])
            m.sparse = {}; m.sparse_in = {}; continue
        if var in hv:
            f = hv[var]; o = f().detach()
            if not torch.allclose(o, ref_out, rtol=1e-3, atol=1e-3 * float(ref_out.abs().max()) + 1e-6):
                print(f"MISMATCH {cname} {var}: max err {float((o - ref_out).abs().max()):.3g} (not timed)", file=sys.stderr); continue
            def f_fwd(f=f): return f()
            def f_fb(f=f):
                for p in plist: p.grad = None
                f().backward(ext)
            for ph in a.phases.split(","):
                med, mn, reps = measure(f_fwd if ph == "fwd" else f_fb, min_time)
                w.writerow([suite, cname, attrs, "pytorch", var, "-", ph, threads, reps, f"{med:.6g}", f"{mn:.6g}", f"{err_out:.6g}", f"{err_grad:.6g}", pe])
            continue
        fused = var == "script_fused"
        if var == "eager": f_fwd, f_fb = fwd, fwd_bwd
        else:
            torch._C._jit_override_can_fuse_on_cpu(fused); torch._C._jit_set_texpr_fuser_enabled(fused)
            try:
                names = list(m.inputs) + list(m.params) + list(m.const)
                def pure(*ts):
                    v = dict(zip(names, ts))
                    for op in m.spec["operations"]:
                        from logds.AGREE.experiments.commons.yaml_model import apply_op
                        v[op["name"]] = apply_op(op, [v[i] for i in op["inputs"]])
                    return v[m.output]
                t0 = time.perf_counter()
                tr = (torch.compile(pure, dynamic=False) if var == "compile" else torch.jit.trace(pure, tuple(list(m.inputs.values()) + list(m.params.values()) + list(m.const.values())), check_trace=False))
                t_build = (time.perf_counter() - t0) * 1e3
                args = tuple(list(m.inputs.values()) + list(m.params.values()) + list(m.const.values()))
                def f_fwd(): return tr(*args)
                def f_fb():
                    for p in plist: p.grad = None
                    o = tr(*args); o.backward(ext)
                t0 = time.perf_counter(); f_fwd(); t_ffwd = (time.perf_counter() - t0) * 1e3      # cold: the first forward (compile: tracing + code generation happen here)
                t0 = time.perf_counter(); f_fb(); t_ffb = (time.perf_counter() - t0) * 1e3        # cold: the first forward + backward
                for _ in range(4): f_fb()   # the profiling executor specialises the graph
                cold = (("cold_build", t_build), ("cold_first_fwd", t_ffwd), ("cold_first_fwd_bwd", t_ffb))
            except Exception as e:
                print(f"variant {var} unavailable for {cname}: {str(e)[:int(os.environ.get("ERRLEN","100"))]}", file=sys.stderr); continue
        if var != "eager":
            for ph, v in cold: w.writerow([suite, cname, attrs, "pytorch", var, "-", ph, threads, 1, f"{v:.6g}", f"{v:.6g}", f"{err_out:.6g}", f"{err_grad:.6g}", pe])
        for ph in a.phases.split(","):
            med, mn, reps = measure(f_fwd if ph == "fwd" else f_fb, min_time)
            w.writerow([suite, cname, attrs, "pytorch", var, "-", ph, threads, reps, f"{med:.6g}", f"{mn:.6g}", f"{err_out:.6g}", f"{err_grad:.6g}", pe])
    if a.csv: out.close()


main()
