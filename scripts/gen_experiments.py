#!/usr/bin/env python3
"""Writes the benchmark experiments: experiments/jit.yaml and experiments/jit_einsum.yaml, one model file per case, every tensor as .npy, and the float64
reference (output and parameter gradients) of each case. Both runners (src/examples/bench_yaml.cpp, python/examples/bench_yaml.py) read these files.

Layout: models/*.yaml (graph + SYMBOLIC shapes, no data), tensors/<case>/<name>.npy (+ ref/<kind>/out.npy, grad_<p>.npy), jit*.yaml (cases = model + tensors dir + attrs).
Model and tensors are independent arguments (torch.jit style): a model loads without data and the symbols are bound when the tensors are.

  Layout: experiments/{jit,jit_einsum}.yaml (config: suite, defaults, cases[{id, attrs, model, tensors, reference}]), experiments/jit/<id>.yaml and
  experiments/jit_einsum/<id>.yaml (model STRUCTURE only), experiments/tensors/<id>/<name>.npy (inputs and parameters, shared by both models),
  experiments/ref/<id>/{out,grad_<parameter>}.npy (float64 truth, valid for both models: they compute the same function).

  jit.yaml         the ORIGINAL scalability benchmark (python/examples/bench_scalability.py, bench_scalability.cpp): 18 sweep points x {fwd, fwd_bwd} = 36 rows.
                   gated MLP: x0 = Linear(X); layer l: a = GELU(Linear(x)) * 0.5 + 0.1; x = x + Sigmoid(Linear(a)) * Tanh(Linear(a)) * a; out = Linear(x)
  jit_einsum.yaml  its EXACT extension: same points, same weights, same input; every Linear(x, W, b) becomes three EinsteinSum-based nodes
                   EinsteinSum("bi,ih->bh", x, W)  +  EinsteinSum("b,ih->bh", ones, b[1,H])  +  CellWiseSum   (the function is identical, bias included).
                   --density D prunes the weight matrices (random mask, keep fraction D) in BOTH the model and its reference, producing jit_einsum_dD.yaml
                   (the sparse operand of the einsum is then a parameter; pass --input-density to also sparsify X).

    python scripts/gen_experiments.py [--out experiments] [--quick] [--density 0.1] [--input-density 0.1]
"""
import argparse, os, sys, zlib
import numpy as np
import torch
import yaml

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "python", "examples"))
from yaml_model import Model

K_IN, K_OUT = 64, 16


def sweeps(quick):
    if quick:
        return [("batch", 2, 32, b) for b in (8, 64, 256)] + [("width", 2, w, 32) for w in (16, 64)] + [("depth", d, 32, 32) for d in (1, 4)]
    return ([("batch", 4, 128, b) for b in (8, 32, 128, 512, 2048, 8192)] + [("width", 4, w, 128) for w in (16, 32, 64, 128, 256, 512)] +
            [("depth", d, 64, 64) for d in (1, 2, 4, 8, 16, 32)])


def randn(n, seed, scale):
    return (np.random.RandomState(seed).randn(n) * scale).astype(np.float32)


def weights(depth, width):
    """Same names, shapes and scales as bench_scalability.cpp (Params)."""
    L, s = [], 0
    def add(n, sh, scale):
        nonlocal s; s += 1; L.append((n, sh, randn(int(np.prod(sh)), s, scale)))
    add("Win", (K_IN, width), 1 / np.sqrt(K_IN)); add("bin", (1, width), 0.0)
    for l in range(depth):
        for k in ("W", "Wu", "Wv"): add(f"{k}{l}", (width, width), 0.5 / np.sqrt(width))
        for k in ("b", "bu", "bv"): add(f"{k}{l}", (1, width), 0.01)
    add("Wout", (width, K_OUT), 1 / np.sqrt(width)); add("bout", (1, K_OUT), 0.0)
    return L


def gated_ops(depth, linear):
    """Operation list of the gated MLP; `linear(name, x, W, b)` returns the operations of one affine map."""
    ops = linear("x0", "X", "Win", "bin"); x = "x0"
    for l in range(depth):
        s = str(l)
        ops += linear("z" + s, x, "W" + s, "b" + s)
        ops += [dict(type="GELU", name="g" + s, inputs=["z" + s]), dict(type="ScalarAlgebra", name="m" + s, inputs=["g" + s], params=dict(mode="MUL", scalar=0.5)),
                dict(type="ScalarAlgebra", name="a" + s, inputs=["m" + s], params=dict(mode="ADD", scalar=0.1))]
        ops += linear("u" + s, "a" + s, "Wu" + s, "bu" + s) + [dict(type="Sigmoid", name="su" + s, inputs=["u" + s])]
        ops += linear("v" + s, "a" + s, "Wv" + s, "bv" + s) + [dict(type="Tanh", name="sv" + s, inputs=["v" + s])]
        ops += [dict(type="HadamardProduct", name="h1_" + s, inputs=["su" + s, "sv" + s]), dict(type="HadamardProduct", name="h2_" + s, inputs=["h1_" + s, "a" + s]),
                dict(type="CellWiseSum", name=f"x{l + 1}", inputs=[x, "h2_" + s])]
        x = f"x{l + 1}"
    ops += linear("out", x, "Wout", "bout")
    return ops


def lin_plain(name, x, W, b): return [dict(type="Linear", name=name, inputs=[x, W, b])]


def lin_einsum(name, x, W, b):   # ones_B is [B,1]: the bias is an outer product over a size-1 index, so the biases keep their [1,H] files
    return [dict(type="EinsteinSum", name=name + "_mm", inputs=[x, W], params=dict(equation="bi,ih->bh")),
            dict(type="EinsteinSum", name=name + "_bias", inputs=["ones_B", b], params=dict(equation="bo,oh->bh")),
            dict(type="CellWiseSum", name=name, inputs=[name + "_mm", name + "_bias"])]


def model_spec(depth, einsum):
    """Graph with SYMBOLIC shapes only (B = batch, H = width): no tensor, no file; the same model file serves every batch / width."""
    ps = [dict(name="Win", shape=[K_IN, "H"]), dict(name="bin", shape=[1, "H"])]
    for l in range(depth):
        ps += [dict(name=f"{k}{l}", shape=["H", "H"]) for k in ("W", "Wu", "Wv")] + [dict(name=f"{k}{l}", shape=[1, "H"]) for k in ("b", "bu", "bv")]
    ps += [dict(name="Wout", shape=["H", K_OUT]), dict(name="bout", shape=[1, K_OUT])]
    if einsum: ps.append(dict(name="ones_B", shape=["B", 1], init="ones", requires_grad=False))
    for p in ps: p.setdefault("requires_grad", True)
    return dict(inputs=[dict(name="X", shape=["B", K_IN])], parameters=ps, operations=gated_ops(depth, lin_einsum if einsum else lin_plain), output="out", external_grad="ones")


EINSUM_MODELS = {
    "spmm":    dict(inputs=[("X", ["B", "I"])], params=[("W", ["I", "H"])], eq="bi,ih->bh"),
    "chain3":  dict(inputs=[("X", ["B", "I"])], params=[("W1", ["I", "H"]), ("W2", ["H", "K"])], eq="bi,ih,hk->bk"),
    "star":    dict(inputs=[("X", ["S", "Bd", "Xd"])], params=[("P2", ["S", "Bd", "Xd"]), ("P3", ["S", "Bd", "Xd"])], eq="sbx,sby,sbz->s"),
    "batched": dict(inputs=[("X", ["Bb", "I", "K"])], params=[("D", ["Bb", "K", "J"])], eq="bik,bkj->bij"),
}


def einsum_tensors(wl, n, d):
    """Same shapes / distributions as the old src/examples/bench_engine.cpp workloads: sparse operands are dense arrays with a fraction d of non-zeros."""
    rs = np.random.RandomState
    def sp(shape, seed): r = rs(seed); return ((r.rand(*shape) * 2 - 1) * (r.rand(*shape) < d)).astype(np.float32)
    def dn(shape, seed, sc): return (rs(seed).randn(*shape) * sc).astype(np.float32)
    if wl == "spmm": return dict(X=sp((1024, n), 2), W=dn((n, 64), 1, 0.05))
    if wl == "chain3": return dict(X=sp((1024, n), 2), W1=dn((n, 64), 1, 0.05), W2=dn((64, 32), 3, 0.1))
    if wl == "star": return dict(X=sp((n, 8, 16), 4), P2=sp((n, 8, 16), 5), P3=sp((n, 8, 16), 6))
    return dict(X=sp((8, n, 128), 2), D=dn((8, 128, 32), 7, 0.1))


def gen_einsum(root, quick):
    grid = [(w, n, d) for n in ((512, 2048) if quick else (512, 2048, 8192)) for d in (0.1, 0.01, 0.001) for w in ("spmm", "chain3")]
    grid += [("star", n, d) for n in ((64, 512) if quick else (64, 512, 4096)) for d in (0.3, 0.1, 0.01)]
    grid += [("batched", n, d) for n in ((64, 256) if quick else (64, 256, 1024)) for d in (0.1, 0.01, 0.001)]
    cases = []
    for wl, n, d in grid:
        spec = EINSUM_MODELS[wl]
        mpath = os.path.join(root, "models", f"einsum_{wl}.yaml"); os.makedirs(os.path.dirname(mpath), exist_ok=True)
        with open(mpath, "w") as fh:
            yaml.safe_dump(dict(inputs=[dict(name=k, shape=s) for k, s in spec["inputs"]], parameters=[dict(name=k, shape=s, requires_grad=True) for k, s in spec["params"]],
                                operations=[dict(type="EinsteinSum", name="out", inputs=[k for k, _ in spec["inputs"]] + [k for k, _ in spec["params"]], params=dict(equation=spec["eq"]))],
                                output="out", external_grad="ones"), fh, sort_keys=False, default_flow_style=None, width=200)
        cid = f"{wl}_n{n}_d{d:g}"; tdir = os.path.join(root, "tensors", cid); os.makedirs(tdir, exist_ok=True)
        T = einsum_tensors(wl, n, d)
        shared = os.path.join(root, "tensors", "_shared"); os.makedirs(shared, exist_ok=True)
        for k, arr in T.items():
            if k == "X" or k.startswith("P"):   # the big sparse operand is stored once per (shape, density, seed) and linked
                f = os.path.join(shared, f"{'x'.join(map(str, arr.shape))}_{k}_{wl if wl in ('star',) else 'x'}_d{d:g}.npy")
                if not os.path.exists(f): np.save(f, arr)
                link = os.path.join(tdir, k + ".npy")
                if os.path.lexists(link): os.remove(link)
                os.symlink(os.path.relpath(f, tdir), link)
            else: np.save(os.path.join(tdir, k + ".npy"), arr)
        for k, arr in T.items():   # the sparse INPUT also as COO files (<name>.dims/.keys/.vals.npy, the npy_io.hpp format): bench_yaml --sparse-inputs binds them as the primary representation
            if k == "X":
                keys = np.flatnonzero(arr.reshape(-1)).astype(np.int64)
                for suf, val in (("dims", np.array(arr.shape, np.int64)), ("keys", keys), ("vals", arr.reshape(-1)[keys].astype(np.float32))): np.save(os.path.join(tdir, f"X.{suf}.npy"), val)
        m = Model(mpath, tdir, dtype=torch.float64)
        out = m.forward(); out.backward(m.external_grad(out))
        rd = os.path.join(tdir, "ref"); os.makedirs(rd, exist_ok=True)
        np.save(os.path.join(rd, "out.npy"), out.detach().numpy())
        for k, t in m.params.items(): np.save(os.path.join(rd, f"grad_{k}.npy"), t.grad.numpy())
        cases.append(dict(id=cid, attrs=dict(workload=wl, n=n, density=d), model=os.path.relpath(mpath, root), tensors=os.path.relpath(tdir, root), reference=os.path.relpath(rd, root)))
        print("wrote", cid, file=sys.stderr)
    with open(os.path.join(root, "einsum.yaml"), "w") as fh:
        yaml.safe_dump(dict(suite="einsum_sparse", defaults=dict(min_time=0.3, threads=1), cases=cases), fh, sort_keys=False, default_flow_style=None, width=200)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--out", default="experiments"); ap.add_argument("--quick", action="store_true")
    ap.add_argument("--density", type=float, default=1.0, help="keep fraction of the weight matrices (einsum extension)"); ap.add_argument("--input-density", type=float, default=1.0)
    ap.add_argument("--suite", default="all", choices=["all", "jit", "einsum"], help="jit = jit.yaml + jit_einsum.yaml (the original MLP and its einsum extension); einsum = einsum.yaml (single-node sparse workloads)")
    a = ap.parse_args(); root = a.out; os.makedirs(root, exist_ok=True)
    if a.suite == "einsum": gen_einsum(root, a.quick); return
    dens = a.density < 1.0 or a.input_density < 1.0
    sfx = f"_d{a.density:g}_i{a.input_density:g}" if dens else ""
    seen, cases = {}, {"jit": [], "jit_einsum": []}
    for sweep, d, w, b in sweeps(a.quick):
        cid = f"L{d}_H{w}_B{b}" + sfx
        if cid in seen: seen[cid].append(sweep); continue
        seen[cid] = [sweep]
        tdir = os.path.join(root, "tensors", cid); os.makedirs(tdir, exist_ok=True)
        X = randn(b * K_IN, 99, 1.0).reshape(b, K_IN)
        if a.input_density < 1.0: X = X * (np.random.RandomState(7).rand(*X.shape) < a.input_density)
        np.save(os.path.join(tdir, "X.npy"), X.astype(np.float32))
        for n, sh, v in weights(d, w):
            arr = v.reshape(sh)
            if a.density < 1.0 and n.startswith("W"): arr = arr * (np.random.RandomState(zlib.crc32(n.encode())).rand(*sh) < a.density)
            np.save(os.path.join(tdir, f"{n}.npy"), arr.astype(np.float32))
        for kind in ("jit", "jit_einsum"):
            if dens and kind == "jit": continue
            mpath = os.path.join(root, "models", f"{kind}_L{d}.yaml"); os.makedirs(os.path.dirname(mpath), exist_ok=True)
            with open(mpath, "w") as fh: yaml.safe_dump(model_spec(d, kind == "jit_einsum"), fh, sort_keys=False, default_flow_style=None, width=200)
            m = Model(mpath, tdir, dtype=torch.float64)    # float32 files promoted: the reference sees exactly the data both runners load
            out = m.forward(); out.backward(m.external_grad(out))
            rd = os.path.join(tdir, "ref", kind); os.makedirs(rd, exist_ok=True)   # reference per model kind: gradients differ in structure only for ones_B (not a param)
            np.save(os.path.join(rd, "out.npy"), out.detach().numpy())
            for n, t in m.params.items(): np.save(os.path.join(rd, f"grad_{n}.npy"), t.grad.numpy())
            cases[kind].append(dict(id=cid, attrs=dict(sweep="+".join(seen[cid]), depth=d, width=w, batch=b, wdensity=a.density, idensity=a.input_density),
                                    model=os.path.relpath(mpath, root), tensors=os.path.relpath(tdir, root), reference=os.path.relpath(rd, root)))
        print("wrote", cid, file=sys.stderr)
    for kind, suite in (("jit", "jit_gated_mlp"), ("jit_einsum", "jit_gated_mlp_einsum")):
        if not cases[kind]: continue
        with open(os.path.join(root, kind + sfx + ".yaml"), "w") as fh:
            yaml.safe_dump(dict(suite=suite + sfx, defaults=dict(min_time=0.3, threads=1), cases=cases[kind]), fh, sort_keys=False, default_flow_style=None, width=200)
    if a.suite == "all" and not dens: gen_einsum(root, a.quick)


main()
