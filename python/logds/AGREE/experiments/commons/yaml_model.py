"""Interpreter of the YAML model files shared with the C++ runner (src/examples/bench_yaml.cpp).

A model file is STRUCTURE only: inputs / parameters (name, shape, requires_grad), operations (type, name, inputs, params), the output node and the external gradient.
The tensors are a separate argument: a directory holding <name>.npy for every input and parameter (and ones/external-gradient files), so the same model runs on
different data (other densities, other seeds). The float64 reference is a third argument: a directory with out.npy and grad_<parameter>.npy. The vocabulary below is the subset of the C++ operator registry the benchmarks use; every entry has the SAME
semantics as its C++ namesake (Linear = X @ W + B, GELU = tanh approximation, ScalarAlgebra MUL/ADD, n-ary HadamardProduct / CellWiseSum, EinsteinSum).
"""
import os
import numpy as np
import torch
import torch.nn.functional as F
import yaml


def load_yaml(path):
    with open(path) as f:
        return yaml.safe_load(f)


def apply_op(op, args):
    t, p = op["type"], op.get("params") or {}
    if t == "Linear": return args[0] @ args[1] + args[2]
    if t == "GELU": return F.gelu(args[0], approximate="tanh")
    if t == "ScalarAlgebra":
        s = float(p["scalar"]); m = p["mode"].upper()
        return args[0] * s if m == "MUL" else args[0] + s
    if t == "Sigmoid": return torch.sigmoid(args[0])
    if t == "Tanh": return torch.tanh(args[0])
    if t == "ReLU": return torch.relu(args[0])
    if t == "HadamardProduct":
        r = args[0]
        for a in args[1:]: r = r * a
        return r
    if t in ("CellWiseSum", "NAndCellWiseSumOp"):
        r = args[0]
        for a in args[1:]: r = r + a
        return r
    if t == "EinsteinSum": return torch.einsum(p["equation"], *args)
    raise ValueError(f"operator {t} is not in the Python vocabulary of yaml_model.py")


class _SparseEin(torch.autograd.Function):
    """einsum with ONE parameter P held as a pre-built torch sparse tensor (the best hand-written Python for a sparse prototype matrix). The gradient of P is DENSE
    (as in the dense reference and the C++ tape: zero entries receive gradient too); the gradient of the other operand uses the sparse P."""
    @staticmethod
    def forward(ctx, eq, x, P, Ps):
        ctx.eq = eq; ctx.save_for_backward(x, P); ctx.Ps = Ps
        if eq == "bh,kh->bk": return torch.sparse.mm(Ps, x.t()).t()          # (P x^T)^T
        return torch.sparse.mm(Ps.t(), x.t()).t()                             # bk,kh->bh : (P^T s^T)^T = s P
    @staticmethod
    def backward(ctx, g):
        x, P = ctx.saved_tensors; Ps = ctx.Ps
        if ctx.eq == "bh,kh->bk": return None, torch.sparse.mm(Ps.t(), g.t()).t(), g.t() @ x, None   # dx = g P ; dP = g^T x
        return None, torch.sparse.mm(Ps, g.t()).t(), x.t() @ g, None                                  # ds = g P^T ; dP = s^T g


def apply_op_sparse(op, args, sparse):
    """apply_op with the parameters named in `sparse` ({name: torch sparse COO}) used through _SparseEin when the equation is one of the two prototype-memory shapes."""
    if op["type"] == "EinsteinSum" and len(args) == 2 and op["inputs"][1] in sparse and op["params"]["equation"] in ("bh,kh->bk", "bk,kh->bh"):
        return _SparseEin.apply(op["params"]["equation"], args[0], args[1], sparse[op["inputs"][1]])
    return apply_op(op, args)


def bind_symbols(declared, actual, syms):
    """Checks a declared shape (numbers or symbolic names such as B, H) against the real one and records / verifies each symbol's value."""
    if len(declared) != len(actual): raise ValueError(f"rank mismatch: declared {declared}, tensor {list(actual)}")
    for d, v in zip(declared, actual):
        if isinstance(d, int):
            if d != v: raise ValueError(f"dimension mismatch: declared {declared}, tensor {list(actual)}")
        elif syms.setdefault(d, v) != v: raise ValueError(f"symbol {d} is {syms[d]} elsewhere but {v} in {list(actual)}")


class Model:
    """The model file (graph, symbolic shapes) and the tensors (a directory of <name>.npy, optionally _external_grad.npy and ref/) are SEPARATE arguments, as in
    torch.jit: the graph loads without data and the dimension symbols are resolved when the tensors are bound. Parameters declared `init: ones|zeros` are
    created from the resolved symbols. `forward()` evaluates the operation list."""

    def __init__(self, model_path, tensors_dir, dtype=torch.float32):
        self.spec = load_yaml(model_path); self.dir = tensors_dir; self.dtype = dtype; self.syms = {}
        self.inputs, self.params, self.const = {}, {}, {}
        for n in self.spec["inputs"]:
            t = self.load(n["name"]); bind_symbols(n["shape"], t.shape, self.syms); self.inputs[n["name"]] = t
        pending = []
        for n in self.spec["parameters"]:
            if "init" in n: pending.append(n); continue
            t = self.load(n["name"]); bind_symbols(n["shape"], t.shape, self.syms)
            if n.get("requires_grad", True): t.requires_grad_(True); self.params[n["name"]] = t
            else: self.const[n["name"]] = t
        for n in pending:
            shape = [self.syms[d] if isinstance(d, str) else d for d in n["shape"]]
            t = torch.ones(shape, dtype=dtype) if n["init"] == "ones" else torch.zeros(shape, dtype=dtype)
            if n.get("requires_grad", True): t.requires_grad_(True); self.params[n["name"]] = t
            else: self.const[n["name"]] = t
        self.output = self.spec["output"]

    def load(self, name):
        return torch.from_numpy(np.ascontiguousarray(np.load(os.path.join(self.dir, name + ".npy")))).to(self.dtype).contiguous()

    def use_sparse(self, names):
        """Pre-builds torch sparse copies of the named parameters (values frozen: the benchmark never updates them); forward() then routes the matching einsums through them."""
        self.sparse = {n: self.params[n].detach().to_sparse() for n in names}

    def use_sparse_inputs(self, names, convert_each_call=False):
        """Inputs read through torch.sparse.mm by the Linear that consumes them: pre-built sparse copies (convert_each_call=False: the best hand-written Python when the data ARRIVES sparse), or the dense input
        converted inside every forward (True: what a dense-fed pipeline pays; the conversion is charged to the timing)."""
        self.sparse_in = {n: (None if convert_each_call else self.inputs[n].to_sparse()) for n in names}

    def forward(self, keep=False):
        v = {**self.inputs, **self.params, **self.const}; sp = getattr(self, "sparse", None); si = getattr(self, "sparse_in", None)
        for op in self.spec["operations"]:
            a = [v[i] for i in op["inputs"]]
            if si and op["type"] == "Linear" and op["inputs"][0] in si:
                xs = si[op["inputs"][0]]; v[op["name"]] = torch.sparse.mm(xs if xs is not None else a[0].to_sparse(), a[1]) + a[2]; continue
            v[op["name"]] = (apply_op_sparse(op, a, sp) if sp else apply_op(op, a))
        return v if keep else v[self.output]

    def external_grad(self, out):
        f = os.path.join(self.dir, "_external_grad.npy")
        return torch.from_numpy(np.load(f)).to(self.dtype) if os.path.exists(f) else torch.ones_like(out)

    def reference(self):
        """-> (out, {param: grad}) float64 arrays from <dir>/ref/, or None."""
        r = os.path.join(self.dir, "ref")
        if not os.path.exists(os.path.join(r, "out.npy")): return None
        return np.load(os.path.join(r, "out.npy")), {n: np.load(os.path.join(r, f"grad_{n}.npy")) for n in self.params}
