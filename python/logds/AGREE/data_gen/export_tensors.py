#!/usr/bin/env python3
"""export_tensors.py - PyTorch tensors (dense or sparse) -> the case directory that `tune_routes measure` reads, i.e. the input of the whole training chain.

  tensors + einsum equation  --(this file)-->  <dir>/manifest2.csv + <case>.o<k>.{dims,keys,vals}.npy (sparse operand) / <case>.o<k>.npy (dense operand)
  <dir>  --(tune_routes measure, run_table.sh / run_experiment3.py table)-->  table_cells.csv.gz + table_reps.csv.gz  (route labels = measured ms, case features, repetitions)
  that table  --(agree_pipeline.py stage d)-->  experts.bin, student_{fwd,bwd}.txt, gateway*.txt   (and the cost model / estimates)

Which learned component reads what:
  experts, student, gateway, cost model : the route table above (labels = measured times; inputs = case_features(), computed by C++ from exactly these files).
  pre-gate (`meta_gate`)                : NOT from these files. `fit_gate measure --grid train|val` generates and times its own grid (spmm / chain3 / star / batched, densities, sizes, fwd + bwd)
                                          and `fit_gate train` fits the tree. To train it on YOUR tensors the grid in fit_gate.cpp must be extended with them (it reads no case directory today).

File format (the one gen_workloads.py / gen_experiments.py write, read by coo::load_coo / load_dense):
  sparse operand  <prefix>.dims.npy int64[rank], <prefix>.keys.npy int64[nnz] (flat ROW-MAJOR index, sorted, no duplicates), <prefix>.vals.npy float32[nnz]
  dense operand   <prefix>.npy float32[dims...] (C order)

Roles: an operand is stored S (COO) when it is a torch sparse tensor (coo / csr / csc / bsr / bsc), or when it is dense but `sparse_below` is given and its density is <= that value (the way
experiment 3 treats the star parameters); otherwise D. `roles` overrides both (one letter per operand). Explicit zeros are dropped. float64 / integer tensors are written as float32.

API
  export_case(out_dir, name, equation, tensors, roles=None, sparse_below=None, delivery="dense") -> manifest row (dict)
  export_cases(out_dir, [(name, equation, tensors), ...], ...)
  record_einsums(): context manager; every torch.einsum call inside it is captured as (equation, operands) -> `rec.cases` ; rec.export(out_dir) writes them (deduplicated by equation + shapes + nnz)
  load_case(out_dir, name) -> (equation, [torch dense tensors])  (the round trip used by --selftest)
CLI
  export_tensors.py SPEC.pt --out DIR [--sparse-below 0.2]   SPEC.pt = torch.save([{"name": str, "equation": str, "tensors": [Tensor, ...]}, ...])
  export_tensors.py --selftest
"""
import argparse, csv, os, re, sys, contextlib
import numpy as np

COLS = ["case", "family", "eq", "rank", "n", "numel", "density", "nnz", "R", "roles", "delivery"]
_SAFE = re.compile(r"[^A-Za-z0-9_.-]+")


def _torch():
    import torch
    return torch


def _as_numpy_operand(t, sparse_below, role):
    """-> (role, dims, keys|None, vals|None, dense|None) for one operand."""
    torch = _torch()
    if isinstance(t, np.ndarray): t = torch.from_numpy(t)
    if t.layout != torch.strided:
        c = t.to_sparse_coo().coalesce() if t.layout == torch.sparse_coo else t.to_sparse_coo().coalesce()
        dims = np.array(c.shape, np.int64); idx = c.indices().cpu().numpy(); vals = c.values().float().cpu().numpy()
        keys = np.ravel_multi_index(tuple(idx), tuple(dims)) if idx.shape[1] else np.zeros(0, np.int64)
        keep = vals != 0; keys, vals = keys[keep].astype(np.int64), vals[keep].astype(np.float32)
        o = np.argsort(keys, kind="stable"); keys, vals = keys[o], vals[o]
        if role == "D": return "D", dims, None, None, c.to_dense().float().cpu().numpy()
        return "S", dims, keys, vals, None
    a = t.detach().float().contiguous().cpu().numpy()
    if role == "S" or (role is None and sparse_below is not None and a.size and np.count_nonzero(a) / a.size <= sparse_below):
        keys = np.flatnonzero(a.reshape(-1)).astype(np.int64)
        return "S", np.array(a.shape, np.int64), keys, a.reshape(-1)[keys].astype(np.float32), None
    return "D", np.array(a.shape, np.int64), None, None, a


def classify(eq, nops):
    """The family label of a query (used by tune_routes --family and the report grouping; the learned models never read it)."""
    lhs, rhs = eq.replace(" ", "").split("->"); ops = lhs.split(",")
    if nops == 2: return "outer2" if not (set(ops[0]) & set(ops[1])) else "batched"
    if nops == 3:
        if rhs == "" and all(len(set(o) & set("".join(ops[:i] + ops[i + 1:]))) >= 1 for i, o in enumerate(ops)): return "triangle"
        shared_all = set(ops[0]) & set(ops[1]) & set(ops[2])
        if shared_all and len(rhs) <= len(shared_all): return "star"
        return "chain3"
    return "other"


def export_case(out_dir, name, equation, tensors, roles=None, sparse_below=None, delivery="dense"):
    os.makedirs(out_dir, exist_ok=True); name = _SAFE.sub("_", name)
    if roles is not None and len(roles) != len(tensors): raise ValueError("roles needs one letter per operand")
    parts = [_as_numpy_operand(t, sparse_below, None if roles is None else roles[k]) for k, t in enumerate(tensors)]
    for k, (role, dims, keys, vals, dense) in enumerate(parts):
        pre = os.path.join(out_dir, f"{name}.o{k}")
        for suf in (".npy", ".dims.npy", ".keys.npy", ".vals.npy", ".coords.npy"):
            if os.path.lexists(pre + suf): os.remove(pre + suf)
        if role == "S":
            np.save(pre + ".dims.npy", dims); np.save(pre + ".keys.npy", keys); np.save(pre + ".vals.npy", vals)
        else:
            np.save(pre + ".npy", np.ascontiguousarray(dense, dtype=np.float32))
    rl = "".join(p[0] for p in parts)
    first = next((k for k, p in enumerate(parts) if p[0] == "S"), int(np.argmax([int(np.prod(p[1])) for p in parts])))
    numel = int(np.prod(parts[first][1])); nnz = len(parts[first][2]) if parts[first][0] == "S" else int(np.count_nonzero(parts[first][4]))
    dn = [p for p in parts if p[0] == "D"]
    row = dict(case=name, family=classify(equation, len(parts)), eq=equation.replace(" ", ""), rank=max(len(p[1]) for p in parts), n=int(max(max(p[1]) for p in parts)), numel=numel,
               density=nnz / max(numel, 1), nnz=nnz, R=int(dn[-1][1][-1]) if dn else 0, roles=rl, delivery=delivery)
    _merge_manifest(out_dir, row); return row


def _merge_manifest(out_dir, row):
    path = os.path.join(out_dir, "manifest2.csv"); rows = {}
    if os.path.exists(path):
        with open(path, newline="") as f:
            for r in csv.DictReader(f): rows[r["case"]] = r
    rows[row["case"]] = row
    tmp = path + ".tmp"
    with open(tmp, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=COLS, extrasaction="ignore"); w.writeheader()
        for r in rows.values(): w.writerow(r)
    os.replace(tmp, path)


def export_cases(out_dir, cases, **kw):
    return [export_case(out_dir, n, e, t, **kw) for n, e, t in cases]


class _Recorder:
    def __init__(self): self.cases, self._seen = [], set()
    def add(self, eq, ops):
        torch = _torch(); ops = [o for o in ops if isinstance(o, torch.Tensor)]
        sig = (eq.replace(" ", ""), tuple((tuple(o.shape), str(o.layout), int(o._nnz()) if o.layout != torch.strided else int(torch.count_nonzero(o))) for o in ops))
        if sig in self._seen: return
        self._seen.add(sig); self.cases.append((f"rec{len(self.cases):04d}", eq, [o.detach() for o in ops]))
    def export(self, out_dir, **kw): return export_cases(out_dir, self.cases, **kw)


@contextlib.contextmanager
def record_einsums():
    """Capture every torch.einsum(equation, *operands) made inside the block (tensor operands only; the equation must be the string form)."""
    torch = _torch(); rec = _Recorder(); orig = torch.einsum; orig_f = torch.functional.einsum
    def spy(eq, *ops):
        if isinstance(eq, str):
            flat = list(ops[0]) if len(ops) == 1 and isinstance(ops[0], (list, tuple)) else list(ops)
            rec.add(eq, flat)
        return orig(eq, *ops)
    torch.einsum = spy; torch.functional.einsum = spy
    try: yield rec
    finally: torch.einsum = orig; torch.functional.einsum = orig_f


def load_case(out_dir, name):
    torch = _torch()
    with open(os.path.join(out_dir, "manifest2.csv"), newline="") as f: r = next(x for x in csv.DictReader(f) if x["case"] == name)
    ts = []
    for k, role in enumerate(r["roles"]):
        pre = os.path.join(out_dir, f"{name}.o{k}")
        if role == "D": ts.append(torch.from_numpy(np.load(pre + ".npy")))
        else:
            dims = np.load(pre + ".dims.npy"); keys = np.load(pre + ".keys.npy"); vals = np.load(pre + ".vals.npy")
            a = np.zeros(int(np.prod(dims)), np.float32); a[keys] = vals; ts.append(torch.from_numpy(a.reshape(tuple(dims))))
    return r["eq"], ts


def _selftest():
    import tempfile, torch
    g = torch.Generator().manual_seed(1)
    def sp(shape, d): return (torch.randn(*shape, generator=g) * (torch.rand(*shape, generator=g) < d))
    with tempfile.TemporaryDirectory() as td:
        X = sp((40, 30), 0.1); W = torch.randn(30, 8, generator=g)
        S1, S2, S3 = (sp((12, 5, 6), 0.2) for _ in range(3))
        export_case(td, "spmm_coo", "bi,ih->bh", [X.to_sparse(), W])
        export_case(td, "spmm_csr", "bi,ih->bh", [X.to_sparse_csr(), W])
        export_case(td, "spmm_dense_auto", "bi,ih->bh", [X, W], sparse_below=0.2)
        export_case(td, "star", "sbx,sby,sbz->s", [S1, S2, S3], sparse_below=0.5)
        for nm, ts, eq in (("spmm_coo", [X, W], "bi,ih->bh"), ("spmm_csr", [X, W], "bi,ih->bh"), ("spmm_dense_auto", [X, W], "bi,ih->bh"), ("star", [S1, S2, S3], "sbx,sby,sbz->s")):
            e2, back = load_case(td, nm); assert e2 == eq
            assert all(torch.equal(a, b) for a, b in zip(ts, back)), nm
            assert torch.allclose(torch.einsum(eq, *ts), torch.einsum(e2, *back))
        rows = list(csv.DictReader(open(os.path.join(td, "manifest2.csv"))))
        assert {r["case"]: r["roles"] for r in rows} == {"spmm_coo": "SD", "spmm_csr": "SD", "spmm_dense_auto": "SD", "star": "SSS"}, rows
        assert {r["family"] for r in rows} == {"batched", "star"}, rows
        with record_einsums() as rec:
            torch.einsum("bi,ih->bh", X, W); torch.einsum("bi,ih->bh", X, W); torch.einsum("bik,bkj->bij", sp((3, 4, 5), .3), torch.randn(3, 5, 2))
        assert len(rec.cases) == 2; rec.export(td)
        assert sum(1 for _ in open(os.path.join(td, "manifest2.csv"))) == 1 + 4 + 2
    print("selftest ok")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("spec", nargs="?"); ap.add_argument("--out"); ap.add_argument("--sparse-below", type=float, default=None); ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    if a.selftest: return _selftest()
    if not a.spec or not a.out: ap.error("SPEC.pt and --out are required")
    torch = _torch(); spec = torch.load(a.spec)
    rows = export_cases(a.out, [(s["name"], s["equation"], s["tensors"]) for s in spec], sparse_below=a.sparse_below)
    print(f"{len(rows)} cases -> {a.out}/manifest2.csv")


if __name__ == "__main__": main()
