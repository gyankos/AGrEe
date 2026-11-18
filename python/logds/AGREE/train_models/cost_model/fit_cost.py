#!/usr/bin/env python3
"""Fit the constants of the einsum cost model to measured times.

The model is linear in its eight constants, so the coefficients of every constant per (workload, density) come from `cost_probe` (features.csv) and the
measured times from `bench_coo` (fitdata.csv):  dense  ~ mac*f_mac + copy*f_copy   (variant dense_own),
                                                sparse ~ scan*f_scan + node_sparse*f_node_sparse + node_dense*f_node_dense + inner*f_inner + seek*f_seek + term*f_term
                                                         (variant csf_join, the COO join with the tuned adaptive intersection).
Weighted non-negative least squares with weights 1/t (relative error). Prints the constants, the fit quality and, for every (workload, density),
whether the fitted model picks the faster of dense and sparse (regret = time lost when it does not).

usage: fit_cost.py features.csv fitdata.csv [--hold-out WORKLOAD,...]
"""
import csv, math, sys, collections
import numpy as np
from scipy.optimize import nnls

feat_f, data_f = sys.argv[1], sys.argv[2]
hold = set()
if "--hold-out" in sys.argv:
    hold = set(sys.argv[sys.argv.index("--hold-out") + 1].split(","))

EX_SCAN, EX_NNZ = 0.85, 11.4   # measured: cost_probe --measure-extract (ns per element scanned / per non-zero kept when a dense result is turned into a COO)
F = collections.defaultdict(dict)  # (workload, density) -> kind -> vector ; plus counts
CNT = {}
for r in csv.DictReader(open(feat_f)):
    v = [float(r[k]) for k in ("f_mac", "f_copy", "f_scan", "f_node_sparse", "f_node_dense", "f_inner", "f_seek", "f_term")]
    F[(r["workload"], float(r["density"]))][r["kind"]] = v
    CNT[(r["workload"], float(r["density"]))] = {k: float(r[k]) for k in ("out_cells", "out_elems", "sparse_numel", "sparse_nnz")}
T = collections.defaultdict(dict)  # (workload, density) -> variant -> ms
for r in csv.DictReader(open(data_f)):
    if r["phase"] == "total" and r["engine"] == "std" and r["median_ms"] not in ("", "unsupported"):
        T[(r["workload"], float(r["density"]))][r["variant"]] = float(r["median_ms"])

keys = sorted(k for k in T if k in F and all(v in T[k] for v in ("csf_join", "dense_own", "densify_then_dense")) and k[1] < 1.0)
train = [k for k in keys if k[0] not in hold]

def extract_ns(k):  # dense result -> COO
    c = CNT[k]
    return EX_SCAN * c["out_elems"] + EX_NNZ * min(c["out_cells"], c["out_elems"])

# 1) dense GEMM plan: mac, copy  (variant dense_own, dense inputs)
def wfit(rows, ys):
    A = np.array(rows, float); y = np.array(ys, float); w = 1.0 / y
    return nnls(A * w[:, None], y * w)[0]
cd = wfit([[F[k]["dense"][0], F[k]["dense"][1]] for k in train], [T[k]["dense_own"] * 1e6 for k in train])
# 2) densify: (densify_then_dense - dense_own) = zero-fill per element + scatter per non-zero
dd = [(k, (T[k]["densify_then_dense"] - T[k]["dense_own"]) * 1e6) for k in train]
dd = [(k, y) for k, y in dd if y > 2e4]
cz = wfit([[CNT[k]["sparse_numel"], CNT[k]["sparse_nnz"]] for k, y in dd], [y for k, y in dd])
# 3) sparse CSF join (variant csf_join): scan(=conversion, per nnz), node_sparse, node_dense, inner, seek, term, out_cell
names = ("scan", "node_sparse", "node_dense", "inner", "seek", "term")
idx = (2, 3, 4, 5, 6, 7)
ok = [k for k in train if F[k]["sparse"][0] >= 0 and T[k]["csf_join"] > 0.02]
cs = wfit([[F[k]["sparse"][i] for i in idx] + [CNT[k]["out_cells"]] for k in ok], [T[k]["csf_join"] * 1e6 for k in ok])
const = dict(mac=cd[0], copy=cd[1], zero=cz[0], scatter=cz[1], **dict(zip(names, cs[:6])), out_cell=cs[6])
print("fitted constants (ns):", ", ".join(f"{k}={v:.4g}" for k, v in const.items()))
print("set_einsum_cost_constants([%s])   # mac, copy, scan, node_sparse, node_dense, inner, seek, term" % ", ".join(f"{const[k]:.5g}" for k in ("mac", "copy", "scan", "node_sparse", "node_dense", "inner", "seek", "term")))
print("dispatcher constants: zero=%.4g scatter=%.4g out_cell=%.4g extract_scan=%.3g extract_nnz=%.3g" % (const["zero"], const["scatter"], const["out_cell"], EX_SCAN, EX_NNZ))

def pred_dense(k):  # COO in, COO out
    f = F[k]["dense"]; c = CNT[k]
    return const["mac"] * f[0] + const["copy"] * f[1] + const["zero"] * c["sparse_numel"] + const["scatter"] * c["sparse_nnz"] + extract_ns(k)
def pred_sparse(k):
    f = F[k]["sparse"]
    if f[0] < 0: return 1e300
    return sum(const[n] * f[i] for n, i in zip(names, idx)) + const["out_cell"] * CNT[k]["out_cells"]
def truth_dense(k): return T[k]["densify_then_dense"] * 1e6 + extract_ns(k)
def truth_sparse(k): return T[k]["csf_join"] * 1e6

def rel(ks, p, t):
    e = [abs(p(k) / t(k) - 1) for k in ks if p(k) < 1e299 and t(k) > 2e4]
    return (round(float(np.median(e)), 3), round(float(np.mean(e)), 3), round(float(max(e)), 3)) if e else None
print("\nrelative error of the predicted time (median, mean, max):")
print("  dense  (COO in/out)  train", rel(train, pred_dense, truth_dense))
print("  sparse (CSF join)    train", rel(train, pred_sparse, truth_sparse))
if hold:
    h = [k for k in keys if k[0] in hold]
    print("  dense  held-out", rel(h, pred_dense, truth_dense)); print("  sparse held-out", rel(h, pred_sparse, truth_sparse))

print("\ndecision check, COO in -> COO out (model = min of predicted; truth = min of measured; regret = time lost by the model's pick):")
print(f"{'workload':9s} {'density':>7s} {'dense ms':>9s} {'sparse ms':>9s} {'pred d':>8s} {'pred s':>8s}  model  truth  regret")
right = 0; regrets = []; wrong = []
for k in keys:
    td, ts = truth_dense(k) / 1e6, truth_sparse(k) / 1e6
    pd, ps = pred_dense(k) / 1e6, pred_sparse(k) / 1e6
    model = "dense" if pd <= ps else "sparse"; truth = "dense" if td <= ts else "sparse"
    reg = (td if model == "dense" else ts) / min(td, ts)
    right += model == truth; regrets.append(reg)
    if model != truth: wrong.append((k, reg))
    print(f"{k[0]:9s} {k[1]:7g} {td:9.3f} {ts:9.3f} {pd:8.3f} {ps:8.3f}  {model:6s} {truth:6s} {reg:5.2f}x" + ("  <-- wrong" if model != truth else "") + ("  (held out)" if k[0] in hold else ""))
print(f"\ncorrect decisions: {right}/{len(keys)}   geo-mean regret {math.exp(sum(map(math.log, regrets)) / len(regrets)):.3f}x   worst regret {max(regrets):.2f}x")
