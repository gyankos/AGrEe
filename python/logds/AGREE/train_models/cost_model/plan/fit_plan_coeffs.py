"""Regression of the plan cost coefficients on measured times.

The plan cost is LINEAR in the coefficients (ProgramCost::features, dot kCoeffNames), so  time_ns ~ F @ k  with k >= 0 (non-negative least squares) and relative errors weighted equally
(each row divided by its time: a 100 ns case counts as much as a 100 ms one).  A coefficient whose feature column is all zero in the data cannot be fitted: it is reported and keeps its default.
  fit_plan_coeffs.py fit CSV [CSV ...]            -> prints the fitted values (one line, kCoeffNames order) and the relative errors; writes nothing
  fit_plan_coeffs.py agree CSV_A CSV_B            -> prints a 0/1 mask per coefficient: 1 only if two sessions give it within TOL (default 15 %); exit 1 if none
Run through scripts/fit_plan_coeffs.sh, which pins, measures twice, and writes the coefficient file with the C++ writer (one format, one fingerprint)."""
import csv, sys, os
import numpy as np
from scipy.optimize import nnls

TOL = float(os.environ.get("TOL", "0.15"))

def load(paths):
    rows = []
    for p in paths:
        with open(p, newline="") as f:
            rows += list(csv.DictReader(f))
    names = [k[2:] for k in rows[0] if k.startswith("f_")]
    F = np.array([[float(r["f_" + n]) for n in names] for r in rows])
    # times in units of the clock reference measured next to each case (ns per vector FMA): a core-speed state change between cases or sessions cancels; `unit` = the median clock converts back to ns
    clk = np.array([float(r["clock_ns"]) for r in rows]); t = np.array([float(r["time_ns"]) for r in rows]) / clk
    return names, F, t, rows, float(np.median(clk))

def fit(paths):
    names, F, t, rows, unit = load(paths)
    use = F.any(axis=0)
    w = 1.0 / t
    k, _ = nnls(F[:, use] * w[:, None], t * w)
    full = np.full(len(names), np.nan); full[use] = k
    pred = F[:, use] @ k
    err = np.abs(pred - t) / t
    return names, full, err, rows, unit

def main():
    if len(sys.argv) >= 3 and sys.argv[1] == "fit":
        names, k, err, rows, unit = fit(sys.argv[2:]); k = k * unit   # back to ns at the median clock state of these sessions
        for n, v in zip(names, k): print(f"# {n:16s} {'(no data: keeps the default)' if np.isnan(v) else v}", file=sys.stderr)
        print(f"# relative error: median {np.median(err):.3f}  p90 {np.quantile(err, .9):.3f}  max {err.max():.3f}", file=sys.stderr)
        print(" ".join("nan" if np.isnan(v) else repr(float(v)) for v in k)); return 0
    if len(sys.argv) == 4 and sys.argv[1] == "agree":
        # per coefficient: accepted only if both sessions fitted it and agree within TOL (a weakly identified or noisy one keeps its default and is reported, never written)
        _, a, _, _, _ = fit([sys.argv[2]]); _, b, _, _, _ = fit([sys.argv[3]])   # dimensionless (clock units): compared as they are
        mask = []
        for i, (x, y) in enumerate(zip(a, b)):
            if np.isnan(x) or np.isnan(y): mask.append(0); print(f"coefficient {i}: no data in one session: default", file=sys.stderr)
            elif abs(x - y) > TOL * max(abs(x), abs(y)): mask.append(0); print(f"coefficient {i}: {x:.4g} vs {y:.4g} (> {TOL:.0%}): noisy, default kept", file=sys.stderr)
            else: mask.append(1)
        print(" ".join(map(str, mask))); return 0 if any(mask) else 1
    print(__doc__); return 2

sys.exit(main())
