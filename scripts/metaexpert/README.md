# Dual-head runtime expert (median + scale), speed-first

f(x, a) -> (m, b): log-median and Laplace scale of y = ln t. Any model with `fit(ds)` / `predict(X, a) -> (m, b)` fits (`TorchDualHead` MLP with action embedding and optional ranking loss,
`TwoStageModel` for any sklearn regressor, `FunctionModel` for an existing callable). Loss = Laplace NLL + beta * hinge on the medians over ground-truth winning pairs (verdict: effect size >= 2 and |dX| > AT + RT*min).
Adjustments to the written formulation: MAD of y = ln2 * b (not b); the margin is relative (log space) with absolute floor AT; policy 'speed' (default) = fastest median among candidates with sigma/X <= eta_max,
4-state verdict on (a1, a2) as diagnosis only; 'conservative' (rank by U = X + sqrt2*sigma) kept as an option for comparison.

    python -m pytest scripts/metaexpert/tests -q                                   # mock-data tests (known medians/scales)
    python scripts/metaexpert/train_eval.py mock --out /tmp/m                      # end-to-end smoke run
    python scripts/metaexpert/train_eval.py train --table T.csv [T2.csv] --out DIR --model torch|forest|gbdt
    python scripts/metaexpert/train_eval.py eval --table T.csv --model-dir DIR
Evaluation is of f itself (not distilled): regret, best-pick %, tie-aware pick quality, status distribution, clear-winner precision, calibration (coverage of the 50 %/90 % intervals), pair accuracy.
The C++ decision path reads only the CART forest format; deploying the dual head there needs an export (not built).
