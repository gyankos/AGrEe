"""End-to-end test of the nanobind front-end: builds graphs from Python, runs the C++ engine, checks the JIT.

    cmake -S . -B build -DLOGDS_BUILD_PYTHON=ON && cmake --build build --target logds_core
    PYTHONPATH=build/python python -m logds.AGREE.tests.test_agree
"""
import sys

import numpy as np

from logds import AGREE as agree

failures = 0


def check(label, ok, detail=""):
    global failures
    failures += not ok
    print(f"{label:<58} {'OK' if ok else 'MISMATCH'} {detail}")


def test_jit_graph(backend):
    """Port of test_jit.py: the optimised tape must give the same forward values and parameter gradients."""
    x = agree.randn(backend, (32, 4), seed=42)

    def build():
        b = agree.TapeBuilder(backend)
        b.register_input("X", ["B", 4])
        b.register_parameter("W_Shared", agree.randn(backend, (4, 2), seed=42) * 0.1)
        b.register_parameter("B_Shared", np.zeros((1, 2), np.float32))
        b.register_parameter("W_Direct", agree.randn(backend, (4, 1), seed=43) * 0.1)
        b.register_parameter("B_Direct", np.zeros((1, 1), np.float32))
        b.add_operation("Linear", "Logits", ["X", "W_Shared", "B_Shared"])
        b.add_operation("Sigmoid", "Prob_Out", ["Logits"])
        b.add_operation("Slice", "Atom_A", ["Prob_Out"], dim=1, start=0, end=1)
        b.add_operation("Slice", "Atom_B", ["Prob_Out"], dim=1, start=1, end=2)
        b.add_operation("ProductAnd", "And_Fuzzy", ["Atom_A", "Atom_B"])
        b.add_operation("Logit", "Clause_1_Logit", ["And_Fuzzy"])
        b.add_operation("Linear", "Lin_Direct", ["X", "W_Direct", "B_Direct"])
        b.add_operation("NAndCellWiseSumOp", "Sum_Block", ["Clause_1_Logit", "Lin_Direct"])
        b.add_operation("ScalarAlgebra", "Final_Algebra", ["Sum_Block"], mode="MUL", scalar=2.5)
        return b

    results = {}
    for optimize in (False, True):
        tape = build().build(optimize)
        tape.set_verbose(False)
        out = tape.transform({"X": x})
        tape.backward_with_multiple_external_grads({k: np.ones_like(v) for k, v in out.items()})
        results[optimize] = (out, {p: tape.tensor_grad(p) for p in ("W_Shared", "B_Shared", "W_Direct", "B_Direct")}, tape.jit_report())
    (o0, g0, _), (o1, g1, log) = results[False], results[True]
    fwd = max(float(np.abs(o0[k] - o1[k]).max()) for k in o0)
    bwd = max(float(np.abs(g0[k] - g1[k]).max()) for k in g0)
    check(f"[{backend}] JIT == plain, graph of test_jit.py", fwd < 1e-6 and bwd < 1e-5, f"fwd {fwd:.1e} bwd {bwd:.1e} | {log[0]}")
    return o0, g0


def test_backends_agree():
    o_std, g_std = test_jit_graph("std")
    if "numcpp" in agree._BACKENDS:
        o_np, g_np = test_jit_graph("numcpp")
        d = max(float(np.abs(o_std[k] - o_np[k]).max()) for k in o_std)
        check("std vs numcpp backend: same forward", d < 1e-5, f"max diff {d:.1e}")


def test_loss_gradient():
    pred = np.random.default_rng(0).uniform(0.1, 0.9, (8, 1)).astype(np.float32)
    target = (np.random.default_rng(1).uniform(size=(8, 1)) < 0.4).astype(np.float32)
    loss = agree.make_loss("std", "dice_f1")
    g = loss.backward(pred, target)
    eps = 1e-3

    def L(p):
        i, s = float((p * target).sum()), float(p.sum() + target.sum())
        return 1.0 - (2.0 * i + 1e-6) / (s + 1e-6)

    num = np.array([(L(pred + eps * np.eye(8, 1, -k, dtype=np.float32)) - L(pred - eps * np.eye(8, 1, -k, dtype=np.float32))) / (2 * eps) for k in range(8)]).reshape(8, 1)
    check("dice_f1 loss gradient vs finite differences", float(np.abs(g - num).max()) < 5e-3, f"max err {float(np.abs(g - num).max()):.1e}")


def test_dormant_relu():
    """main.cpp experiment: AdamW cannot revive a dead ReLU, GradMax can."""
    x = np.array([[-2.0, -3.0], [-1.5, -4.0]], np.float32)
    y = np.ones((2, 2), np.float32)
    res = {}
    for opt, hp in (("AdamW", dict(lr=0.1, weight_decay=0.0)), ("GradMax", dict(lr=0.1, weight_decay=0.0, growth_rate=0.2, threshold=1e-3))):
        b = agree.TapeBuilder("std")
        b.register_input("X_Input", ["B", 2]).register_parameter("W_Dormant", np.zeros((2, 2), np.float32)).register_parameter("B_Dormant", np.zeros((1, 2), np.float32))
        b.add_operation("Linear", "Linear_Layer", ["X_Input", "W_Dormant", "B_Dormant"])
        b.add_operation("ReLU", "ReLU_Output", ["Linear_Layer"], parents=["Linear_Layer"])
        tape = b.build()
        tape.set_verbose(False)
        o = tape.create_optimizer(opt, **hp)
        mae = agree.make_loss("std", "mae")
        for _ in range(10):
            tape.forward({"X_Input": x})
            tape.add_loss("ReLU_Output", mae, y)
            tape.backward()
            o.clip_grad_and_step(0.5)
        res[opt] = float(tape.tensor_data("ReLU_Output").sum())
    check("AdamW leaves the dead ReLU at 0, GradMax revives it", res["AdamW"] == 0.0 and res["GradMax"] > 0.0, f"{res}")


def test_grad_clip_gates_merge(backend):
    """Product trees are merged by the JIT only when gradient clipping is switched off (set_grad_clip(None, None))."""
    x = agree.randn(backend, (32, 4), seed=42)
    res = {}
    for label, clip in (("default", None), ("off", (None, None))):
        b = agree.TapeBuilder(backend)
        if clip is not None:
            b.set_grad_clip(*clip)
        b.register_input("X", ["B", 4])
        for i, n in enumerate("abc"):
            b.register_parameter(f"W{n}", agree.randn(backend, (4, 3), seed=i + 1) * 0.5)
            b.register_parameter(f"B{n}", np.zeros((1, 3), np.float32))
            b.add_operation("Linear", n, ["X", f"W{n}", f"B{n}"])
        b.add_operation("HadamardProduct", "t1", ["a", "b"]).add_operation("HadamardProduct", "t2", ["t1", "c"])
        plain, fused = b.build(False), b.build(True)
        for t in (plain, fused):
            t.set_verbose(False)
        yp, yf = plain.transform({"X": x})["t2"], fused.transform({"X": x})["t2"]
        res[label] = (any("merge" in l for l in fused.jit_report()), float(np.abs(yp - yf).max()))
    check(f"[{backend}] Hadamard merge: not with default clip, yes with clip off", res["default"][0] is False and res["off"][0] is True, f"{res}")
    check(f"[{backend}] merged forward equals plain", res["default"][1] == 0.0 and res["off"][1] == 0.0)


def test_errors():
    b = agree.TapeBuilder("std")
    b.register_input("X", ["B", 2]).register_parameter("W", np.zeros((99, 3), np.float32)).register_parameter("Bi", np.zeros((1, 3), np.float32))
    b.add_operation("Linear", "L", ["X", "W", "Bi"]) if False else None
    try:
        b.add_operation("Linear", "L", ["X", "W", "Bi"])
        b.build().check_compliance_before_forward({"X": np.zeros((4, 2), np.float32)})
        check("shape error is raised before training", False)
    except Exception as e:
        check("shape error is raised before training", "Incompatibilit" in str(e), type(e).__name__)
    try:
        agree.TapeBuilder("std").add_operation("NoSuchOp", "n", [])
        check("unknown operator raises", False)
    except Exception:
        check("unknown operator raises", True)
    t = agree.TapeBuilder("std")
    t.register_input("X", ["B", 4]).register_parameter("W", np.ones((4, 3), np.float32)).register_parameter("Bi", np.zeros((1, 3), np.float32))
    t.add_operation("Linear", "L", ["X", "W", "Bi"]).add_operation("Sigmoid", "S", ["L"]).add_operation("Tanh", "T", ["S"])
    tape = t.build(True)
    tape.set_verbose(False)
    try:
        tape.add_loss("S", agree.make_loss("std", "mae"), np.zeros((1, 3), np.float32))
        check("loss on a node absorbed by the JIT is rejected", False)
    except Exception as e:
        check("loss on a node absorbed by the JIT is rejected", any(w in str(e) for w in ("absorbed", "assorbito")), type(e).__name__)


if __name__ == "__main__":
    print("backends:", agree.available_backends())
    test_backends_agree()
    test_loss_gradient()
    test_dormant_relu()
    for be in ("std", "numcpp"):
        test_grad_clip_gates_merge(be)
    test_errors()
    print("\nTutti i test Python superati" if not failures else f"\n{failures} test Python falliti")
    sys.exit(1 if failures else 0)
