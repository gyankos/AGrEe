"""Quickstart of the C++ front-end (logds.AGREE.pipeline): a two-layer fuzzy-logic graph, built from Python, run by the C++ engine (JIT on), forward and backward.

    pip install -e .                       # builds the nanobind module through CMakeLists.txt
    python -m logds.AGREE.examples.quickstart
"""
import numpy as np

from logds import AGREE as agree


def main(backend="std"):
    x = agree.randn(backend, (8, 4), seed=1)
    b = agree.TapeBuilder(backend)
    b.register_input("X", ["B", 4])
    b.register_parameter("W", agree.randn(backend, (4, 2), seed=2) * 0.1)
    b.register_parameter("B", np.zeros((1, 2), np.float32))
    b.add_operation("Linear", "Logits", ["X", "W", "B"])
    b.add_operation("Sigmoid", "Prob", ["Logits"])
    b.add_operation("Slice", "A", ["Prob"], dim=1, start=0, end=1)
    b.add_operation("Slice", "C", ["Prob"], dim=1, start=1, end=2)
    b.add_operation("ProductAnd", "A_and_C", ["A", "C"])
    tape = b.build(optimize=True)                 # JIT: chain / algebraic / single-loop pointwise fusion
    tape.set_verbose(False)
    out = tape.transform({"X": x})
    tape.backward_with_multiple_external_grads({k: np.ones_like(v) for k, v in out.items()})
    print("backends:", agree._BACKENDS)
    print("A_and_C:", out["A_and_C"].ravel())
    print("dL/dW:\n", tape.tensor_grad("W"))
    print(tape.jit_report()[0])


if __name__ == "__main__":
    main()
