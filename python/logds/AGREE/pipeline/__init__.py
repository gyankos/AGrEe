"""logds.AGREE - Python front-end of the C++ engine (nanobind module ``_core``).

Only the C++ backends are available: ``"std"`` (any rank, single-loop JIT kernels), ``"numcpp"`` (2-D) and,
if the module was built with ``-DLOGDS_WITH_TORCH=ON``, ``"torch"``. Tensors cross the boundary as float32 NumPy arrays.

    import numpy as np
    from logds import AGREE as agree

    b = agree.TapeBuilder("std")
    b.register_input("X", ["B", 2]).register_parameter("W", agree.randn("std", (2, 3), seed=1))
    ...
    tape = b.build(optimize=True)      # JIT: chain / algebraic / single-loop pointwise fusion
    print(tape.jit_report())

Whole models - a program of the AGrEe language or a YAML file, compiled, trained and tested in one call - are in `pipeline.model`:

    m = agree.compile(open("model.agree").read(), h=4)      # or agree.load("model.agree" | "model.yaml")
    r = m.run({"X": x, "Y": y}, steps=300)                  # r.outputs["P"], r.parameters["W"]
"""
from . import _core
from ._core import available_backends
from .model import Model, ProgramError, compile, from_yaml, load

_BACKENDS = [n.strip() for n in available_backends().split(",")]


def _pick(prefix: str, backend: str):
    try:
        return getattr(_core, f"{prefix}_{backend}")
    except AttributeError:
        raise ValueError(f"backend '{backend}' non disponibile; compilati: {_BACKENDS}") from None


def TapeBuilder(backend: str = "std"):
    """``TapeBuilder("std")`` -> fluent builder (register_input / register_parameter / add_operation / build(optimize) / set_grad_clip(contribution, node))."""
    return _pick("TapeBuilder", backend)()


def make_loss(backend: str, name: str, **params):
    """Loss function object: ``loss.backward(pred, target)`` returns d loss / d pred; usable in ``tape.add_loss``."""
    return _pick("make_loss", backend)(name, **params)


def randn(backend: str, shape, seed=None):
    """np.random.seed(seed); np.random.randn(*shape) (bit-compatible), as float32."""
    return _pick("randn", backend)(list(shape), seed)


__all__ = ["TapeBuilder", "make_loss", "randn", "available_backends", "Model", "ProgramError", "compile", "from_yaml", "load"]
