"""logds.AGREE - the AGREE einsum route decision: C++ engine (nanobind), training pipeline and experiments.

The C++ front-end lives in `pipeline` and is re-exported lazily here (`from logds import AGREE as agree; agree.TapeBuilder(...)`),
so that the training / experiment code of this package never needs the compiled `_core` module.

  pipeline/      the nanobind bindings (_core) and their Python wrappers
  examples/      short usage examples of the pipeline
  experiments/   one folder per experiment (run, train, python runs, reports) + commons/ shared by all
  oracles/       the oracle (best-route) definitions the experiments compare against
  models/        the learned components: expert_stack (rankers, trees), student, gateway, others
  train_models/  how those components are fitted (called from the experiments)
  data_gen/      every script that generates workloads, tables and fixtures
  tests/         the Python tests (flat)
  parities/      parity fixtures shared with the C++ tests"""


_FRONTEND = ("TapeBuilder", "make_loss", "randn", "available_backends", "_BACKENDS", "compile", "load", "from_yaml", "Model", "Fitted", "ProgramError", "Tensor", "tensor", "sparse", "ide_on_browser")   # the C++ front-end of pipeline, re-exported lazily


def __getattr__(name):   # the compiled module is imported only when one of these is used, so the training / experiment code never needs it
    if name in _FRONTEND:
        from . import pipeline
        return getattr(pipeline, name)
    raise AttributeError(f"module 'logds.AGREE' has no attribute {name!r}")


def __dir__():
    return sorted(list(globals()) + list(_FRONTEND))
