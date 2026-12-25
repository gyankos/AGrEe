"""logds.AGREE.pipeline.model - programs and YAML models, compiled and run from Python (the C++ engine through the nanobind module `_core`).

    import numpy as np
    from logds import AGREE as agree

    m = agree.compile('''
    program demo:
    in: static Xs [N,3] static Y [N,1];
    par: rand W [3,1]
         zero B [1,1];
    P := σ(Xs W + B)
    loss := Σ (P - Y)²
    out: AdamW(loss){lr=0.05}
         P
    training with 300 steps
    ''')
    r = m.run({'Xs': xs, 'Y': y}, steps=300, on_step=lambda s: print(s.step, s.losses), every=50)   # train
    r.outputs['P'], r.parameters['W']                                                     # NumPy arrays
    m.run({'Xs': new_xs}, train=False).outputs['P']                                       # test: forward only, with the trained parameters

`compile` reads a program, `from_yaml` a YAML text, `load` a file of either kind (*.agree is a program). A model that does not compile raises ProgramError, whose `diagnostics` carry line, column,
message and the tensor concerned: the same ones the editor underlines. The notation is documented in gui/language/NOTATION.md."""
import collections, os
from . import _core

Diagnostic = collections.namedtuple('Diagnostic', 'line column message node')
Step = collections.namedtuple('Step', 'step losses norms tracked')
Step.__doc__ = "what `on_step` receives: the step, the value of every loss / minimised tensor, the gradient norm of every optimizer, the tracked tensors"
Run = collections.namedtuple('Run', 'outputs parameters stopped log ms_per_step routes')
Run.__doc__ = """what `Model.run` returns: the tensors of `out:`, the parameters after the run, whether it was stopped, the engine's log, the median time of a training step (without what
`on_step` does), and the route the decision chose for every sum over products: {node: {'route.fwd': ..., 'route.bwd0': ...}}"""


class ProgramError(ValueError):
    def __init__(self, diagnostics):
        self.diagnostics = [Diagnostic(*d) for d in diagnostics]
        super().__init__('\n'.join((f'line {d.line}:{d.column}: ' if d.line else f'{d.node}: ' if d.node else '') + d.message for d in self.diagnostics))


def _language():
    if not _core.has_language: raise RuntimeError('this module was built without the program language: git submodule update --init submodules/antlr4, then build it again')


class Model:
    """A compiled model. `raw` is the C++ configuration; assign a tensor with `m['X'] = array` (NumPy, a SciPy sparse matrix, a (coords, values, shape) triple, or the path of a .npy / .csv file)."""

    def __init__(self, raw): self.raw = raw

    name = property(lambda s: s.raw.name)
    inputs = property(lambda s: s.raw.inputs, doc='name -> shape; a named axis without a size (a batch) stays a name')
    parameters = property(lambda s: s.raw.parameters)
    operations = property(lambda s: s.raw.operations, doc='[(name, operator, inputs)] in execution order')
    optimizers = property(lambda s: s.raw.optimizers, doc='name -> (type, what it minimises)')
    outputs = property(lambda s: s.raw.outputs, lambda s, v: setattr(s.raw, 'outputs', list(v)), doc='the tensors a run returns: any tensor of the graph; may be assigned')
    tracked = property(lambda s: s.raw.tracked, lambda s, v: setattr(s.raw, 'tracked', list(v)), doc='the tensors handed to `on_step`; may be assigned')
    given = property(lambda s: s.raw.given(), doc='the tensors that already have cells')

    def __setitem__(self, name, value):
        import numpy as np
        if name not in self.raw.inputs and name not in self.raw.parameters and name not in self.raw.states: raise KeyError(f"'{name}' is not an input, a parameter or a state of the model")
        if isinstance(value, (str, os.PathLike)): return self.raw.set_file(name, os.fspath(value))
        if hasattr(value, 'tocoo'):                                                  # SciPy sparse, without importing SciPy
            c = value.tocoo(); value = (np.stack([c.row, c.col], 1), c.data, c.shape)
        if isinstance(value, tuple) and len(value) == 3:
            coords, cells, shape = value
            return self.raw.set_sparse(name, np.ascontiguousarray(coords, np.int64), np.ascontiguousarray(cells, np.float32), [int(d) for d in shape])
        self.raw.set_dense(name, np.ascontiguousarray(value, np.float32))

    def run(self, tensors=None, *, train=True, steps=None, on_step=None, every=1, save=None, resume=None, jit=True, engine=''):
        """Trains (default) or tests the model and returns a Run.
        tensors   {name: value}: as `model[name] = value`; they stay in the model for the next run (a test that is given inputs forgets the ones it is not given)
        steps     training steps (default: those of the program); with `resume`: further steps
        on_step   called with a Step every `every` steps (and at the last one); returning False ends the run. Ctrl-C ends it too.
        save      file the trained model is written to (parameters and optimizer states); resume: such a file to start from
        The caller chooses the core: `python -m logds.AGREE.gui.cores run python script.py` runs a script on the project's timing core, with one thread, as the editor does.
        engine    how sums over products run: 'auto' (the route decision, the default unless $LOGDS_EINSUM is set) or 'legacy' (without it: a sparse input is then multiplied as a dense one)
        A test needs no target: what reads an input without values, such as a loss written as an expression, is left out.
        After a training run the model keeps its trained parameters: the next run starts from them (the optimizers start afresh: use save / resume to continue them too)."""
        if not train and tensors:                                                   # new inputs: a target left from the training does not belong to them
            for k in self.raw.inputs:
                if k not in tensors: self.raw.unset(k)
        for k, v in (tensors or {}).items(): self[k] = v
        hook = None if on_step is None else (lambda *a: on_step(Step(*a)))
        r = self.raw.run(train=train, steps=steps, on_step=hook, every=every, save=os.fspath(save) if save else '', resume=os.fspath(resume) if resume else '', jit=jit, engine=engine)
        return Run(r['outputs'], r['parameters'], r['stopped'], r['log'], r['ms_per_step'], r['routes'])

    def reset(self):
        """Forgets the trained (or assigned) parameters: the next run starts from the initial values the program declares."""
        for p in self.raw.parameters: self.raw.unset(p)

    def to_yaml(self): return self.raw.to_yaml()

    def to_program(self):
        """The model as a program; names the language does not accept (X_Input) are changed (XInput)."""
        _language(); return _core.to_program(self.raw)[0]

    def graph(self):
        """(Graphviz text, report) of the graph after the JIT."""
        return self.raw.graph()

    def __repr__(self): return f"<agree.Model {self.name or 'unnamed'}: {len(self.operations)} operations, inputs {self.inputs}, outputs {self.outputs}>"


def compile(source, dims=None, **sizes):
    """A program -> Model. `dims` / keyword arguments give a size to named axes: compile(text, h=4)."""
    _language(); raw, diagnostics, _ = _core.compile_program(source, {**(dims or {}), **sizes})
    if raw is None: raise ProgramError(diagnostics)
    return Model(raw)


def _checked(raw):
    if _core.has_language:
        d = _core.check_model(raw)
        if d: raise ProgramError(d)
    return Model(raw)


def from_yaml(text): return _checked(_core.from_yaml(text))


def load(path, dims=None, **sizes):
    """A model file: *.agree is a program, anything else YAML."""
    path = os.fspath(path)
    if path.endswith('.agree'):
        with open(path) as f: return compile(f.read(), dims, **sizes)
    return _checked(_core.from_yaml_file(path))
