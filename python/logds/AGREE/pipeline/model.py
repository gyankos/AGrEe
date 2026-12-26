"""logds.AGREE.pipeline.model - a model the way it is used, over the C++ classes of pipeline/model.hpp (the same calls exist there).

    from logds import AGREE as agree

    m = agree.load('model.agree', checkpoint_folder='run1', lr=0.05, steps=500)   # *.agree is a program, anything else YAML
    agree.ide_on_browser(m, ip='127.0.0.1', port=8765)                            # optional: the dashboard, live
    m.hyperparameters['AdamW']['lr'] = 0.01                                       # groups: each optimizer, 'training', 'loop' (cycles), losses with settings
    trained = m.fit(X=x, target=y)                                                # continues from run1 when it holds a checkpoint
    trained.save_weights('weights.yaml')
    trained = m.load_weights('weights.yaml')                                      # checked against the model
    w = trained.weights['W']
    y = trained(X=x)['y']                                                         # forward pass only

Tensors are the std backend's, dense or sparse. Anywhere one is taken you may give an agree.Tensor, a NumPy array, a SciPy sparse matrix or the path of a .npy / .csv file; a sparse one stays sparse.
Named sizes (h in [N, h] and [h, 1]) come from the tensors that are loaded; give one only when no tensor has it: agree.load(..., h=4) or m.fit(..., h=4).
Results and weights are agree.Tensor: np.asarray(t) or t.numpy().

`compile` reads a program text and `from_yaml` a YAML text. A model that does not compile raises ProgramError, whose `diagnostics` carry line, column, message and the tensor concerned.
The notation is documented in gui/language/NOTATION.md."""
import collections, os, pathlib, sys
from . import _core

Tensor = _core.Tensor
Diagnostic = collections.namedtuple('Diagnostic', 'line column message node')
Step = collections.namedtuple('Step', 'step losses norms tracked')
Step.__doc__ = "what `Model.on_step` receives after every training step; returning False ends the training"


def _array(self, dtype=None, copy=None):
    a = self.numpy()
    return a if dtype is None else a.astype(dtype)


Tensor.__array__ = _array
Tensor.__repr__ = lambda t: f"<agree.Tensor {'sparse' if t.is_sparse else 'dense'} {list(t.shape)}>"


def tensor(value, rank=2):
    """value -> agree.Tensor, dense or sparse as the value is. rank: of a .csv file, which has no shape of its own."""
    import numpy as np
    if isinstance(value, Tensor): return value
    if isinstance(value, (str, os.PathLike)): return _core.load_tensor(os.fspath(value), rank)
    if hasattr(value, 'tocoo'):                                                  # SciPy sparse, without importing SciPy
        c = value.tocoo(); return sparse(np.stack([c.row, c.col], 1), c.data, c.shape)
    return _core.dense_tensor(np.require(value, np.float32, 'C'))      # a number keeps shape () (ascontiguousarray makes it (1,))


def sparse(coords, values, shape):
    """A sparse agree.Tensor: coords is (nonzeros, rank)."""
    import numpy as np
    return _core.sparse_tensor(np.ascontiguousarray(coords, np.int64), np.ascontiguousarray(values, np.float32), [int(d) for d in shape])


class ProgramError(ValueError):
    def __init__(self, diagnostics):
        self.diagnostics = [Diagnostic(*d) for d in diagnostics]
        super().__init__('\n'.join((f'line {d.line}:{d.column}: ' if d.line else f'{d.node}: ' if d.node else '') + d.message for d in self.diagnostics))


def _language():
    if not _core.has_language: raise RuntimeError('this module was built without the program language: git submodule update --init submodules/antlr4, then build it again')


class _Call:
    def _split(self, names, shapes):
        """keyword arguments -> (tensors, named sizes)"""
        data, sizes = {}, {}
        for k, v in names.items():
            if k not in shapes and isinstance(v, int): sizes[k] = v
            else: data[k] = tensor(v, max(1, len(shapes.get(k, (0, 0)))))
        return data, sizes


class Model(_Call):
    """A model. `hyperparameters` is a dict of dicts: read, set or change it at any time; the next `fit` uses it."""

    def __init__(self, config, checkpoint_folder=None, settings=None, engine=None, jit=None):
        self.raw = _core.Model(config, os.fspath(checkpoint_folder) if checkpoint_folder else '', engine or '', jit)
        self.on_step = None
        sizes = self.raw.size_names()
        for k, v in (settings or {}).items():
            if k in sizes: self.raw.set_size(k, v)
            elif isinstance(v, dict):
                for name, x in v.items(): self.raw.set(f'{k}.{name}', x)
            else: self.raw.set(k, v)
        self.hyperparameters = self.raw.hyperparameters

    name = property(lambda s: s.raw.name)
    inputs = property(lambda s: s.raw.inputs, doc='name -> shape as declared; named sizes stay names')
    parameters = property(lambda s: s.raw.parameters)
    operations = property(lambda s: s.raw.operations, doc='[(name, operator, inputs)] in execution order')
    outputs = property(lambda s: s.raw.outputs, doc='the tensors of `out:`')
    checkpoint_folder = property(lambda s: s.raw.checkpoint_folder or None)

    def _shapes(self): return {**self.raw.states, **self.raw.parameters, **self.raw.inputs}

    def fit(self, **data):
        """Trains on the tensors given by the names of the model's inputs, and returns the trained model (a Fitted: call it). How many steps and how are hyperparameters.
        With a checkpoint folder the model being trained is kept there, and a fit continues from it until `training.steps` steps in all. Ctrl-C ends the training in order."""
        data, sizes = self._split(data, self._shapes())
        self.raw.hyperparameters = self.hyperparameters
        hook = None if self.on_step is None else (lambda *a: self.on_step(Step(*a)))
        return Fitted(self, self.raw.fit(data, sizes, hook))

    def load_weights(self, path):
        """The trained model with the weights of a file written by save_weights (or a checkpoint file / folder). ValueError when they do not fit the model."""
        self.raw.hyperparameters = self.hyperparameters
        return Fitted(self, self.raw.load_weights(os.fspath(path)))

    def to_yaml(self): return self.raw.to_yaml()

    def to_program(self):
        """The model as a program; names the language does not accept (X_Input) are changed (XInput)."""
        _language(); return _core.to_program(self.raw.to_yaml())[0]

    def __repr__(self): return f"<agree.Model {self.name or 'unnamed'}: {len(self.operations)} operations, inputs {self.inputs}, outputs {self.outputs}>"


class Fitted(_Call):
    """A trained model: call it with its inputs; `weights[name]` are its parameters."""

    def __init__(self, model, raw):
        self.model, self.raw, self.weights = model, raw, raw.weights

    step = property(lambda s: s.raw.step, doc='training steps done')
    stopped = property(lambda s: s.raw.stopped)
    ms_per_step = property(lambda s: s.raw.ms_per_step, doc='median')
    routes = property(lambda s: s.raw.routes, doc='the route chosen for every sum over products: {node: {direction: route}}')
    log = property(lambda s: s.raw.log)
    outputs = property(lambda s: s.raw.outputs)

    def __call__(self, **inputs):
        """The forward pass. result['y'] is an agree.Tensor; the outputs are computed at once, any other tensor of the model when it is asked for. No target is needed."""
        data, sizes = self._split(inputs, self.model._shapes())
        return self.raw.call(data, sizes)

    def save_weights(self, path): self.raw.save_weights(os.fspath(path))

    def __repr__(self): return f"<agree.Fitted {self.model.name or 'unnamed'} after {self.step} steps: {', '.join(self.weights)}>"


def ide_on_browser(model, ip='127.0.0.1', port=8765, *, open=True, service=None):
    """Serves the editor on http://ip:port with the live dashboard of model.fit, and opens a browser on it. Returns an object with `url`, `wait()` (keep the page up after the script's last line)
    and `stop()`. The server ends with this process. From another machine only the dashboard is visible. Browsers refuse ports 6665-6669 and a few others: those raise ValueError."""
    gui = pathlib.Path(__file__).resolve().parents[1] / 'gui' / 'server.py'
    return _core.ide_on_browser(model.raw, ip, port, sys.executable, str(gui), os.fspath(service) if service else '', open)


def compile(source, checkpoint_folder=None, *, engine=None, jit=None, **settings):
    """A program text -> Model. engine: the algorithm of every EinsteinSum, 'auto' (the learned route decision) or 'legacy' (an operation's own `engine` parameter wins). jit: compile the graph before running it
    (default True). Both are also m.hyperparameters['training']['engine' / 'jit']. settings: hyperparameters (lr=..., steps=..., AdamW={...}) and named sizes that no tensor gives (h=4)."""
    _language(); config, diagnostics = _core.compile_program(source)
    if config is None: raise ProgramError(diagnostics)
    return Model(config, checkpoint_folder, settings, engine, jit)


def _checked(config, checkpoint_folder, settings, engine, jit):
    if _core.has_language:
        d = _core.check_model(config)
        if d: raise ProgramError(d)
    return Model(config, checkpoint_folder, settings, engine, jit)


def from_yaml(text, checkpoint_folder=None, *, engine=None, jit=None, **settings): return _checked(_core.from_yaml(text), checkpoint_folder, settings, engine, jit)


def load(path, checkpoint_folder=None, *, engine=None, jit=None, **settings):
    """A model file: *.agree is a program, anything else YAML. checkpoint_folder: where fit keeps the model being trained, and continues from. engine, jit, settings: see `compile`."""
    path = os.fspath(path)
    if path.endswith('.agree'):
        with open(path, encoding='utf-8') as f: return compile(f.read(), checkpoint_folder, engine=engine, jit=jit, **settings)
    return _checked(_core.from_yaml_file(path), checkpoint_folder, settings, engine, jit)
