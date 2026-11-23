"""Composable machine profiling.

A STAGE measures one thing on this machine and returns the profile parameters it found (name -> text); it never touches the profile file itself.
Everything that is not the measurement is a DECORATOR around a stage (same interface, so they nest in any order): Timed, Retry, Median, ClockGuard, Namespaced, Isolated.
A SEQUENCE of stages is a stage too (composite), so a feature that is itself made of several measurements is added as one object.
The PIPELINE orders stages by `requires`, runs them, merges each result into the profile atomically, and keeps the list of stages still pending (the fingerprint file) — a new feature is: write a Stage (or a ProbeGrid), register it, nothing else changes.
"""
import os, re, shutil, statistics, subprocess, time
import os as _os, sys as _sys; _sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))); import timing_core as tc
from abc import ABC, abstractmethod


class Context:
    """what a stage may use: the profile file, the pinned core, the build dir with the probes"""
    def __init__(self, conf, core=None, build='/tmp/cfg_new', repo=None):
        self.conf, self.conf_src, self.core, self.build = conf, conf, tc.cpu(core), build; self.probe = os.path.join(build, 'probe_kernel_cost'); self.log = []
        self.here = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); self.repo = repo

    @property
    def env(self): return {**os.environ, 'LOGDS_MACHINE': self.conf}
    def pin(self, *cmd): return [*tc.prefix(self.core), *map(str, cmd)]
    def run_probe(self, *args, binary=None, timeout=900):
        r = subprocess.run(self.pin(binary or self.probe, *args), capture_output=True, text=True, check=True, env=self.env, timeout=timeout); return r.stdout
    def params(self): return param_lines(open(self.conf).read())
    def note(self, text): self.log.append(text)


def param_lines(text):
    d = {}
    for l in text.splitlines():
        t = l.split('#')[0].split()
        if len(t) == 3 and t[0] == 'param':
            try: float(t[2]); d[t[1]] = t[2]
            except ValueError: pass
    return d


def merge(conf, params):
    """set / add `param name value` lines, keep everything else (atomic replace)"""
    seen = set(); out = []
    for l in open(conf).read().splitlines():
        t = l.split('#')[0].split()
        if len(t) == 3 and t[0] == 'param' and t[1] in params: out.append(f'param {t[1]} {params[t[1]]}'); seen.add(t[1])
        else: out.append(l)
    out += [f'param {k} {v}' for k, v in params.items() if k not in seen]
    open(conf + '.tmp', 'w').write('\n'.join(out) + '\n'); os.replace(conf + '.tmp', conf)


class Stage(ABC):
    name: str = ''
    requires: tuple = ()                       # names of stages whose parameters this one reads
    @abstractmethod
    def run(self, ctx: Context) -> dict: ...


class StageDecorator(Stage):
    """same interface as the stage it wraps: name / requires pass through, so decorators nest and the pipeline cannot tell"""
    def __init__(self, inner: Stage): self.inner = inner
    @property
    def name(self): return self.inner.name
    @property
    def requires(self): return self.inner.requires
    def run(self, ctx): return self.inner.run(ctx)


class Timed(StageDecorator):
    def run(self, ctx):
        t0 = time.time()
        try: return self.inner.run(ctx)
        finally: ctx.note(f'{self.name}: {time.time() - t0:.1f} s')


class Retry(StageDecorator):
    def __init__(self, inner, times=2): super().__init__(inner); self.times = times
    def run(self, ctx):
        last = None
        for i in range(self.times):
            try: return self.inner.run(ctx)
            except Exception as e: last = e; ctx.note(f'{self.name}: attempt {i + 1} failed ({e})')
        raise last


class Median(StageDecorator):
    """k independent runs (each probe process is its own run), elementwise median of the numeric parameters: noise robustness for any measurement without touching it"""
    def __init__(self, inner, k=3): super().__init__(inner); self.k = k
    def run(self, ctx):
        runs = [self.inner.run(ctx) for _ in range(self.k)]; out = {}
        for key in runs[0]:
            vals = [float(r[key]) for r in runs if key in r]; out[key] = '%.6g' % statistics.median(vals)
        return out


class ClockGuard(StageDecorator):
    """the VM core clock flips between two states within seconds: a run whose clock reference moved by more than `tol` between start and end is repeated"""
    def __init__(self, inner, tol=0.03, tries=3): super().__init__(inner); self.tol, self.tries = tol, tries
    @staticmethod
    def _clock(ctx):
        v = sorted(float(re.search(r'clock_ref ([0-9.eE+-]+)', ctx.run_probe('clock_ref', 'x', 'x')).group(1)) for _ in range(3)); return v[1]
    def run(self, ctx):
        for i in range(self.tries):
            c0 = self._clock(ctx); out = self.inner.run(ctx); c1 = self._clock(ctx)
            if abs(c1 / c0 - 1) <= self.tol: return out
            ctx.note(f'{self.name}: clock moved {100 * (c1 / c0 - 1):+.1f}% during the run, repeating')
        return out


class Namespaced(StageDecorator):
    def __init__(self, inner, prefix): super().__init__(inner); self.prefix = prefix
    def run(self, ctx): return {self.prefix + k: v for k, v in self.inner.run(ctx).items()}


class Sequence(Stage):
    """composite: several stages that make up ONE feature; later members see the profile as the earlier ones left it (their results are merged between members)"""
    def __init__(self, name, stages, requires=()): self.name, self.stages, self.requires = name, list(stages), tuple(requires)
    def run(self, ctx):
        out = {}
        for s in self.stages: r = s.run(ctx); out.update(r); merge(ctx.conf, r)
        return out


class Isolated(StageDecorator):
    """for stages that are scripts which rewrite a profile file in place: the script runs on a COPY (ctx.conf points at it), and the stage returns only the parameters that changed or appeared"""
    def run(self, ctx):
        real = ctx.conf; tmp = real + '.stage'; shutil.copy(real, tmp); before = param_lines(open(real).read()); ctx.conf, ctx.conf_src = tmp, real
        try: self.inner.run(ctx); after = param_lines(open(tmp).read())
        finally: ctx.conf = ctx.conf_src = real; os.path.exists(tmp) and os.remove(tmp)
        return {k: v for k, v in after.items() if before.get(k) != v}


REGISTRY = {}                                   # name -> factory(); registration order = default run order


def register(name, requires=()):
    """class / function decorator: `@register('foo')` on a Stage subclass or a zero-argument factory"""
    def deco(obj):
        def factory():
            s = obj() if callable(obj) else obj
            core = s
            while isinstance(core, StageDecorator): core = core.inner          # name / requires live on the measurement, decorators only forward them
            if not core.name: core.name = name
            if not core.requires: core.requires = tuple(requires)
            return s
        REGISTRY[name] = factory; return obj
    return deco


def order(names):
    """dependency order (stable: registration order among independent stages); unknown names are an error"""
    names = list(names); done = []; seen = set()
    def visit(n, stack=()):
        if n in seen: return
        if n in stack: raise ValueError('cyclic stage dependency: ' + ' -> '.join(stack + (n,)))
        if n not in REGISTRY: raise KeyError('unknown stage ' + n)
        for r in REGISTRY[n]().requires:
            if r in names: visit(r, stack + (n,))
        seen.add(n); done.append(n)
    for n in sorted(names, key=list(REGISTRY).index): visit(n)
    return [n for n in done if n in names]


class Pipeline:
    def __init__(self, ctx, store): self.ctx, self.store = ctx, store
    def run(self, names, say=print):
        todo = order(names); left = list(todo)
        for n in todo:
            t0 = time.time()
            try:
                params = REGISTRY[n]().run(self.ctx)
                if params: merge(self.ctx.conf, params)
                else: self.ctx.note(f'{n}: no parameter changed')
                left.remove(n); say(f'stage {n}: ok ({time.time() - t0:.0f} s, {len(params)} params)')
            except Exception as e: say(f'stage {n}: FAILED ({e})')
            self.store.set([x for x in self.store.get() if x not in todo] + [x for x in left])      # pending = what was pending and not attempted, plus what failed
        for l in self.ctx.log: say('  ' + l)
        self.ctx.log.clear(); return left


class PendingStore:
    """the `pending` line of config/machine.fingerprint: stages not yet (successfully) measured on this machine"""
    def __init__(self, path): self.path = path
    def get(self):
        try: l = [x for x in open(self.path) if x.startswith('pending')][0]
        except (OSError, IndexError): return []
        return l.split()[1:]
    def set(self, names):
        lines = [l for l in open(self.path) if not l.startswith('pending')] if os.path.exists(self.path) else []
        open(self.path + '.tmp', 'w').write(''.join(lines) + 'pending ' + ' '.join(names) + '\n'); os.replace(self.path + '.tmp', self.path)
