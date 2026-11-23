"""The built-in measurements, in the order they depend on each other. Each is a Stage returning parameters; decorators add timing / isolation."""
import os, re, subprocess
from .core import Stage, Isolated, Timed, register, param_lines


class ProbeProfile(Stage):
    """probe_kernel_cost profile: bandwidth / latency / op curves (400 values)"""
    def run(self, ctx):
        p = param_lines(ctx.run_probe('profile', 'x', 'x', 'x'))
        if len(p) < 100: raise RuntimeError('probe profile returned %d params' % len(p))
        return p


class ProbeExtras(Stage):
    requires = ('probe_profile',)
    def run(self, ctx):
        chains = int(float(ctx.params().get('mlp_chains', 12))); p = {}
        for mode, extra in (('profile_wr', ['x']), ('profile_red', ['x']), ('profile_lat_ext', [str(chains)])): p.update(param_lines(ctx.run_probe(mode, *extra, 'x', 'x')))
        return p


def compile_standalone(ctx, name):
    """calibration probes that are plain C++ (no project library): compiled once per build dir"""
    import toolchain as tcc
    cxx = tcc.check(tcc.cxx(ctx.build)); fam = tcc.family(cxx)         # the compiler of the measured build (CMakeCache), one binary per compiler
    out_dir = os.path.join(ctx.build, 'reprofile_bin', fam); os.makedirs(out_dir, exist_ok=True); exe = os.path.join(out_dir, name); src = os.path.join(ctx.here, 'results', name + '.cpp')
    if not os.path.exists(exe) or os.path.getmtime(exe) < os.path.getmtime(src): subprocess.run([cxx, *tcc.cxx_flags('c++23'), '-pthread', src, '-o', exe], check=True)
    return exe


class ScriptStage(Stage):
    """a Python calibrator that rewrites a profile file: `argv(ctx)` builds its command line from ctx.conf_src (read) and ctx.conf (write); wrap in Isolated so it works on a copy"""
    def __init__(self, name, script, argv, requires=()): self.name, self.script, self.argv, self.requires = name, script, argv, tuple(requires)
    def run(self, ctx):
        subprocess.run(['python3', os.path.join(ctx.here, self.script), *map(str, self.argv(ctx))], check=True); return {}


def _script(name, script, argv, requires):
    return lambda: Timed(Isolated(ScriptStage(name, script, argv, requires)))


def _gustavson(ctx):
    exe = os.path.join(ctx.build, 'probe_gustavson')
    if not os.path.exists(exe): raise RuntimeError('probe_gustavson is not built in %s (cmake target probe_gustavson)' % ctx.build)
    return [ctx.conf_src, exe, ctx.conf, ctx.core]


register('probe_profile')(lambda: Timed(ProbeProfile()))
register('probe_extras', ('probe_profile',))(lambda: Timed(ProbeExtras()))
register('window', ('probe_profile',))(_script('window', 'calibrate_window.py', lambda c: [c.conf_src, c.conf, c.core], ('probe_profile',)))
register('gustavson', ('probe_profile',))(_script('gustavson', 'calibrate_gustavson.py', _gustavson, ('probe_profile',)))
register('copy', ('probe_profile',))(_script('copy', 'calibrate_copy.py', lambda c: [c.conf, compile_standalone(c, 'probe_l1ways_chase'), compile_standalone(c, 'probe_move_last'), c.core], ('probe_profile',)))
register('loopstart', ('probe_profile',))(_script('loopstart', 'calibrate_loopstart.py', lambda c: [c.conf, compile_standalone(c, 'probe_ndreduce_plans'), c.core], ('probe_profile',)))
register('alloc', ('probe_profile',))(_script('alloc', 'calibrate_alloc.py', lambda c: [c.conf, compile_standalone(c, 'probe_alloc_curve'), c.core], ('probe_profile',)))
