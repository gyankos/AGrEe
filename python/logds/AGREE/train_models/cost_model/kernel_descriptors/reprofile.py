#!/usr/bin/env python3
"""Keep config/machine.conf (and everything calibrated from it) in line with THE MACHINE THIS RUNS ON.
A profile describes one machine in one state. config/machine.fingerprint (written by the C++ side, see include/logds/AGREE/hw/fingerprint.hpp) records the hardware identity (CPU model / flags, cache sizes, page and line size, CPUs,
THP) and the core / DRAM speed ranges seen while profiling. `probe_kernel_cost fingerprint` compares this machine with it: exit 0 match, 2 no fingerprint, 3 other hardware, 4 conditions drifted, 5 stages pending.
Anything but 0 means the old numbers must not be trusted: this script measures again (old profile kept as machine.conf.<time>.bak) in the order the stages depend on each other:
   tune_routes (built-in calibration: caches, latency curve, page touch; writes the fingerprint)   -> probe_profile (bw / lat / op curves, 400 values)   -> probe_extras (store-only stream, reduction, long latency spans)
   -> window (sequential-start weights)  -> gustavson  -> copy (L1 ways, transpose copy)  -> loopstart  -> alloc (page-touch curve)  -> runwalk (MLP under compute, stride prefetch, set conflicts)  -> vgather (vector-gather cost over span x window)
The stages are plug-ins of the `profiling` package (profiling/core.py: Stage, decorators Timed / Retry / Median / ClockGuard / Namespaced / Isolated, Sequence, Pipeline, registry; profiling/stages.py and grids.py: the measurements). A stage returns the parameters it measured; the pipeline merges them atomically, so a failed stage leaves the profile untouched and stays listed as pending in the fingerprint file (exit status non-zero).
Adding a feature = a Stage / ProbeGrid subclass + one `register(...)` line; nothing in this file changes.
usage: reprofile.py [--check] [--force] [--core 0] [--build <cmake build dir, default $LOGDS_BUILD or /tmp/cfg_new>] [--stages window,copy,...]
As a library:  from reprofile import ensure_profile; ensure_profile(probe, core)   (the timing harnesses call it first; LOGDS_NO_AUTO_REPROFILE=1 makes them stop instead of measuring)."""
import os, re, shutil, subprocess, sys, time
import os as _os, sys as _sys; _sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__))); import timing_core as tc
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import profiling


def pin(core, *cmd): return [*tc.prefix(core), *map(str, cmd)]
from profiling import Context, Pipeline, PendingStore, REGISTRY

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, *(['..'] * 6)))
STAGES = list(REGISTRY)              # registration order = default run order (profiling/stages.py, grids.py)


def conf_path(): return os.environ.get('LOGDS_MACHINE') or os.path.join(REPO, 'config', 'machine.conf')
def fp_path(): return os.path.join(os.path.dirname(conf_path()), 'machine.fingerprint')
def build_dir(): return os.environ.get('LOGDS_BUILD', '/tmp/cfg_new')


def probe(core=None, build=None): return os.path.join(build or build_dir(), 'probe_kernel_cost')


def status(probe_bin, core=None):
    """(exit code, text) of `probe_kernel_cost fingerprint`: 0 match, 2 no fingerprint, 3 other hardware, 4 conditions drifted, 5 stages pending"""
    r = subprocess.run([*tc.prefix(core), probe_bin, 'fingerprint', 'x', 'x', 'x'], capture_output=True, text=True, env={**os.environ, 'LOGDS_MACHINE': conf_path()})
    return r.returncode, '\n'.join(l for l in r.stdout.splitlines() if l.startswith(('status', 'why', 'cpu_desc')))


def pending(): return PendingStore(fp_path()).get()
def set_pending(names): PendingStore(fp_path()).set(names)
merge = profiling.merge
param_lines = profiling.param_lines


def run_stage(name, core, build):
    """one stage through the pipeline machinery (used by callers that want a single stage); raises when it fails"""
    ctx = Context(conf_path(), core, build); left = Pipeline(ctx, PendingStore(fp_path())).run([name], say=lambda *a, **k: None)
    if left: raise RuntimeError('stage %s failed' % name)


def reprofile(core=None, build=None, force=False, stages=None, verbose=True):
    """returns the list of stages still pending afterwards"""
    build = build or build_dir(); pb = probe(core, build); say = print if verbose else (lambda *a, **k: None)
    code, txt = status(pb, core); say('fingerprint status', code, '\n' + txt)
    if code == 0 and not force and not stages: say('profile matches this machine: nothing to do'); return []
    if code in (2, 3, 4) or force:                  # another machine / no record / drifted conditions: the built-in calibration measures again and writes the new fingerprint (old profile -> .bak)
        env = {**os.environ, 'LOGDS_MACHINE': conf_path()}
        say('re-measuring: tune_routes --recalibrate-machine 1')
        subprocess.run(pin(core, os.path.join(build, 'tune_routes'), '--recalibrate-machine', '1', '--machine', conf_path()), env=env, capture_output=not verbose)      # exits non-zero after calibrating (no sub-command given): judge it by its result
        if status(pb, core)[0] not in (0, 5): raise SystemExit('tune_routes did not write a matching profile + fingerprint')
    if code in (2, 3, 4) or force: set_pending(STAGES)           # the C++ calibration lists only the stages it knows: the Python registry owns the full list
    todo = stages or pending() or STAGES
    ctx = Context(conf_path(), core, build); left = Pipeline(ctx, PendingStore(fp_path())).run(todo, say=say)
    return left


def machine_id(probe_bin, core=None):
    """the hard fingerprint (52-bit number, as text) of THIS machine, to tag timings with"""
    r = subprocess.run([*tc.prefix(core), probe_bin, 'fingerprint', 'x', 'x', 'x'], capture_output=True, text=True, env={**os.environ, 'LOGDS_MACHINE': conf_path()})
    for l in r.stdout.splitlines():
        if l.startswith('hard '): return l.split()[1]
    return ''


def warn_if_foreign(timings_csv, probe_bin=None):
    """timings carry the `machine` they were measured on; scoring them against another machine's profile is meaningless (stderr warning, not an error: old files have no tag)"""
    import csv
    try: rows = list(csv.DictReader(open(timings_csv)))
    except OSError: return
    tags = {r.get('machine', '') for r in rows}
    if tags == {''} or not rows or 'machine' not in rows[0]: print(f'note: {os.path.basename(timings_csv)} has no machine tag (measured before fingerprints existed)', file=sys.stderr); return
    here = ''
    try: here = [l.split()[1] for l in open(fp_path()) if l.startswith('hard ')][0]
    except (OSError, IndexError): pass
    if here and tags != {here}: print(f'WARNING: {os.path.basename(timings_csv)} was measured on machine(s) {sorted(tags)}, the current profile is of {here}: do not compare', file=sys.stderr)


def ensure_profile(probe_bin, core=None, build=None):
    """called first by the timing harnesses: when this machine / its conditions differ from the profiled ones, measure the profile again before anything is timed"""
    code, txt = status(probe_bin, core)
    if code == 0: return
    if os.environ.get('LOGDS_NO_AUTO_REPROFILE') == '1': raise SystemExit('the machine profile does not match this machine (%s):\n%s\nrun reprofile.py (or unset LOGDS_NO_AUTO_REPROFILE)' % (code, txt))
    print('machine profile does not match this machine (status %s): re-profiling before timing\n%s' % (code, txt), flush=True)
    left = reprofile(core, build or os.path.dirname(probe_bin), verbose=True)
    if left: raise SystemExit('re-profiling incomplete, stages pending: ' + ' '.join(left))


if __name__ == '__main__':
    a = sys.argv[1:]; core = tc.cpu(a[a.index('--core') + 1] if '--core' in a else None); build = a[a.index('--build') + 1] if '--build' in a else None
    stages = a[a.index('--stages') + 1].split(',') if '--stages' in a else None
    if '--check' in a:
        code, txt = status(probe(core, build), core); print(txt); print('pending:', ' '.join(pending()) or '-'); sys.exit(code)
    left = reprofile(core, build, force='--force' in a, stages=stages)
    sys.exit(1 if left else 0)
