#!/usr/bin/env python3
"""Keep config/machine.conf (and everything calibrated from it) in line with THE MACHINE THIS RUNS ON.
A profile describes one machine in one state. config/machine.fingerprint (written by the C++ side, see include/logds/AGREE/hw/fingerprint.hpp) records the hardware identity (CPU model / flags, cache sizes, page and line size, CPUs,
THP) and the core / DRAM speed ranges seen while profiling. `probe_kernel_cost fingerprint` compares this machine with it: exit 0 match, 2 no fingerprint, 3 other hardware, 4 conditions drifted, 5 stages pending.
Anything but 0 means the old numbers must not be trusted: this script measures again (old profile kept as machine.conf.<time>.bak) in the order the stages depend on each other:
   tune_routes (built-in calibration: caches, latency curve, page touch; writes the fingerprint)   -> probe_profile (bw / lat / op curves, 400 values)   -> probe_extras (store-only stream, reduction, long latency spans)
   -> window (sequential-start weights)  -> gustavson  -> copy (L1 ways, transpose copy)  -> loopstart  -> alloc (page-touch curve)
Each stage runs on a copy of the profile and replaces it only when it succeeds; a failed stage stays listed as pending in the fingerprint file and the exit status is non-zero.
usage: reprofile.py [--check] [--force] [--core 0] [--build <cmake build dir, default $LOGDS_BUILD or /tmp/cfg_new>] [--stages window,copy,...]
As a library:  from reprofile import ensure_profile; ensure_profile(probe, core)   (the timing harnesses call it first; LOGDS_NO_AUTO_REPROFILE=1 makes them stop instead of measuring)."""
import os, re, shutil, subprocess, sys, time

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, *(['..'] * 6)))
STAGES = ['probe_profile', 'probe_extras', 'window', 'gustavson', 'copy', 'loopstart', 'alloc']


def conf_path(): return os.environ.get('LOGDS_MACHINE') or os.path.join(REPO, 'config', 'machine.conf')
def fp_path(): return os.path.join(os.path.dirname(conf_path()), 'machine.fingerprint')
def build_dir(): return os.environ.get('LOGDS_BUILD', '/tmp/cfg_new')


def probe(core='0', build=None): return os.path.join(build or build_dir(), 'probe_kernel_cost')


def status(probe_bin, core='0'):
    """(exit code, text) of `probe_kernel_cost fingerprint`: 0 match, 2 no fingerprint, 3 other hardware, 4 conditions drifted, 5 stages pending"""
    r = subprocess.run(['taskset', '-c', core, probe_bin, 'fingerprint', 'x', 'x', 'x'], capture_output=True, text=True, env={**os.environ, 'LOGDS_MACHINE': conf_path()})
    return r.returncode, '\n'.join(l for l in r.stdout.splitlines() if l.startswith(('status', 'why', 'cpu_desc')))


def pending():
    try: l = [x for x in open(fp_path()) if x.startswith('pending')][0]
    except (OSError, IndexError): return []
    return l.split()[1:]


def set_pending(names):
    p = fp_path(); lines = [l for l in open(p) if not l.startswith('pending')] if os.path.exists(p) else []
    open(p + '.tmp', 'w').write(''.join(lines) + 'pending ' + ' '.join(names) + '\n'); os.replace(p + '.tmp', p)


def merge(conf, params):
    """set / add `param name value` lines, keep everything else"""
    seen = set(); out = []
    for l in open(conf).read().splitlines():
        t = l.split('#')[0].split()
        if len(t) == 3 and t[0] == 'param' and t[1] in params: out.append(f'param {t[1]} {params[t[1]]}'); seen.add(t[1])
        else: out.append(l)
    out += [f'param {k} {v}' for k, v in params.items() if k not in seen]
    open(conf + '.tmp', 'w').write('\n'.join(out) + '\n'); os.replace(conf + '.tmp', conf)


def param_lines(text):
    d = {}
    for l in text.splitlines():
        t = l.split('#')[0].split()
        if len(t) == 3 and t[0] == 'param':
            try: float(t[2]); d[t[1]] = t[2]
            except ValueError: pass
    return d


def pin(core, *cmd): return ['taskset', '-c', core, *cmd]


def compile_standalone(name, build):
    """the calibration probes that are plain C++ (no project library): compiled once per build dir"""
    out_dir = os.path.join(build, 'reprofile_bin'); os.makedirs(out_dir, exist_ok=True); exe = os.path.join(out_dir, name); src = os.path.join(HERE, 'results', name + '.cpp')
    if not os.path.exists(exe) or os.path.getmtime(exe) < os.path.getmtime(src):
        subprocess.run(['g++', '-O2', '-std=c++23', '-march=native', '-pthread', src, '-o', exe], check=True)
    return exe


def run_stage(name, core, build):
    conf = conf_path(); tmp = conf + '.stage'; pb = probe(core, build); env = {**os.environ, 'LOGDS_MACHINE': conf}
    if name == 'probe_profile':
        r = subprocess.run(pin(core, pb, 'profile', 'x', 'x', 'x'), capture_output=True, text=True, check=True, env=env); p = param_lines(r.stdout)
        if len(p) < 100: raise RuntimeError('probe profile returned %d params' % len(p))
        merge(conf, p); return
    if name == 'probe_extras':
        chains = 12
        for l in open(conf):
            if l.startswith('param mlp_chains '): chains = int(float(l.split()[2]))
        p = {}
        for mode, extra in (('profile_wr', []), ('profile_red', []), ('profile_lat_ext', [str(chains)])):
            r = subprocess.run(pin(core, pb, mode, *(extra or ['x']), 'x', 'x'), capture_output=True, text=True, check=True, env=env); p.update(param_lines(r.stdout))
        if not p: raise RuntimeError('no extra profile values')
        merge(conf, p); return
    shutil.copy(conf, tmp)
    try:
        if name == 'window': subprocess.run(['python3', os.path.join(HERE, 'calibrate_window.py'), conf, tmp, core], check=True)
        elif name == 'gustavson':
            exe = os.path.join(build, 'probe_gustavson')
            if not os.path.exists(exe): raise RuntimeError('probe_gustavson is not built in %s (cmake target probe_gustavson)' % build)
            subprocess.run(['python3', os.path.join(HERE, 'calibrate_gustavson.py'), conf, exe, tmp, core], check=True)
        elif name == 'copy': subprocess.run(['python3', os.path.join(HERE, 'calibrate_copy.py'), tmp, compile_standalone('probe_l1ways_chase', build), compile_standalone('probe_move_last', build), core], check=True)
        elif name == 'loopstart': subprocess.run(['python3', os.path.join(HERE, 'calibrate_loopstart.py'), tmp, compile_standalone('probe_ndreduce_plans', build), core], check=True)
        elif name == 'alloc': subprocess.run(['python3', os.path.join(HERE, 'calibrate_alloc.py'), tmp, compile_standalone('probe_alloc_curve', build), core], check=True)
        else: raise RuntimeError('unknown stage ' + name)
        os.replace(tmp, conf)
    finally:
        if os.path.exists(tmp): os.remove(tmp)


def reprofile(core='0', build=None, force=False, stages=None, verbose=True):
    """returns the list of stages still pending afterwards"""
    build = build or build_dir(); pb = probe(core, build); say = print if verbose else (lambda *a, **k: None)
    code, txt = status(pb, core); say('fingerprint status', code, '\n' + txt)
    if code == 0 and not force and not stages: say('profile matches this machine: nothing to do'); return []
    if code in (2, 3, 4) or force:                  # another machine / no record / drifted conditions: the built-in calibration measures again and writes the new fingerprint (old profile -> .bak)
        env = {**os.environ, 'LOGDS_MACHINE': conf_path()}
        say('re-measuring: tune_routes --recalibrate-machine 1')
        subprocess.run(pin(core, os.path.join(build, 'tune_routes'), '--recalibrate-machine', '1', '--machine', conf_path()), env=env, capture_output=not verbose)      # exits non-zero after calibrating (no sub-command given): judge it by its result
        if status(pb, core)[0] not in (0, 5): raise SystemExit('tune_routes did not write a matching profile + fingerprint')
    todo = stages or pending() or STAGES
    left = list(todo)
    for s in todo:
        t0 = time.time()
        try: run_stage(s, core, build); left.remove(s); say(f'stage {s}: ok ({time.time() - t0:.0f} s)')
        except Exception as e: say(f'stage {s}: FAILED ({e})')
        set_pending([x for x in (pending() or STAGES) if x in left or x not in todo])
    return left


def machine_id(probe_bin, core='0'):
    """the hard fingerprint (52-bit number, as text) of THIS machine, to tag timings with"""
    r = subprocess.run(['taskset', '-c', core, probe_bin, 'fingerprint', 'x', 'x', 'x'], capture_output=True, text=True, env={**os.environ, 'LOGDS_MACHINE': conf_path()})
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


def ensure_profile(probe_bin, core='0', build=None):
    """called first by the timing harnesses: when this machine / its conditions differ from the profiled ones, measure the profile again before anything is timed"""
    code, txt = status(probe_bin, core)
    if code == 0: return
    if os.environ.get('LOGDS_NO_AUTO_REPROFILE') == '1': raise SystemExit('the machine profile does not match this machine (%s):\n%s\nrun reprofile.py (or unset LOGDS_NO_AUTO_REPROFILE)' % (code, txt))
    print('machine profile does not match this machine (status %s): re-profiling before timing\n%s' % (code, txt), flush=True)
    left = reprofile(core, build or os.path.dirname(probe_bin), verbose=True)
    if left: raise SystemExit('re-profiling incomplete, stages pending: ' + ' '.join(left))


if __name__ == '__main__':
    a = sys.argv[1:]; core = a[a.index('--core') + 1] if '--core' in a else '0'; build = a[a.index('--build') + 1] if '--build' in a else None
    stages = a[a.index('--stages') + 1].split(',') if '--stages' in a else None
    if '--check' in a:
        code, txt = status(probe(core, build), core); print(txt); print('pending:', ' '.join(pending()) or '-'); sys.exit(code)
    left = reprofile(core, build, force='--force' in a, stages=stages)
    sys.exit(1 if left else 0)
