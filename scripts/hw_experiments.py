#!/usr/bin/env python3
"""The hardware fitting experiments, one after the other, into one folder and one archive to report. Run through mise:  mise run hw  [calibrate] [validate] [pair] [cachecheck] [converge]

    calibrate   probes this computer                      -> machine_constants_*.json (with the OS view and llvm-mca's port wiring)
    validate    simulator against microbenchmarks         -> validation_report_*.json
    pair        every probed kernel: measured vs predicted -> pairing_*.{json,csv,log}
    cachecheck  hw.py's cache and TLB misses against drcachesim on the same traces (no timing) -> cachecheck/cache_check_*.{json,log}
    converge    adapts probe rules and constants against kernel traces                    -> converge_*.{json,log}
                Once with no tracer (predicted against measured), once per tracer that is there (valgrind AVX2, DynamoRIO AVX2 and native), compared -> converge/tracer_comparison_*.{md,json}
                (HW_TRACERS=none,dynamorio_native picks some of them)

cachecheck needs DynamoRIO (mise run build:dynamorio); converge needs no tracer.

Environment (mise.toml): BUILD_DIR, HW_OUT, HW_QUICK=1 (shorter probes, fewer cases: to check the set-up, not to report), CPU (the timing core), SHIELD, GOVERNOR.
A later run of single stages continues in the newest folder of this computer; `all` or no stage starts a new one."""
import os, platform, shutil, subprocess, sys, tarfile, time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
K = ROOT / 'python/logds/AGREE/train_models/cost_model/kernel_descriptors'
sys.path.insert(0, str(K))
import export_names as xn  # noqa: E402
import converge  # noqa: E402

STAGES = ('calibrate', 'validate', 'pair', 'cachecheck', 'converge')


def first_line(cmd):
    try:
        out = subprocess.run(cmd, capture_output=True, text=True, timeout=30)
        return (out.stdout or out.stderr).strip().splitlines()[0]
    except (OSError, IndexError, subprocess.TimeoutExpired):
        return 'not found'


def compiler_of(build):
    for line in (build / 'CMakeCache.txt').read_text(errors='replace').splitlines():
        if line.startswith('CMAKE_CXX_COMPILER:'): return line.split('=', 1)[1]
    return 'unknown'


def newest(folder, pattern):
    found = sorted(folder.glob(pattern), key=lambda p: p.stat().st_mtime)
    return found[-1] if found else None


def main():
    stages = [s for s in sys.argv[1:] if s != 'all'] or list(STAGES)
    if unknown := [s for s in stages if s not in STAGES]: sys.exit(f'unknown stage {unknown}; choose from {", ".join(STAGES)}')
    if not sys.platform.startswith('linux') or platform.machine() not in ('x86_64', 'AMD64'): sys.exit('these experiments need Linux on x86-64 (they read /proc and /sys and pin with sched_setaffinity)')
    build = Path(os.environ.get('BUILD_DIR', 'BUILD-hw'))
    build = build if build.is_absolute() else ROOT / build
    for exe in ('probe_machine', 'probe_kernel_cost'):
        if not (build / exe).exists(): sys.exit(f'{build / exe} is missing: mise run build:hw')
    model = xn.slug(xn.cpu_model()); base = Path(os.environ.get('HW_OUT') or ROOT / 'hw_results')
    quick = ['--quick'] if os.environ.get('HW_QUICK', '0') == '1' else []
    old = newest(base, f'hw_{model}_*[0-9]') if base.is_dir() else None
    out = old if old and stages != list(STAGES) else base / f'hw_{model}_{xn.stamp()}'
    out.mkdir(parents=True, exist_ok=True)
    info = dict(cpu=xn.cpu_model(), kernel=platform.release(), commit=first_line(['git', '-C', str(ROOT), 'rev-parse', 'HEAD']), compiler=compiler_of(build),
                compiler_version=first_line([compiler_of(build), '--version']), python=platform.python_version(), valgrind=first_line(['valgrind', '--version']), dynamorio=first_line([converge.find_drrun(), '-version']) if converge.find_drrun() else 'not found',
                llvm_mca=shutil.which('llvm-mca') or 'not found', quick=bool(quick), perf_core=os.environ.get('CPU', 'auto'))
    (out / 'environment.txt').write_text(''.join(f'{k}: {v}\n' for k, v in info.items()))
    constants = lambda: newest(out, f'machine_constants_{model}_*[0-9].json')
    status = {}
    for stage in [s for s in STAGES if s in stages]:
        core = ['--core', os.environ['CPU']] if os.environ.get('CPU') else []
        if stage == 'calibrate':
            tmp = out / 'calibrating.json'
            cmd = [K / 'machine_sim/portable/calibrate_machine.py', '--build', build, '--out', tmp, *core, *quick]
        elif constants() is None:
            status[stage] = 'skipped: no machine constants (run calibrate)'; continue
        elif stage == 'validate':
            name = constants().name.replace('machine_constants', 'validation_report')
            cmd = [K / 'machine_sim/portable/validate_machine.py', '--constants', constants(), '--out', out / name, '--build', build, *core, *quick]
        elif stage == 'pair':
            cmd = [K / 'pair_hw.py', '--probe', build / 'probe_kernel_cost', '--constants', constants(), '--out', out, *core, *quick]
        elif stage == 'cachecheck':
            if not converge.find_drrun(): status[stage] = 'skipped: no DynamoRIO (mise run build:dynamorio)'; continue
            cmd = [K / 'cache_check.py', '--probe', build / 'probe_kernel_cost', '--constants', constants(), '--out', out / 'cachecheck', *quick]
        else:
            missing = [t for t in ('objdump', 'nm') if not shutil.which(t)]      # the tracers are optional: compare_tracers.py runs what is there, `none` always
            if missing: status[stage] = f'skipped: {", ".join(missing)} not on PATH'; continue
            cmd = [K / 'compare_tracers.py', '--probe', build / 'probe_kernel_cost', '--build', build, '--constants', constants(), '--out', out / 'converge', *core, *quick]
        print(f'\n===== {stage} =====', flush=True)
        t0 = time.time(); log = out / f'{stage}.stdout.log'
        with open(log, 'w') as f:
            p = subprocess.Popen([sys.executable, *map(str, cmd)], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env={**os.environ, 'PYTHONPATH': str(ROOT / 'python')})
            for line in p.stdout: sys.stdout.write(line); f.write(line)
            code = p.wait()
        if stage == 'calibrate' and code == 0:
            import json
            doc = json.loads((out / 'calibrating.json').read_text())
            (out / 'calibrating.json').rename(out / xn.of_constants('machine_constants', doc))
        status[stage] = f'{"ok" if code == 0 else f"FAILED (exit {code})"}, {time.time() - t0:.0f} s'
    summary = ''.join(f'{s}: {v}\n' for s, v in status.items())
    with open(out / 'status.txt', 'a') as f: f.write(summary)
    archive = out.with_name(out.name + '.tar.gz')
    with tarfile.open(archive, 'w:gz') as t: t.add(out, arcname=out.name)
    print(f'\n{summary}folder : {out}\nsend me: {archive}')
    sys.exit(1 if any(v.startswith('FAILED') for v in status.values()) else 0)


if __name__ == '__main__':
    main()
