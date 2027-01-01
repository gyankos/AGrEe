#!/usr/bin/env python3
"""The hardware fitting experiments, one after the other, into one folder and one archive to report. Run through mise:  mise run hw  [calibrate] [validate] [routes] [pair] [cachecheck] [converge]

    calibrate   probes this computer                      -> machine_constants_*.json (with the OS view and llvm-mca's port wiring)
    validate    simulator against microbenchmarks         -> validation_report_*.json
    routes      every registered algorithm (tune_routes): generate the call recorder from the kernel headers, compile, record which kernels each runs with what sizes, then time the same cases
                from L1 to DRAM sizes           -> routes/kernel_calls.json, routes/timed.csv
    pair        every probed kernel: measured vs predicted -> pairing_*.{json,csv,log}
    adapt       NOTHING is run again: on the times of calibrate / validate / pair, the simulator's configuration (structure, constants, lowering rules) is changed until no change helps,
                then every kernel case is predicted again   -> adapt/converge_*.{json,log}, adapt/machine_constants_refined_*.json, adapt/second_run/pairing_*
    cachecheck  hw.py's cache and TLB misses against drcachesim on the same traces (no timing) -> cachecheck/cache_check_*.{json,log}
    converge    adapts probe rules and constants against kernel traces                    -> converge_*.{json,log}
                Once with no tracer (predicted against measured), once per tracer that is there (valgrind AVX2, DynamoRIO AVX2 and native), compared -> converge/tracer_comparison_*.{md,json}
                (HW_TRACERS=none,dynamorio_native picks some of them)
    order       alternative algorithms on identical inputs: partial order from the measured repetitions against the one hw.py predicts (cpo.py), and the measured order of
                the routes timed on shared tensors (routes/sets.csv), each route replayed from its own trace (DynamoRIO) -> order/order_check_*.{md,json}

cachecheck needs DynamoRIO (mise run build:dynamorio); converge needs no tracer.

Environment (mise.toml): BUILD_DIR, HW_OUT, HW_QUICK=1 (shorter probes, fewer cases: to check the set-up, not to report), CPU (the timing core), SHIELD, GOVERNOR.
A later run of single stages continues in the newest folder of this computer; `all` or no stage starts a new one."""
import atexit, os, platform, shutil, subprocess, sys, tarfile, tempfile, threading, time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
K = ROOT / 'python/logds/AGREE/train_models/cost_model/kernel_descriptors'
sys.path.insert(0, str(K))
import export_names as xn  # noqa: E402
import converge  # noqa: E402
import hw_model

QUIET_MINUTES = float(os.environ.get('HW_QUIET_MINUTES', '5'))


def sudo_for_the_whole_run():
    """SHIELD=1 / GOVERNOR=1 need sudo again and again, hours apart, and no stage can ask for a password: check now, and keep the ticket alive"""
    wanted = [v for v in ('SHIELD', 'GOVERNOR') if os.environ.get(v) == '1']
    if not wanted:
        return
    ask = lambda *a: subprocess.run(['sudo', '-n', *a], stdin=subprocess.DEVNULL, capture_output=True).returncode == 0
    if not ask('true'):
        names = ' and '.join(f'{v}=1' for v in wanted)
        sys.exit(f'{names}: sudo would ask for a password in the middle of the run.\n'
                 f'  run `sudo -v`, then the same command again in this terminal')
    print(f'{" ".join(wanted)}: using sudo, kept alive until the run ends', flush=True)

    def keep():                      # as scripts/exp3/run_table.sh
        while True:
            ask('true')
            time.sleep(45)

    threading.Thread(target=keep, daemon=True).start()


def processes(root):
    """'pid state cpu-seconds command' of `root` and its descendants (Linux /proc); state: R running, S sleeping, D waiting for the disk / kernel, T stopped"""
    procs = {}
    for d in Path('/proc').glob('[0-9]*'):
        try:
            stat = (d / 'stat').read_text(); rest = stat[stat.rindex(')') + 2:].split(); cmd = (d / 'cmdline').read_bytes().replace(b'\0', b' ').decode(errors='replace')
            procs[int(d.name)] = (int(rest[1]), rest[0], (int(rest[11]) + int(rest[12])) / os.sysconf('SC_CLK_TCK'), cmd.strip())
        except (OSError, ValueError, IndexError):
            continue
    out, todo = [], [(root, 0)]
    while todo:
        pid, depth = todo.pop()
        if pid in procs:
            _, state, cpu, cmd = procs[pid]; out.append(f"{'  ' * depth}{pid} {state} {cpu:.0f}s {cmd[-200:]}")
        todo += [(c, depth + 1) for c, v in procs.items() if v[0] == pid]
    return out


def watch(pid, heard, done, log):
    """after QUIET_MINUTES without a line of output, and every so often after that, say what is running"""
    told = 0.0
    while not done.wait(min(30.0, QUIET_MINUTES * 60)):
        now = time.time()
        if now - max(heard[0], told) < QUIET_MINUTES * 60:
            continue
        told = now
        text = f'[waiting] no output for {(now - heard[0]) / 60:.0f} min; running now:\n' + ''.join(f'    {l}\n' for l in processes(pid))
        sys.stdout.write(text); sys.stdout.flush(); log.write(text); log.flush()


STAGES = ('calibrate', 'validate', 'routes', 'pair', 'adapt', 'cachecheck', 'converge', 'order')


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


# the stages whose results each stage reads
NEEDS = {'validate': ('calibrate',), 'pair': ('calibrate',), 'adapt': ('calibrate', 'validate', 'pair'), 'cachecheck': ('calibrate',), 'converge': ('calibrate',), 'order': ('calibrate', 'routes', 'adapt')}


def with_missing(stages, out, model):
    """the stages asked for, plus every earlier one whose result one of them reads and the run folder does not have: what is missing is run, never skipped"""
    there = {'calibrate': lambda: newest(out, f'machine_constants_{model}_*[0-9].json'), 'routes': lambda: newest(out / 'routes', 'sets.csv'),
             'validate': lambda: newest(out, f'validation_report_{model}_*.json'), 'pair': lambda: newest(out, f'pairing_{model}_*.json'), 'adapt': lambda: newest(out / 'adapt', f'machine_constants_refined_{model}_*.json')}
    wanted = set(stages)
    def need(stage):
        for n in NEEDS.get(stage, ()):
            if n not in wanted and not there[n]():
                print(f'{stage} reads the results of {n}, which this run folder does not have: {n} runs first', flush=True); wanted.add(n); need(n)
    for stage in [s for s in STAGES if s in stages]: need(stage)
    return [s for s in STAGES if s in wanted]


def campaign_core(out):
    """the ONE cpu every stage of a run folder is timed on: CPU=n, else the one the folder was started on, else the project's selection, made once here.
    It is exported, so that the programs a stage starts (a recalibration inside converge) do not choose again"""
    import timing_core as tc
    env = out / 'environment.txt'
    recorded = next((l.split(':', 1)[1].strip() for l in env.read_text().splitlines() if l.startswith('timing_cpu:')), None) if env.exists() else None
    cpu = tc.cpu(os.environ.get('CPU') or (recorded if recorded and recorded.isdigit() else None))
    os.environ['LOGDS_TIMING_CPU'] = cpu
    print(f'timing core for every stage: cpu {cpu}', flush=True)
    return cpu


def second_run(out, times, model):
    """every case of `times` predicted again with the adapted configuration, and the two runs side by side"""
    import json
    refined = newest(out / 'adapt', f'machine_constants_refined_{model}_*.json')
    r = subprocess.run([sys.executable, str(K / 'pair_hw.py'), '--measured', str(times), '--constants', str(refined), '--rules', str(out / 'adapt' / 'extraction_rules.json'), '--out', str(out / 'adapt' / 'second_run')],
                       env={**os.environ, 'PYTHONPATH': str(ROOT / 'python')}, stdin=subprocess.DEVNULL, capture_output=True, text=True)
    if r.returncode: print(r.stdout[-1500:] + r.stderr[-1500:]); return r.returncode
    first = json.loads(times.read_text())['summary']; second = json.loads(newest(out / 'adapt' / 'second_run', 'pairing_*.json').read_text())['summary']
    cell = lambda s: f"{100 * s['hw_ns']['median_abs_err']:6.1f}%  {s['hw_ns']['median_ratio']:5.2f}x" if s['hw_ns']['n'] else '      -'
    lines = [f"{'hw.py, median':14s}  {'first run |err|, predicted/measured':>36s}  {'second run':>16s}"] + [f'{k:14s}  {cell(first[k]):>36s}  {cell(second[k]):>16s}' for k in first if k in second]
    text = '\n'.join(lines) + '\n'; (out / 'adapt' / 'first_and_second_run.txt').write_text(text); print('\n' + text, flush=True)
    return 0


def scratch_folder(out):
    """every temporary file of the campaign goes to LOGDS_TRACE_DIR (default: the results folder), never to /tmp: the stages, the programs they start and the tracers all read TMPDIR"""
    where = os.environ.get('LOGDS_TRACE_DIR')
    if where and not os.path.isdir(where): sys.exit(f'LOGDS_TRACE_DIR={where} is not a folder (is the disk mounted?)')      # never create it: an unmounted disk would fill this one
    base = Path(where or out).resolve()
    for old in base.glob('agree_tmp_*'):                     # a killed run leaves its trace behind (gigabytes): removed once its process is gone
        pid = old.name.split('_')[2]
        if pid.isdigit() and not Path('/proc', pid).exists():
            print(f'removing the temporary files of an interrupted run: {old}', flush=True); shutil.rmtree(old, ignore_errors=True)
    tmp = Path(tempfile.mkdtemp(prefix=f'agree_tmp_{os.getpid()}_', dir=base))
    atexit.register(shutil.rmtree, tmp, ignore_errors=True)
    os.environ['TMPDIR'] = os.environ['LOGDS_TRACE_DIR'] = str(tmp); tempfile.tempdir = None
    print(f'temporary files and traces in {tmp} ({shutil.disk_usage(tmp).free / 1e9:.0f} GB free)', flush=True)
    return tmp


def main():
    stages = [s for s in sys.argv[1:] if s != 'all'] or list(STAGES)
    if unknown := [s for s in stages if s not in STAGES]: sys.exit(f'unknown stage {unknown}; choose from {", ".join(STAGES)}')
    if not sys.platform.startswith('linux') or platform.machine() not in ('x86_64', 'AMD64'): sys.exit('these experiments need Linux on x86-64 (they read /proc and /sys and pin with sched_setaffinity)')
    build = Path(os.environ.get('BUILD_DIR', 'BUILD-hw'))
    build = build if build.is_absolute() else ROOT / build
    model = xn.slug(xn.cpu_model()); base = Path(os.environ.get('HW_OUT') or ROOT / 'hw_results')
    old = newest(base, f'hw_{model}_*[0-9]') if base.is_dir() else None
    out = old if old and stages != list(STAGES) else base / f'hw_{model}_{xn.stamp()}'
    if source := os.environ.get('HW_MODEL'):          # a saved model: a run folder of its own, that starts where the model stopped
        out = base / f'hw_{model}_{xn.stamp()}'; hw_model.unpack(source, out, model); print(f'model {source} unpacked into {out}', flush=True)
        if not sys.argv[1:]: stages = [s for s in stages if s != 'calibrate']      # the model brings its calibration: only an explicit request redoes it
    stages = with_missing(stages, out, model)
    only_adapt = stages == ['adapt']                      # simulation only: no program of the build is run
    for exe in () if only_adapt else ('probe_machine', 'probe_kernel_cost'):
        if not (build / exe).exists(): sys.exit(f'{build / exe} is missing: mise run build:hw')
    quick = ['--quick'] if os.environ.get('HW_QUICK', '0') == '1' else []
    sudo_for_the_whole_run()
    # how much memory a case may take is asked ONCE, here: every stage (and the programs it starts) sizes its largest cases to it
    sys.path.insert(0, str(K / 'probegen'))
    import record
    os.environ['LOGDS_MEM_BYTES'] = str(record.memory_budget())
    out.mkdir(parents=True, exist_ok=True)
    tmp = scratch_folder(out)
    compiler = compiler_of(build) if (build / 'CMakeCache.txt').exists() else 'unknown'
    core = [] if only_adapt else ['--core', campaign_core(out)]
    info = dict(cpu=xn.cpu_model(), kernel=platform.release(), commit=first_line(['git', '-C', str(ROOT), 'rev-parse', 'HEAD']), compiler=compiler,
                compiler_version=first_line([compiler, '--version']), python=platform.python_version(), valgrind=first_line(['valgrind', '--version']), dynamorio=first_line([converge.find_drrun(), '-version']) if converge.find_drrun() else 'not found',
                llvm_mca=shutil.which('llvm-mca') or 'not found', quick=bool(quick), timing_cpu=(core or ['', 'none'])[1], memory_budget_bytes=os.environ['LOGDS_MEM_BYTES'], shield=os.environ.get('SHIELD', '0'), governor=os.environ.get('GOVERNOR', '0'))
    if not only_adapt: (out / 'environment.txt').write_text(''.join(f'{k}: {v}\n' for k, v in info.items()))
    constants = lambda: newest(out, f'machine_constants_{model}_*[0-9].json')
    os.environ['LOGDS_COMMIT'] = info['commit']          # recorded with every verdict of the hypothesis ledger
    status = {}
    for stage in stages:
        if stage == 'calibrate':
            tmp = out / 'calibrating.json'
            cmd = [K / 'machine_sim/portable/calibrate_machine.py', '--build', build, '--out', tmp, *core, *quick]
        elif stage == 'routes':
            cmd = [K / 'probegen/record.py', '--build', build, '--out', out / 'routes', '--time', *core, *quick]
        elif constants() is None:
            status[stage] = 'skipped: calibrate failed, so there are no machine constants'; continue
        elif stage == 'validate':
            name = constants().name.replace('machine_constants', 'validation_report')
            cmd = [K / 'machine_sim/portable/validate_machine.py', '--constants', constants(), '--out', out / name, '--build', build, *core, *quick]
        elif stage == 'pair':
            cmd = [K / 'pair_hw.py', '--probe', build / 'probe_kernel_cost', '--constants', constants(), '--out', out, *core, *quick]
        elif stage == 'adapt':
            times = newest(out, f'pairing_{model}_*.json')
            if times is None: status[stage] = 'skipped: pair failed, so there are no measured kernel times'; continue
            report = newest(out, f'validation_report_{model}_*.json')
            refined = newest(out / 'adapt', f'machine_constants_refined_{model}_*.json') if (out / 'adapt').is_dir() else None
            resume = refined if refined and refined.stat().st_mtime >= constants().stat().st_mtime else None      # a later calibration starts over
            active = out / 'adapt' / 'extraction_rules.json'
            earlier = sorted(base.glob(f'hw_{model}_*/adapt/hypotheses_{model}.json'), key=lambda p: p.stat().st_mtime)      # this machine's ledger: verdicts carry over, new data may reopen them
            cmd = [K / 'converge.py', '--measured', times, '--constants', resume or constants(), '--out', out / 'adapt', *(['--rules-from', active] if resume and active.exists() else []), *(['--validation', report] if report else []), *(['--ledger-from', earlier[-1]] if earlier else []), *quick]
        elif stage == 'cachecheck':
            if not converge.find_drrun(): status[stage] = 'skipped: no DynamoRIO (mise run build:dynamorio)'; continue
            cmd = [K / 'cache_check.py', '--probe', build / 'probe_kernel_cost', '--constants', constants(), '--out', out / 'cachecheck', *quick]
        elif stage == 'order':      # last: it judges the adapted configuration, and says what to refine next
            refined = newest(out / 'adapt', f'machine_constants_refined_{model}_*.json') if (out / 'adapt').is_dir() else None
            rules = out / 'adapt' / 'extraction_rules.json'; sets = out / 'routes' / 'sets.csv'
            cmd = [K / 'order_check.py', '--probe', build / 'probe_kernel_cost', '--constants', refined or constants(), '--out', out / 'order', *core, *quick,
                   *(['--rules', rules] if refined and rules.exists() else []), *(['--route-sets', sets, '--tune', build / 'tune_routes'] if sets.exists() else [])]
        else:
            missing = [t for t in ('objdump', 'nm') if not shutil.which(t)]      # the tracers are optional: compare_tracers.py runs what is there, `none` always
            if missing: status[stage] = f'skipped: {", ".join(missing)} not on PATH'; continue
            cmd = [K / 'compare_tracers.py', '--probe', build / 'probe_kernel_cost', '--build', build, '--constants', constants(), '--out', out / 'converge', *core, *quick]
        print(f'\n===== {stage} =====', flush=True)
        t0 = time.time(); log = out / f'{stage}.stdout.log'
        with open(log, 'w') as f:
            # unbuffered, and no terminal on stdin (a child asking for a password must fail, not wait); silence is reported with what is running
            p = subprocess.Popen([sys.executable, *map(str, cmd)], stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                                 env={**os.environ, 'PYTHONPATH': str(ROOT / 'python'), 'PYTHONUNBUFFERED': '1'})
            heard = [time.time()]; done = threading.Event()
            watcher = threading.Thread(target=watch, args=(p.pid, heard, done, f), daemon=True); watcher.start()
            for line in p.stdout: heard[0] = time.time(); sys.stdout.write(line); sys.stdout.flush(); f.write(line); f.flush()
            code = p.wait(); done.set()
        if stage == 'adapt' and code == 0:                  # the second run: every case again, with the configuration that was found
            code = second_run(out, times, model)
        if stage == 'calibrate' and code == 0:
            import json
            doc = json.loads((out / 'calibrating.json').read_text())
            (out / 'calibrating.json').rename(out / xn.of_constants('machine_constants', doc))
        status[stage] = f'{"ok" if code == 0 else f"FAILED (exit {code})"}, {time.time() - t0:.0f} s'
    summary = ''.join(f'{s}: {v}\n' for s, v in status.items())
    with open(out / 'status.txt', 'a') as f: f.write(summary)
    try:                                                    # the same analysis for every run, inside the archive; its failure never costs the results
        import hw_postmortem
        print(f'post-mortem: {hw_postmortem.report(out)}')
    except Exception as exc:
        print(f'post-mortem not written: {type(exc).__name__}: {exc}')
    if saved := hw_model.pack(out, model, info['commit'], info.get('dynamorio')):
        print(f'hardware model: {saved}  (HW_MODEL={saved} mise run hw <stages> continues from it)')
    shutil.rmtree(tmp, ignore_errors=True)                  # before the archive: temporary files are not results
    archive = out.with_name(out.name + '.tar.gz')
    with tarfile.open(archive, 'w:gz') as t: t.add(out, arcname=out.name)
    print(f'\n{summary}folder : {out}\nsend me: {archive}')
    sys.exit(1 if any(v.startswith('FAILED') for v in status.values()) else 0)


if __name__ == '__main__':
    main()
