#!/usr/bin/env python3
"""Experiment 3 (1d) measurement runner. Standard library only. Modes:
  routes   per-route times of the 36 exp3 queries (tune_routes add-eq / measure, one process per query, ONE ROW PER REPETITION: ms + rep_idx + session) = the LABELS of the learned models
  e2e      end-to-end arms (bench_yaml: legacy, cold compiled-in, ForeSum gate / open with a model directory, hand-written Python), interleaved per case and repetition
  check    cross-talk check: the same queries alone on one core vs on all selected cores AT ONCE (decides whether running cores in parallel is safe for timing)
  table    the route TABLE the models are trained on (a workload directory from python/logds/AGREE/data_gen/gen_current_dataset.py, forward + gradients, every route, + the `cover` cases), once per session, one row per repetition
  table-check   the same cross-talk check on three cases of the workload directory
Layout: <out>/parts/*.csv (one file per work item, written atomically -> a killed run never leaves half a query), <out>/done/* (resume markers), <out>/runlog.csv (core, start, seconds, load, frequency), <out>/meta.json.
A SESSION is one full pass over the queries on ONE core (queries in a seeded random order). Sessions are distributed over the selected cores; the session id and core are recorded so between-session offsets can be modelled.
Examples (repo root):
  python3 -m logds.AGREE.data_gen.make_exp3_queries exp3/queries.tsv
  python3 -m logds.AGREE.experiments.exp3.run_experiment3 routes --queries exp3/queries.tsv --build-dir build --out exp3/routes --cores 2 --sessions 4 --reps 7 [--shield]
  python3 -m logds.AGREE.experiments.exp3.run_experiment3 check  --queries exp3/queries.tsv --build-dir build --out exp3/check --cores 2
"""
import argparse, csv, json, os, platform, random, shutil, subprocess, sys, threading, time, hashlib

from logds.AGREE.experiments.commons.paths import repo_root
HERE = os.path.dirname(os.path.abspath(__file__))

def experts_file(M):   # the binary experts file (fast to load) when the model directory has one, else the text one; C++ reads either
    b = os.path.join(M, 'experts.bin'); return b if os.path.exists(b) else os.path.join(M, 'experts.txt')

def select_cores(n, avoid0=True):
    """the N fastest PHYSICAL cores (bench_cores.py: measured speed, one logical cpu per core, cpu 0 avoided) and all logical cpus of those cores (the siblings stay idle under --shield)"""
    from logds.AGREE.experiments.commons import bench_cores as bc
    try: return bc.rank(n, True, avoid0)
    except Exception as e: sys.exit(f"core selection failed ({e}); pass --cpus explicitly")

def sha(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''): h.update(b)
    return h.hexdigest()[:16]

def sysinfo(cpu):
    def rd(p):
        try: return open(p).read().strip()
        except OSError: return ''
    return rd('/proc/loadavg').split()[0] if rd('/proc/loadavg') else '', rd(f'/sys/devices/system/cpu/cpu{cpu}/cpufreq/scaling_cur_freq')

def load_queries(path):
    return [r for r in csv.reader(open(path), delimiter='\t') if r]

def write_meta(a, cpus, sib, extra):
    m = {'argv': sys.argv, 'cpus': cpus, 'siblings': sib, 'host': platform.node(), 'kernel': platform.release(), 'start': time.strftime('%F %T'), **extra}
    for k in ('lscpu',):
        try: m[k] = subprocess.run([k], capture_output=True, text=True).stdout
        except OSError: pass
    m['governor'] = {c: (open(f'/sys/devices/system/cpu/cpu{c}/cpufreq/scaling_governor').read().strip() if os.path.exists(f'/sys/devices/system/cpu/cpu{c}/cpufreq/scaling_governor') else None) for c in cpus}
    json.dump(m, open(os.path.join(a.out, 'meta.json'), 'w'), indent=1)

def run_item(cmd, a, cpu, log, lock, tag, timeout):
    from logds.AGREE.experiments.commons import bench_cores as bc; pre = bc.exec_prefix(cpu, a.shield)
    load, freq = sysinfo(cpu); t0 = time.time()
    if a.dry_run: print(' '.join(pre + cmd)); return 0
    errf = os.path.join(a.out, 'logs', tag + '.err'); os.makedirs(os.path.dirname(errf), exist_ok=True)
    try:
        with open(errf, 'w') as ef: rc = subprocess.run(pre + cmd, stdout=subprocess.DEVNULL, stderr=ef, timeout=timeout, env=dict(os.environ)).returncode
        if rc == 0: os.remove(errf)
        else: print(f'  {tag}: rc={rc}; stderr ({errf}): ' + open(errf).read().strip()[-300:].replace('\n', ' | '), flush=True)
    except subprocess.TimeoutExpired: rc = 124
    with lock: log.writerow([tag, cpu, time.strftime('%F %T', time.localtime(t0)), f'{time.time() - t0:.2f}', rc, load, freq])
    return rc

def worker(items, a, cpu, log, lock, errors):
    for tag, cmd, part, timeout in items:
        done = os.path.join(a.out, 'done', tag)
        if os.path.exists(done) and not a.force: continue
        tmp = part + '.tmp'
        for p in (tmp, tmp + '.params'):
            if os.path.exists(p): os.remove(p)
        c = [x.replace('{PART}', tmp) for x in cmd]; rc = run_item(c, a, cpu, log, lock, tag, timeout)
        if a.dry_run: continue
        if rc == 0 and os.path.exists(tmp):
            os.replace(tmp, part); open(done, 'w').close()
            if os.path.exists(tmp + '.params'): os.replace(tmp + '.params', part + '.params')
            if os.path.exists(tmp + '.lock'): os.remove(tmp + '.lock')
        else: errors.append((tag, rc)); print(f'  ! {tag} rc={rc} (not marked done; rerun resumes)', flush=True)
        print(f'  {tag} cpu{cpu} rc={rc}', flush=True)

def run_pool(plan, a, cpus, extra_meta):
    """plan: {cpu: [(tag, cmd, part, timeout)...]}"""
    os.makedirs(os.path.join(a.out, 'parts'), exist_ok=True); os.makedirs(os.path.join(a.out, 'done'), exist_ok=True)
    if not a.dry_run: write_meta(a, cpus, a.siblings, extra_meta)
    lf = open(os.path.join(a.out, 'runlog.csv'), 'a', newline='', buffering=1); log = csv.writer(lf); lock = threading.Lock(); errors = []
    if lf.tell() == 0: log.writerow(['tag', 'cpu', 'start', 'seconds', 'rc', 'loadavg1', 'cur_freq_khz'])
    ths = [threading.Thread(target=worker, args=(it, a, c, log, lock, errors)) for c, it in plan.items()]
    [t.start() for t in ths]; [t.join() for t in ths]; lf.close()
    print(f'finished; {len(errors)} items failed' + (': ' + ', '.join(t for t, _ in errors[:10]) if errors else '')); return errors

def distribute(sessions, cpus):
    return {s: cpus[s % len(cpus)] for s in range(sessions)}

def mode_routes(a, cpus):
    Q = load_queries(a.queries); tune = os.path.join(a.build_dir, 'tune_routes'); plan = {c: [] for c in cpus}; amap = distribute(a.sessions, cpus)
    for s in range(a.sessions):
        order = list(range(len(Q))); random.Random(1000 + s).shuffle(order)
        for qi in order:
            r = Q[qi]; eq, specs, name = r[6], r[7:], r[5]; tag = f's{s}_q{int(r[0]):03d}'; part = os.path.join(a.out, 'parts', tag + '.csv')
            if a.cases_dir:      # the EXACT tensors of experiment 3 (make_exp3_cases.py): tune_routes measure on that case directory, one case per process
                cmd = [tune, 'measure', a.cases_dir, '{PART}', '--only', r[1], '--reps', str(a.reps), '--wants', 'dense,coo', '--bind', a.bind, '--backward', '1', '--stream', '1', '--rep-rows', '1', '--session', str(s)]
            else:      # same shapes / densities, tensors drawn by tune_routes from the spec (uniform pattern, fixed seed per query: identical in every session)
                cmd = [tune, 'add-eq', '{PART}', eq] + specs + ['--group', 'exp3', '--name', name, '--reps', str(a.reps), '--wants', 'dense,coo', '--bind', a.bind, '--backward', '1', '--stream', '1', '--rep-rows', '1', '--session', str(s), '--seed', str(int(r[0]) + 1)]
            if a.isolate: cmd += ['--isolate', '1', '--mem-limit-gb', str(a.mem_gb), '--case-timeout', str(a.case_timeout)]
            plan[amap[s]].append((tag, cmd, part, a.item_timeout))
    print(f'{len(Q)} queries x {a.sessions} sessions on cores {cpus} (session -> core: {amap})')
    return run_pool(plan, a, cpus, {'mode': 'routes', 'tune_routes_sha': sha(tune) if os.path.exists(tune) else None, 'session_core': amap, 'bind': a.bind, 'reps': a.reps})

def e2e_arms(a):
    b = os.path.join(a.build_dir, 'bench_yaml'); base = [b, '--config', a.config, '--impl', 'std', '--variant', 'jit']; M = a.models; env = {}
    fs = ([f'LOGDS_EXPERTS={experts_file(M)}', f'LOGDS_STUDENT={M}/student_fwd.txt', f'LOGDS_STUDENT_BWD={M}/student_bwd.txt', f'LOGDS_GATEWAY={M}/gateway.txt', f'LOGDS_GATEWAY_BWD={M}/gateway_bwd.txt'] if M else None)
    arms = {'legacy': base + ['--engine', 'legacy'], 'cold': base + ['--engine', 'auto', '--cold', '--sparse-inputs']}
    if fs: arms['fs_gate'] = ['env'] + fs + base + ['--engine', 'auto', '--cold', '--sparse-inputs']; arms['fs_open'] = ['env'] + fs + base + ['--engine', 'auto', '--cold', '--sparse-inputs', '--open-gate']
    if a.python: arms['python'] = [a.python, '-m', 'logds.AGREE.experiments.commons.bench_yaml', '--config', a.config, '--hand', '--variants', 'none']
    if a.python:   # PyTorch's OWN plan for the same YAML model (not the hand-written kernels): eager = the model interpreted op by op (torch.einsum on the dense operands), script = torch.jit.trace of it (+ compile with --py-variants eager,script,compile). The dense operands are PyTorch's cost, not ours: a case that cannot run (memory limit = prlimit --as, timeout) simply has no row and is reported as missing.
        arms['pyplan'] = ['prlimit', f'--as={int(a.mem_gb * 2 ** 30)}', '--', a.python, '-m', 'logds.AGREE.experiments.commons.bench_yaml', '--config', a.config, '--variants', a.py_variants]
    return arms

def mode_e2e(a, cpus):
    b = os.path.join(a.build_dir, 'bench_yaml'); cases = subprocess.run([b, '--config', a.config, '--list'], capture_output=True, text=True).stdout.split(); cases = [c for c in cases if not a.cases or c in a.cases.split(',')]; arms = e2e_arms(a); wanted = a.arms.split(',') if a.arms else list(arms)
    plan = {c: [] for c in cpus}; amap = distribute(a.sessions, cpus)
    for s in range(a.sessions):
        order = cases[:]; random.Random(2000 + s).shuffle(order)
        for case in order:
            for rep in range(a.reps):                       # interleaved: every arm of a (case, rep) runs back to back
                for arm in wanted:
                    if arm not in arms: continue
                    tag = f's{s}_{case}_r{rep}_{arm}'; part = os.path.join(a.out, 'parts', tag + '.csv'); cmd = arms[arm][:]; cmd += ['--case', case, '--csv', '{PART}']
                    if arm == 'python': cmd = [c for c in cmd]
                    plan[amap[s]].append((tag, cmd, part, a.item_timeout))
    print(f'{len(cases)} cases x {a.reps} reps x arms {wanted} x {a.sessions} sessions on cores {cpus}')
    return run_pool(plan, a, cpus, {'mode': 'e2e', 'bench_yaml_sha': sha(b), 'models': a.models, 'session_core': amap, 'arms': wanted})

def mode_check(a, cpus):
    Q = load_queries(a.queries); pick = [Q[0], Q[len(Q) // 2], Q[-1]]; tune = os.path.join(a.build_dir, 'tune_routes'); res = {}
    for label, group in (('alone', cpus[:1]), ('together', cpus)):
        plan = {c: [] for c in group}
        for c in group:
            for r in pick:
                tag = f'{label}_cpu{c}_q{r[0]}'; part = os.path.join(a.out, 'parts', tag + '.csv')
                plan[c].append((tag, [tune, 'add-eq', '{PART}', r[6]] + r[7:] + ['--group', 'check', '--name', r[5], '--reps', str(a.reps), '--wants', 'dense', '--bind', 'native', '--backward', '0', '--stream', '0', '--seed', '1'], part, a.item_timeout))
        a.force = True; run_pool(plan, a, group, {'mode': 'check', label: group})
    import statistics, math
    def med(path):
        d = {}
        for row in csv.DictReader(open(path)):
            if row['status'] == 'ok' and row['want'] in ('any', 'dense'): d[(row['case'], row['route'], row['want'])] = float(row['ms'])
        return d
    alone = {r[0]: med(os.path.join(a.out, 'parts', f'alone_cpu{cpus[0]}_q{r[0]}.csv')) for r in pick}; ratios = []
    for c in cpus:
        for r in pick:
            t = med(os.path.join(a.out, 'parts', f'together_cpu{c}_q{r[0]}.csv')); ratios += [t[k] / alone[r[0]][k] for k in t if k in alone[r[0]] and alone[r[0]][k] > 0.05]
    g = math.exp(statistics.mean(math.log(x) for x in ratios)); q = sorted(ratios)
    print(f'cross-talk: {len(ratios)} (route, query) pairs slower than 0.05 ms; together/alone geometric mean {g:.3f}, median {q[len(q)//2]:.3f}, p90 {q[int(.9*len(q))]:.3f}, max {q[-1]:.3f}')
    print('  ~1.00-1.03: parallel cores are safe; > 1.10: use --cores 1 (or fewer cores)')

def table_cases(a):
    """the base cases of a workload directory (manifest2.csv, first column), in file order"""
    return [r[0] for i, r in enumerate(csv.reader(open(os.path.join(a.cases_dir, 'manifest2.csv')))) if i and r]

def mode_table(a, cpus):
    """the route TABLE of the learned models: every case of --cases-dir (forward + gradients, every applicable route, native binding, dense / coo / stream deliveries) once per session, ONE ROW PER REPETITION
    (ms, rep_idx) with the session id on every row; plus the `cover` cases (every registered algorithm on its witness query at several sizes and densities). One item = one case (one process, resumable)."""
    tune = os.path.join(a.build_dir, 'tune_routes'); cases = table_cases(a); plan = {c: [] for c in cpus}; amap = distribute(a.sessions, cpus)
    cover = [(sc, d) for sc in a.cover_scales.split(',') for d in a.cover_densities.split(',')] if a.cover_scales else []
    common = ['--reps', str(a.reps), '--rep-rows', '1', '--bind', a.bind]
    for s in range(a.sessions):
        items = [('case', c) for c in cases] + [('cover', x) for x in cover]; random.Random(3000 + s).shuffle(items)
        for kind, x in items:
            if kind == 'case':
                tag = f's{s}_{x}'; cmd = [tune, 'measure', a.cases_dir, '{PART}', '--only', x, '--exact', '1', '--session', str(s), '--wants', 'dense,coo', '--backward', '1', '--stream', '1'] + common
            else:
                tag = f's{s}_cover.s{x[0]}.d{x[1]}'; cmd = [tune, 'cover', '{PART}', '--scales', x[0], '--densities', x[1], '--session', str(s), '--wants', 'dense,coo', '--stream', '1'] + common
            if a.isolate: cmd += ['--isolate', '1', '--mem-limit-gb', str(a.mem_gb), '--case-timeout', str(a.case_timeout)]
            plan[amap[s]].append((tag, cmd, os.path.join(a.out, 'parts', tag + '.csv'), a.item_timeout))
    print(f'{len(cases)} cases + {len(cover)} cover items x {a.sessions} sessions on cores {cpus} (session -> core: {amap})')
    return run_pool(plan, a, cpus, {'mode': 'table', 'tune_routes_sha': sha(tune) if os.path.exists(tune) else None, 'session_core': amap, 'bind': a.bind, 'reps': a.reps, 'cases': len(cases)})

def mode_table_check(a, cpus):
    """cross-talk check on the table cases: three cases alone on one core, then on all selected cores at the same time"""
    import statistics, math
    cs = table_cases(a); pick = [cs[len(cs) // 7], cs[len(cs) // 2], cs[(6 * len(cs)) // 7]]; tune = os.path.join(a.build_dir, 'tune_routes')
    for label, group in (('alone', cpus[:1]), ('together', cpus)):
        plan = {c: [] for c in group}
        for c in group:
            for x in pick:
                tag = f'{label}_cpu{c}_{x}'; plan[c].append((tag, [tune, 'measure', a.cases_dir, '{PART}', '--only', x, '--exact', '1', '--reps', str(a.reps), '--wants', 'dense', '--bind', 'native', '--backward', '0', '--stream', '0'], os.path.join(a.out, 'parts', tag + '.csv'), a.item_timeout))
        a.force = True; run_pool(plan, a, group, {'mode': 'check', label: group})
    def med(path):
        d = {}
        for row in csv.DictReader(open(path)):
            if row['status'] == 'ok' and row['want'] in ('any', 'dense'): d[(row['case'], row['route'], row['want'])] = float(row['ms'])
        return d
    alone = {x: med(os.path.join(a.out, 'parts', f'alone_cpu{cpus[0]}_{x}.csv')) for x in pick}; ratios = []
    for c in cpus:
        for x in pick:
            t = med(os.path.join(a.out, 'parts', f'together_cpu{c}_{x}.csv')); ratios += [t[k] / alone[x][k] for k in t if k in alone[x] and alone[x][k] > 0.05]
    g = math.exp(statistics.mean(math.log(v) for v in ratios)); q = sorted(ratios)
    print(f'cross-talk: {len(ratios)} (route, case) pairs slower than 0.05 ms; together/alone geometric mean {g:.3f}, median {q[len(q)//2]:.3f}, p90 {q[int(.9*len(q))]:.3f}, max {q[-1]:.3f}')
    print('  ~1.00-1.03: parallel cores are safe; > 1.10: use --cores 1 (or fewer cores)')

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter); ap.add_argument('mode', choices=['routes', 'e2e', 'check', 'table', 'table-check']); ap.add_argument('--queries', default='exp3/queries.tsv'); ap.add_argument('--build-dir', required=True); ap.add_argument('--out', required=True)
    ap.add_argument('--cases-dir', help='routes: measure the exact experiment-3 tensors (directory from make_exp3_cases.py) instead of tensors generated from the shape / density'); ap.add_argument('--cores', type=int, default=1); ap.add_argument('--cpus', help='explicit physical-core list instead of select_cores (comma list)'); ap.add_argument('--sessions', type=int, default=3); ap.add_argument('--reps', type=int, default=7)
    ap.add_argument('--bind', default='native', help="operand bindings per query; exp3 binds the sparse input natively. 'native,all:pinned,all:fresh' is the training-table set: it costs ~10-15x more per query (chain3 n512 d0.1 took 480 s per session)"); ap.add_argument('--isolate', type=int, default=1); ap.add_argument('--mem-gb', type=float, default=6.0); ap.add_argument('--case-timeout', type=int, default=600); ap.add_argument('--item-timeout', type=int, default=3600)
    ap.add_argument('--shield', action='store_true', help='isolate the selected physical cores (primary + SMT siblings): systemd AllowedCPUs on cgroup v2, else cset (SHIELD_BACKEND=systemd|cset); needs sudo'); ap.add_argument('--dry-run', action='store_true'); ap.add_argument('--force', action='store_true', help='redo items already done')
    ap.add_argument('--config', help='e2e: experiments/einsum.yaml (from python/logds/AGREE/data_gen/gen_experiments.py --suite einsum)'); ap.add_argument('--models', help='e2e: directory with experts.txt student_fwd.txt student_bwd.txt gateway.txt gateway_bwd.txt'); ap.add_argument('--arms', help='e2e: comma list of legacy,cold,fs_gate,fs_open,python')
    ap.add_argument('--py-variants', default='eager,script', help='e2e: PyTorch plan variants of the YAML model for the pyplan arm (eager, script = torch.jit.trace, script_fused, compile)'); ap.add_argument('--cases', help='e2e: comma list of case ids (a fold\'s held-out cases); default all'); ap.add_argument('--python', help='e2e: python interpreter for the hand-written variants (needs torch)'); ap.add_argument('--repo', default=repo_root())
    ap.add_argument('--cover-scales', default='1,2,4,8', help='table: scales of the cover cases (empty = none)'); ap.add_argument('--cover-densities', default='0.5,1,2', help='table: densities of the cover cases')
    a = ap.parse_args()
    if a.cpus: cpus = [int(x) for x in a.cpus.split(',')]; from logds.AGREE.experiments.commons import bench_cores as bc; a.siblings = bc.siblings_of(cpus)
    else: cpus, a.siblings = select_cores(a.cores)
    os.makedirs(a.out, exist_ok=True); print(f'primary cores {cpus}; shielded {a.siblings if a.shield else "no"}')
    if a.shield and not a.dry_run:
        from logds.AGREE.experiments.commons import bench_cores as bc; bc.shield(a.siblings)
    try:
        {'routes': mode_routes, 'e2e': mode_e2e, 'check': mode_check, 'table': mode_table, 'table-check': mode_table_check}[a.mode](a, cpus)
    finally:
        if a.shield and not a.dry_run:
            from logds.AGREE.experiments.commons import bench_cores as bc; bc.release()

if __name__ == '__main__': main()
