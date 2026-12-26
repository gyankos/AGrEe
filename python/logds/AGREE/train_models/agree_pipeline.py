#!/usr/bin/env python3
"""agree_pipeline.py - the whole AGREE training pipeline as CHECKPOINTED stages (nothing is redone when its inputs and arguments are unchanged).

  a  constants    machine constants (llc_cells, hp4_us, hp2_us) + format-conversion constants of THIS machine                      -> <work>/a_constants/
  b  complexity   witness measurements of every registered algorithm at several sizes/densities (tune_routes cover) + fit of the
                  per-route time-complexity (cost) models                                                                          -> <work>/b_complexity/
  c  data         the tensor data of experiments 1a (jit), 1bc (jit_memory), 1d (einsum), each in ITS OWN folder, + the structural
                  training dataset: every applicable route measured with --reps repetitions on every query (resumable per query) +
                  the time estimates of the b-models for every measured row                                                        -> <work>/c_data/{exp_1a,exp_1bc,exp_1d,table}
  h  held out     how good the decision is on queries the models have not seen: the table split by base case (tune_routes split --by base), every model fitted on the training part only and scored on the rest
                  (time of the chosen route / time of the best one, next to the best single route and the fitted cost models)                    -> <work>/h_heldout/{*.json,metrics.json}
  d  train        d1 cost models refit on the table, d2 estimates, d3 experts (--expert cart | dualhead | both), d4 students (fwd, bwd) distilled
                  from the table with the experts verifying the top-K, d5 gateways, d6 gate labels (fit_gate measure, resumable per grid point), d7 gate (CART)  -> <work>/d_train/, deploy.env

Checkpoints: <work>/.stamps/<step>.json = {command, input fingerprints}; a step is skipped when its stamp matches and its outputs exist. Line-resumable steps (measurement loops) keep <work>/.stamps/<step>.done
(indices of finished lines): an interrupted measurement resumes at the next line. --force STEP[,STEP] redoes steps (and everything after them in the same run); --dry-run prints the commands only.
Timing steps run pinned to --time-core (default auto: the project's rule, timing_core.py: $LOGDS_TIMING_CPU, else the fastest physical core measured by bench_cores), training / building steps to --train-core
(default auto: a cpu that is neither the timing core nor its SMT sibling); never run them at the same time (the stages here are sequential). One process per timed case, one thread. SHIELD=1: timed steps start inside the shield.
--table FILE trains from a route table measured earlier (stages h, d); --table-only leaves the tensors of experiments 1a / 1bc / 1d out of stage c; --no-gate leaves the gate out of stage d (its labels are the longest measurement
after the table: the compiled-in gate stays in use). --events FILE: one JSON line per step, progress and score, for a program that follows the run (the Decision model tab of gui/).

  python -m logds.AGREE.train_models.agree_pipeline --work /data/agree_run [--stages a,b,c,h,d] [--expert cart|dualhead|both] [--reps 5] [--build-dir /tmp/cfg_avx2] [--python /tmp/pt_env/bin/python] [--dry-run] [--quick]
Models for the C++ side are written as deploy.env (LOGDS_EXPERTS / STUDENT / STUDENT_BWD / GATEWAY / GATEWAY_BWD / GATE_META). The dual-head expert is trained and evaluated in Python
(logds/AGREE/models/expert_stack/teacher); the C++ decision path reads only the CART forest format, so --expert dualhead keeps the CART export for deployment (see d_train/README.txt written by the run)."""
import argparse, hashlib, json, os, re, shlex, subprocess, sys, time

from logds.AGREE.experiments.commons.paths import PKG_DIR, repo_root
from logds.AGREE.train_models.cost_model.kernel_descriptors import timing_core
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = repo_root()
SCRIPT_DIR = {'gen_experiments': 'data_gen', 'tensor_table': 'data_gen', 'gen_structural_dataset': 'data_gen', 'fit_expert_stack': 'train_models/expert_stack/trees/cart', 'train_eval': 'train_models/expert_stack/teacher', 'core': 'models/expert_stack/teacher', 'fit_student_stack': 'train_models/student', 'fit_gateway': 'train_models/gateway'}   # script -> its folder in the package: the steps run `python -m logds.AGREE.<folder>.<script>`; the sources are the inputs of the checkpoints
def script_module(name): return 'logds.AGREE.' + SCRIPT_DIR[name].replace('/', '.') + '.' + name
def script_file(name): return os.path.join(PKG_DIR, SCRIPT_DIR[name], name + '.py')


def fingerprint(path):
    if not os.path.exists(path): return None
    st = os.stat(path)
    if st.st_size > 64 << 20: return f'{st.st_size}:{int(st.st_mtime)}'
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for blk in iter(lambda: f.read(1 << 20), b''): h.update(blk)
    return h.hexdigest()[:20]


TITLES = {'a1': 'Measure the machine constants and format conversions', 'b1': 'Measure every algorithm on its witness query', 'b2': 'Fit the time complexity of every algorithm', 'b3': 'Report the coverage',
          'c1': 'Generate the experiment tensors', 'c2': 'List the experiment tensors', 'c3': 'Draw the queries', 'c4': 'Time every route on every query', 'c5': 'Estimate the times of the table',
          'h1': 'Hold out a quarter of the queries', 'h2': 'Fit the cost models on the rest', 'h3': 'Decide which routes stay automatic', 'h4': 'Estimate the held-out times', 'h5': 'Score the experts', 'h6': 'Score the students', 'h7': 'Score the gateway',
          'd1': 'Fit the cost models', 'd2': 'Estimate the times of the table', 'd3a': 'Train the experts (CART forests)', 'd3b': 'Train the experts (dual head)', 'd4': 'Train the students', 'd5': 'Fit the gateways',
          'd6': 'Time the gate grid', 'd7': 'Train the gate'}
def title(name): return 'Name the class of every query' if name.endswith('_classes') else TITLES.get(name.split('_')[0], name) + (' (backward)' if name.endswith('bwd') else ' (forward)' if name.endswith('fwd') else '')


def merge_csv(paths, out):
    with open(out, 'w') as o:
        head = None
        for p in paths:
            if not os.path.exists(p): continue
            with open(p) as f:
                for i, ln in enumerate(f):
                    if i == 0:
                        if head is None: head = ln; o.write(ln)
                        continue
                    if ln != head: o.write(ln)


class Pipeline:
    def __init__(self, a):
        self.a = a; self.work = os.path.abspath(a.work); self.stamps = os.path.join(self.work, '.stamps'); os.makedirs(self.stamps, exist_ok=True)
        self.force = set(x for x in (a.force or '').split(',') if x); self.dirty = False; self.log = []; self.ran = []; self.skipped = []

    def p(self, *parts): return os.path.join(self.work, *parts)

    def event(self, kind, **k):
        if getattr(self.a, 'events', None):
            with open(self.a.events, 'a') as f: f.write(json.dumps({'event': kind, **k}) + '\n')

    def _taskset(self, core, cmd):
        if core is None or self.a.no_taskset: return cmd
        return (timing_core.prefix(core) if core == self.a.time_core else ['taskset', '-c', str(core)]) + cmd      # the timing core: inside the shield when there is one

    def _env(self, extra): e = {'OMP_NUM_THREADS': '1', 'MKL_NUM_THREADS': '1', 'MKL_DYNAMIC': 'FALSE', 'MKL_THREADING_LAYER': 'SEQUENTIAL', **os.environ}; e['LD_LIBRARY_PATH'] = os.path.join(self.a.mkl_root, 'lib') + ':' + e.get('LD_LIBRARY_PATH', ''); mc = self.p('a_constants', 'machine.conf'); e.update({'LOGDS_MACHINE': mc} if os.path.exists(mc) and 'LOGDS_MACHINE' not in e else {}); e.update(extra or {}); return e

    def step(self, name, cmd, inputs=(), outputs=(), core=None, env=None, cwd=None, stdout=None, shell=False):
        """Runs `cmd` (argv list, or a shell string with shell=True) unless the stamp matches. Returns True when it ran (or would run, in --dry-run)."""
        sig = {'cmd': cmd, 'env': env or {}, 'in': {i: fingerprint(i) for i in inputs}}; sp = os.path.join(self.stamps, name + '.json')
        have = os.path.exists(sp) and json.load(open(sp)) == json.loads(json.dumps(sig)) and all(os.path.exists(o) for o in outputs)
        if have and not self.dirty and name not in self.force: self.skipped.append(name); print(f'[skip] {name}', flush=True); self.event('step', name=name, title=title(name), state='kept'); return False
        if name in self.force: self.dirty = True
        argv = cmd if shell else self._taskset(core, cmd); shown = argv if shell else ' '.join(shlex.quote(x) for x in argv)
        print(f'[run ] {name}: {shown}', flush=True)
        if self.a.dry_run: self.ran.append(name); return True
        self.event('step', name=name, title=title(name), state='running', core=core)
        for o in outputs: os.makedirs(os.path.dirname(o), exist_ok=True)
        out = open(stdout, 'w') if stdout else None; t0 = time.time()
        try: r = subprocess.run(argv if not shell else (f'taskset -c {core} ' if core is not None and not self.a.no_taskset else '') + cmd, shell=shell, env=self._env(env), cwd=cwd or ROOT, stdout=out or None, stderr=subprocess.STDOUT if out else None)
        finally:
            if out: out.close()
        if r.returncode != 0: self.event('step', name=name, title=title(name), state='failed', log=stdout); raise SystemExit(f'step {name} failed (exit {r.returncode}); see {stdout or "the console"}. Fix and re-run: finished steps are skipped.')
        sig['in'] = {i: fingerprint(i) for i in inputs}; json.dump(sig, open(sp, 'w'), indent=1); self.ran.append(name); self.dirty = True
        self.event('step', name=name, title=title(name), state='done', seconds=time.time() - t0); print(f'[done] {name} ({time.time() - t0:.0f} s)', flush=True); return True

    def lines(self, name, script_lines, core, outputs=(), env=None, per_line_timeout=None):
        """Line-resumable loop: every line is a shell command; finished line indices are kept in <stamps>/<name>.done."""
        dp = os.path.join(self.stamps, name + '.done'); done = set(int(x) for x in open(dp).read().split()) if os.path.exists(dp) and name not in self.force else set()
        todo = [i for i in range(len(script_lines)) if i not in done]
        if not todo: self.skipped.append(name); print(f'[skip] {name} ({len(script_lines)} lines done)', flush=True); self.event('step', name=name, title=title(name), state='kept'); return False
        print(f'[run ] {name}: {len(todo)} of {len(script_lines)} lines (core {core})', flush=True)
        if self.a.dry_run: print('       first:', script_lines[todo[0]][:200]); self.ran.append(name); return True
        if name in self.force and os.path.exists(dp): os.remove(dp)
        t0 = time.time(); self.event('step', name=name, title=title(name), state='running', core=core, n=len(done), total=len(script_lines))
        for n, i in enumerate(todo):
            r = subprocess.run(script_lines[i], shell=True, env=self._env(env), cwd=ROOT, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=per_line_timeout)
            with open(dp, 'a') as f: f.write(f'{i}\n')          # a non-zero exit (timeout, killed case) is a recorded outcome of the case, not a reason to stop
            self.event('progress', name=name, n=len(done) + n + 1, total=len(script_lines), seconds=time.time() - t0)
            if n % 50 == 0: print(f'       {name}: {len(done) + n + 1}/{len(script_lines)}', flush=True)
        self.event('step', name=name, title=title(name), state='done', seconds=time.time() - t0); self.ran.append(name); self.dirty = True; return True

    # -------------------------------------------------------------------------------------------------------------------------------------------- stages
    def stage_a(self):
        d = self.p('a_constants'); os.makedirs(d, exist_ok=True); mc = os.path.join(d, 'machine.conf'); tr = os.path.join(self.a.build_dir, 'tune_routes')
        self.step('a1_machine_constants', [tr, 'conversions', os.path.join(d, 'models0.txt'), '--machine', mc, '--recalibrate-machine', '1'], [tr], [mc, os.path.join(d, 'models0.txt')], core=self.a.time_core, stdout=os.path.join(d, 'conversions.log'))
        if self.a.machine:      # values refined by hand (the editor's Hardware tab): the two the route decision reads replace the measured ones, so that the models are fitted with what the runs will use
            given = {m[1]: m[2] for m in re.finditer(r'(?m)^\s*param\s+(llc_cells|plan\.l3_bytes)\s+(\S+)', open(self.a.machine).read())}
            if self.a.dry_run or not given: return
            text = re.sub(r'(?m)^\s*param\s+(?:' + '|'.join(re.escape(k) for k in given) + r')\s.*\n', '', open(mc).read()) + ''.join(f'param {k} {v}\n' for k, v in given.items())
            if text != open(mc).read(): open(mc, 'w').write(text); self.dirty = True

    def stage_b(self):
        d = self.p('b_complexity'); os.makedirs(d, exist_ok=True); tr = os.path.join(self.a.build_dir, 'tune_routes'); mc = self.p('a_constants', 'machine.conf'); tab = os.path.join(d, 'cover.csv')
        scales, dens = ('1,2', '1') if self.a.quick else ('1,2,4,8', '0.5,1,2')
        self.step('b1_cover', [tr, 'cover', tab, '--scales', scales, '--densities', dens, '--bind', 'native', '--reps', str(self.a.reps), '--machine', mc], [tr, mc], [tab], core=self.a.time_core, stdout=os.path.join(d, 'cover.log'))
        self.step('b2_fit_complexity', [tr, 'fit', tab, os.path.join(d, 'models_b.txt')], [tr, tab], [os.path.join(d, 'models_b.txt')], core=self.a.train_core, stdout=os.path.join(d, 'fit.log'))
        self.step('b3_coverage_report', [tr, 'coverage', tab], [tr, tab], [os.path.join(d, 'coverage.txt')], core=self.a.train_core, stdout=os.path.join(d, 'coverage.txt'))

    def stage_c(self):
        d = self.p('c_data'); os.makedirs(d, exist_ok=True); py = self.a.python; tr = os.path.join(self.a.build_dir, 'tune_routes'); quick = ['--quick'] if self.a.quick else []
        for folder, suite in () if self.a.table_only else (('exp_1a', 'jit'), ('exp_1bc', 'memory'), ('exp_1d', 'einsum')):      # separate folders: configs, models, tensors, float64 references of each experiment
            o = os.path.join(d, folder); self.step(f'c1_generate_{folder}', [py, '-m', script_module('gen_experiments'), '--out', o, '--suite', suite] + quick, [script_file('gen_experiments')],
                                                  [os.path.join(o, f'{"einsum" if suite == "einsum" else "jit_memory" if suite == "memory" else "jit"}.yaml')], core=self.a.train_core, stdout=os.path.join(d, f'gen_{folder}.log'))
            self.step(f'c2_tensor_table_{folder}', [py, '-m', script_module('tensor_table'), o, os.path.join(d, f'tensors_{folder}.csv')], [script_file('tensor_table')], [os.path.join(d, f'tensors_{folder}.csv')], core=self.a.train_core)
        tab = os.path.join(d, 'table.csv'); sh = os.path.join(d, 'measure_queries.sh')
        self.step('c3_query_list', [py, '-m', script_module('gen_structural_dataset'), sh, tab, '--seed', str(self.a.seed), '--n-rand', str(self.a.n_rand), '--reps', str(self.a.reps), '--tune', tr, '--cap-flops', str(self.a.cap_flops), '--core', str(self.a.time_core), '--n-exp', str(self.a.n_exp), '--cap-cells', str(self.a.cap_cells), '--bind', self.a.bind, '--stream', str(self.a.stream)],
                  [script_file('gen_structural_dataset')], [sh], core=self.a.train_core)
        if self.a.dry_run and not os.path.exists(sh): print('       (query list not generated in --dry-run)'); return
        L = [ln.strip() for ln in open(sh) if ln.strip() and not ln.startswith('#')]
        self.lines('c4_measure_routes', self._shielded(L), self.a.time_core, per_line_timeout=900)            # ONE process per query, `taskset -c <core> ... add-eq` is inside the line; repetitions = --reps
        if os.path.exists(self.p('b_complexity', 'models_b.txt')) or self.a.dry_run: self.step('c5_time_estimates', [tr, 'estimate', tab, '--models', self.p('b_complexity', 'models_b.txt'), '--write', os.path.join(d, 'table_est_b.csv')], [tr, tab, self.p('b_complexity', 'models_b.txt')],
                  [os.path.join(d, 'table_est_b.csv')], core=self.a.train_core, stdout=os.path.join(d, 'estimate_b.log'))

    def _shielded(self, lines):      # `taskset -c N rest` -> the same inside the shield
        if os.environ.get('SHIELD') != '1' or self.a.no_taskset: return lines
        pre = ' '.join(shlex.quote(x) for x in timing_core.prefix(self.a.time_core)); return [re.sub(r'^taskset -c \d+', lambda m: pre, ln) for ln in lines]

    def table(self): return os.path.abspath(self.a.table) if self.a.table else self.p('c_data', 'table.csv')

    def _classes(self, folder, tab):      # the query class of cases named by their equation (gen_structural_dataset); a table with family names (batched_..., star_...) lists none and needs none
        out = os.path.join(folder, 'classes.tsv'); tr = os.path.join(self.a.build_dir, 'tune_routes')
        self.step('d5_classes' if folder == self.p('d_train') else 'h7_classes', [tr, 'classes', tab], [tr, tab], [out], core=self.a.train_core, stdout=out)
        return ['--classes', out] if self.a.dry_run or any(ln.count('\t') == 2 for ln in open(out)) else []

    def stage_h(self):
        d = self.p('h_heldout'); os.makedirs(d, exist_ok=True); py = self.a.python; tr = os.path.join(self.a.build_dir, 'tune_routes'); tab = self.table(); c = self.a.train_core; seed = str(self.a.seed)
        f = lambda n: os.path.join(d, n); train, test, mod, est = f('train.csv'), f('test.csv'), f('models.txt'), f('test_est.csv')
        self.step('h1_split', [tr, 'split', tab, train, test, '--test-frac', '0.25', '--seed', seed, '--by', 'base'], [tr, tab], [train, test], core=c, stdout=f('split.log'))
        self.step('h2_cost_models', [tr, 'fit', train, mod], [tr, train], [mod], core=c, stdout=f('fit.log'))
        self.step('h3_prune', [tr, 'prune', train, mod], [tr, train], [mod], core=c, stdout=f('prune.log'))       # rewrites models.txt: which routes `auto` may choose, derived from the training part
        self.step('h4_estimates', [tr, 'estimate', test, '--models', mod, '--write', est], [tr, test, mod], [est], core=c, stdout=f('est.log'))
        self.step('h5_experts', [py, '-m', script_module('fit_expert_stack'), tab, test, est, '--seed', seed, '--metrics', f('experts.json')], [tab, test, est, script_file('fit_expert_stack')], [f('experts.json')], core=c, stdout=f('experts.log'))
        for ph in ('fwd', 'bwd'):
            self.step(f'h6_student_{ph}', [py, '-m', script_module('fit_student_stack'), tab, test, est, '--seed', seed, '--phase', ph, '--metrics', f(f'student_{ph}.json')], [tab, test, est, script_file('fit_student_stack')], [f(f'student_{ph}.json')], core=c, stdout=f(f'student_{ph}.log'))
        cl = self._classes(d, tab)
        for ph in ('fwd', 'bwd'):
            self.step(f'h7_gateway_{ph}', [py, '-m', script_module('fit_gateway'), tab, f(f'gateway_{ph}'), '--phase', ph, '--train', train, '--test', test] + cl, [tab, train, test], [f(f'gateway_{ph}.txt')], core=c, stdout=f(f'gateway_{ph}.log'))
        if self.a.dry_run: return
        m = {'table': tab, 'seed': self.a.seed, 'experts': json.load(open(f('experts.json'))), 'student_fwd': json.load(open(f('student_fwd.json'))), 'student_bwd': json.load(open(f('student_bwd.json')))}
        for ph in ('fwd', 'bwd'):
            x = re.search(r'held-out small cases (\d+): geomean pick/best ([\d.]+)', open(f(f'gateway_{ph}.log')).read())
            if x: m[f'gateway_{ph}'] = {'n': int(x[1]), 'geomean_ratio': float(x[2])}
        json.dump(m, open(f('metrics.json'), 'w'), indent=1); self.event('scores', **m)

    def stage_d(self):
        d = self.p('d_train'); os.makedirs(d, exist_ok=True); py = self.a.python; tr = os.path.join(self.a.build_dir, 'tune_routes'); fg = os.path.join(self.a.build_dir, 'fit_gate'); tab = self.table(); c = self.a.train_core
        mod, est = os.path.join(d, 'models.txt'), os.path.join(d, 'est.csv'); seed = str(self.a.seed)
        self.step('d1_cost_models', [tr, 'fit', tab, mod], [tr, tab], [mod], core=c, stdout=os.path.join(d, 'fit.log'))
        self.step('d2_estimates', [tr, 'estimate', tab, '--models', mod, '--write', est], [tr, tab, mod], [est], core=c, stdout=os.path.join(d, 'est.log'))
        ex = os.path.join(d, 'experts.bin')   # binary (C++ loads it ~45x faster); --experts-text also writes experts.txt
        if self.a.expert in ('cart', 'both', 'dualhead'):      # the CART forest is what the C++ decision path reads, so it is always trained
            self.step('d3a_experts_cart', [py, '-m', script_module('fit_expert_stack'), tab, tab, est, '--seed', seed, '--all', '--export', ex] + (['--export-text', os.path.join(d, 'experts.txt')] if self.a.experts_text else []), [tab, est, script_file('fit_expert_stack')], [ex], core=c, stdout=os.path.join(d, 'experts.log'))
        if self.a.expert in ('dualhead', 'both'):
            o = os.path.join(d, 'dualhead')
            self.step('d3b_experts_dualhead', [py, '-m', script_module('train_eval'), 'train', '--table', tab, '--out', o, '--model', self.a.dh_model, '--beta', str(self.a.dh_beta), '--epochs', str(self.a.dh_epochs), '--seed', seed],
                      [tab, script_file('core')], [os.path.join(o, 'meta.json')], core=c, stdout=os.path.join(d, 'dualhead.log'))
        students = {}
        for ph in ('fwd', 'bwd'):
            students[ph] = os.path.join(d, f'student_{ph}.txt')
            self.step(f'd4_student_{ph}', [py, '-m', script_module('fit_student_stack'), tab, tab, est, '--seed', seed, '--all', '--phase', ph, '--export-student', students[ph]], [tab, est, ex], [students[ph]], core=c, stdout=os.path.join(d, f'student_{ph}.log'))
        gw, gwb = os.path.join(d, 'gateway'), os.path.join(d, 'gateway_bwd')
        cl = self._classes(d, tab)
        self.step('d5_gateway_fwd', [py, '-m', script_module('fit_gateway'), tab, gw, '--phase', 'fwd'] + cl, [tab], [gw + '.txt'], core=c, stdout=os.path.join(d, 'gateway.log'))
        self.step('d5_gateway_bwd', [py, '-m', script_module('fit_gateway'), tab, gwb, '--phase', 'bwd'] + cl, [tab], [gwb + '.txt'], core=c, stdout=os.path.join(d, 'gateway_bwd.log'))
        env = {'LOGDS_EXPERTS': ex, 'LOGDS_STUDENT': students['fwd'], 'LOGDS_STUDENT_BWD': students['bwd'], 'LOGDS_GATEWAY': gw + '.txt', 'LOGDS_GATEWAY_BWD': gwb + '.txt'}
        if self.a.no_gate: return self._deploy(d, env)
        labels = {}
        for grid in ('train', 'val', 'trainstar'):      # gate labels = measured with THESE models in place (the gate sits on top of them)
            labels[grid] = os.path.join(d, f'gate_{grid}.csv'); n = self._grid_count(fg, grid)
            cmds = self._shielded([f'taskset -c {self.a.time_core} {shlex.quote(fg)} measure --grid {grid} --index {i} --csv {shlex.quote(labels[grid])}' for i in range(n)])
            if self.a.quick: cmds = cmds[:20]
            self.lines(f'd6_gate_labels_{grid}', cmds, self.a.time_core, env=env)
        gm = os.path.join(d, 'gate_meta.txt')
        if self.a.dry_run and not os.path.exists(labels['train']): print('       (gate training not planned in --dry-run before labels exist)'); return
        merged = os.path.join(d, 'gate_train_all.csv')      # the star points are training data of the gate too (gate_refit_v12)
        if not self.a.dry_run and (self.dirty or not os.path.exists(merged)): merge_csv([labels['train'], labels['trainstar']], merged)
        self.step('d7_gate_train', [fg, 'train', '--train', merged, '--val', labels['val'], '--save', gm, '--max-depth', '5'], [fg, merged, labels['val']], [gm], core=c, stdout=os.path.join(d, 'gate.log'))
        self._deploy(d, {**env, 'LOGDS_GATE_META': gm})

    def _deploy(self, d, env):
        if self.a.dry_run: return
        mc = self.p('a_constants', 'machine.conf'); env = {**env, **({'LOGDS_MACHINE': mc} if os.path.exists(mc) else {})}      # the constants the models were fitted with
        with open(os.path.join(d, 'deploy.env'), 'w') as f:
            for k, v in env.items(): f.write(f'export {k}={shlex.quote(v)}\n')
        json.dump({'env': env, 'table': self.table(), 'time_core': self.a.time_core, 'expert': self.a.expert}, open(os.path.join(d, 'deploy.json'), 'w'), indent=1); self.event('model', folder=d, env=env)
        open(os.path.join(d, 'README.txt'), 'w').write(f'expert kind: {self.a.expert}. C++ reads the CART forest (experts.bin; experts.txt with --experts-text); the dual-head expert (dualhead/) is evaluated in Python by logds/AGREE/experiments/commons/evaluate_real.py. source deploy.env to run bench_yaml with these models.\n')

    def _grid_count(self, fg, grid):
        if self.a.dry_run and not os.path.exists(fg): return {'train': 3216, 'val': 1810, 'trainstar': 300}[grid]
        r = subprocess.run([fg, 'count', '--grid', grid], capture_output=True, text=True, env=self._env({})); return int(r.stdout.strip().split()[-1])


def cores(time_core, train_core):
    """The core that times and the core that trains: never the same physical core (as in scripts/run_pipeline.sh), unless the machine has only one."""
    t = int(timing_core.cpu(time_core)); sib = set(timing_core.bench_cores().siblings_of([t])) | {t}
    if train_core not in (None, 'auto'):
        if int(train_core) in sib and len(sib) < (os.cpu_count() or 1): raise SystemExit(f'--train-core {train_core} is the timing core or its SMT sibling ({t} / {sorted(sib)}): choose another cpu')
        return t, int(train_core)
    rest = [c for c in timing_core.bench_cores().online_cpus() if c not in sib]
    return t, (1 if 1 in rest else rest[0] if rest else t)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter); ap.add_argument('--work', required=True); ap.add_argument('--stages', default='a,b,c,d')
    ap.add_argument('--experts-text', action='store_true', help='also write experts.txt (the readable text format) next to experts.bin'); ap.add_argument('--expert', default='cart', choices=['cart', 'dualhead', 'both']); ap.add_argument('--reps', type=int, default=5); ap.add_argument('--seed', type=int, default=7)
    ap.add_argument('--n-rand', type=int, default=300); ap.add_argument('--cap-flops', type=float, default=6.0e8); ap.add_argument('--build-dir', default='/tmp/cfg_avx2'); ap.add_argument('--mkl-root', default='/tmp/pt_env')
    ap.add_argument('--python', default='/tmp/pt_env/bin/python'); ap.add_argument('--time-core', default='auto'); ap.add_argument('--train-core', default='auto'); ap.add_argument('--no-taskset', action='store_true')
    ap.add_argument('--force'); ap.add_argument('--dry-run', action='store_true'); ap.add_argument('--quick', action='store_true'); ap.add_argument('--dh-model', default='torch'); ap.add_argument('--dh-beta', type=float, default=1.0); ap.add_argument('--dh-epochs', type=int, default=60)
    ap.add_argument('--machine', help='a machine file whose llc_cells / plan.l3_bytes replace the measured ones in stage a'); ap.add_argument('--bind', default='native,all:pinned,all:fresh'); ap.add_argument('--stream', type=int, default=1)
    ap.add_argument('--table', help='a route table measured earlier: nothing is timed for it'); ap.add_argument('--table-only', action='store_true'); ap.add_argument('--no-gate', action='store_true'); ap.add_argument('--events')
    ap.add_argument('--n-exp', type=int, default=-1, help='experiment-style queries of the table (-1: all)'); ap.add_argument('--cap-cells', type=float, default=0, help='only queries whose tensors have together at most so many cells (0: no limit)')
    a = ap.parse_args(argv); a.time_core, a.train_core = cores(a.time_core, a.train_core); print(f'timing core {a.time_core}, training core {a.train_core}', flush=True); P = Pipeline(a)
    try:
        for s in a.stages.split(','): getattr(P, 'stage_' + s.strip())()
    except SystemExit as e: P.event('failed', error=str(e)); raise
    print(f'ran {len(P.ran)} step(s), skipped {len(P.skipped)} (checkpointed)'); return P


if __name__ == '__main__': main()
