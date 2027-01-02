#!/usr/bin/env python3
"""The same analysis of every 'mise run hw' output: one results folder (or its .tar.gz) in, a report and two tables out. ONE machine at a time:
nothing is read from any other run, so constants and formulas of different computers never meet. Nothing is timed again; the simulator is replayed to test causes (the ledger of machine_sim/hypotheses.py, reused when the run adapted).

    mise run postmortem hw_results/hw_..._20261228-085205[.tar.gz]        (no argument: the newest folder under HW_OUT)

writes <folder>/postmortem/{postmortem.md, cases.csv, kernels.csv} and, when the run has no ledger, hypotheses_<machine>.json. A stage that did not run or did not finish is reported as such and its section is left short."""
import argparse, csv, glob, itertools, json, os, re, statistics, sys, tarfile, tempfile
from pathlib import Path
import numpy as np

TERMS = ('ops', 'mem', 'branch', 'fault')            # the per-iteration components the pricer records for every loop


def load(folder, pattern):
    """the newest file matching `pattern` in the folder, parsed; None when there is none or it was cut short"""
    for p in sorted(glob.glob(str(folder / pattern)), reverse=True):
        try: return json.load(open(p))
        except (OSError, ValueError): continue
    return None


def md(rows, head):
    if not rows: return '_nothing recorded_\n'
    cell = lambda v: str(v).replace('|', '\\|')
    return ''.join('| ' + ' | '.join(map(cell, r)) + ' |\n' for r in [head, ['---'] * len(head), *rows])


def nnls(X, y):
    """least squares with coefficients >= 0, by trying every subset of the few terms"""
    best = (float(np.sum(y ** 2)), np.zeros(X.shape[1]))
    for k in range(1, X.shape[1] + 1):
        for s in itertools.combinations(range(X.shape[1]), k):
            b = np.linalg.lstsq(X[:, s], y, rcond=None)[0]
            if (b < 0).any(): continue
            r = float(np.sum((X[:, s] @ b - y) ** 2))
            if r < best[0]: full = np.zeros(X.shape[1]); full[list(s)] = b; best = (r, full)
    return best[1]


def leave_one_out(F, T):
    """relative-error fit of T ~ F (one column per term), each case predicted by a fit that did not see it"""
    out = np.empty(len(T))
    for i in range(len(T)):
        keep = np.arange(len(T)) != i; X = F[keep] / T[keep, None]; s = np.linalg.norm(X, axis=0); s[s == 0] = 1
        out[i] = F[i] @ (nnls(X / s, np.ones(keep.sum())) / s)
    return out


def rel(p, t): return abs(p / t - 1)
def median(xs): return statistics.median(xs) if xs else float('nan')
def pct(x): return '-' if x != x else f'{100 * x:.0f}%'
def off2(p, t): return p <= 0 or max(p / t, t / p) > 2


def run_section(folder):
    out = ['## Run\n\n']
    env = folder / 'environment.txt'
    if env.exists(): out.append('```\n' + env.read_text().strip() + '\n```\n\n')
    status = {}
    if (folder / 'status.txt').exists():
        for line in (folder / 'status.txt').read_text().splitlines():      # appended on every partial re-run: the last line of a stage wins
            stage, _, what = line.partition(': '); status[stage] = what
    rows = []
    for stage, what in status.items():
        why = ''
        log = folder / f'{stage}.stdout.log'
        if 'FAILED' in what and log.exists():
            lines = [l.strip() for l in log.read_text(errors='replace').splitlines()]
            for cause in (r'Fatal|No space left|shielding not active', r'\b\w*(Error|Exception)\b:', r'FAILED|Killed'):      # the most telling kind of line that is there
                hits = [l for l in lines if re.search(cause, l)]
                if hits: why = hits[-1][:220]; break
            why = why or 'see the log'
        rows.append([stage, what, why])
    out.append(md(rows, ['stage', 'status', 'last error']))
    return ''.join(out), status


def constants_section(folder):
    doc = load(folder, 'machine_constants_*.json')
    if not doc: return '## Machine\n\n_no constants_\n', {}
    c = {k: v.get('value') for k, v in doc['constants'].items()}
    names = ['clock_ghz', 'vector_bytes', 'l1_ns', 'l2_ns', 'llc_ns', 'dram_ns', 'dram_bandwidth_gbps', 'load_ports_per_cycle', 'fma_tp_ns', 'fma_lat_ns',
             'gather_l1_ns', 'gather_l2_ns', 'gather_llc_ns', 'gather_dram_ns']
    out = '## Machine (probed)\n\n' + md([[n, f'{c[n]:.4g}'] for n in names if isinstance(c.get(n), (int, float))], ['constant', 'value'])
    if not any(n.startswith('gather_') for n in c): out += '\nNo gather figures: this run predates the gather probe.\n'
    log = folder / 'calibrate.stdout.log'
    warns = sorted({l.strip() for l in log.read_text(errors='replace').splitlines() if 'WARNING' in l}) if log.exists() else []
    if warns: out += '\n' + ''.join(f'- {w}\n' for w in warns)
    return out, c


def validate_section(folder, nxt):
    doc = load(folder, 'validation_report_*.json')
    if not doc: return '## Simulator against microbenchmarks\n\n_not run_\n'
    fam = {}
    for r in doc['rows']: fam.setdefault(r['family'], []).append(abs(r['err']))
    rows = sorted(([f, len(e), pct(median(e)), pct(max(e))] for f, e in fam.items()), key=lambda r: -median(fam[r[0]]))
    for f, e in fam.items():
        if median(e) > 0.2: nxt.append(f'simulator: microbenchmark family "{f}" is off by {pct(median(e))} (median): a mechanism of the machine model, not of a kernel')
    return '## Simulator against microbenchmarks\n\n' + md(rows, ['family', 'cases', 'median error', 'worst'])


def pair_section(folder, c, out_dir, nxt):
    doc = load(folder, 'pairing_*.json')
    if not doc: return '## Kernels\n\n_the pairing stage did not finish_\n'
    llc = None
    geo = load(folder, 'cachecheck/cache_check_*.json')
    if geo: llc = geo['geometry']['llc'][0]
    cases = []
    for r in doc['cases']:
        T, reps = r.get('measured_ns'), r.get('measured_reps_ns') or []
        if not T or not r.get('hw_ns'): continue
        bytes_ = sum((r.get('array_bytes') or {}).values())
        terms = {t: sum(l['trips'] * l['pricer_components_ns'].get(t, 0.0) for l in r.get('loops', []) if l.get('pricer_components_ns')) for t in TERMS}
        cases.append(dict(kernel=r['kernel'], args=' '.join(map(str, r['args'])), measured_ns=T, hw_ns=r['hw_ns'], pricer_ns=r.get('pricer_ns') or float('nan'), array_bytes=bytes_,
                          beyond_llc=int(bool(llc) and bytes_ > llc), spread=(max(reps) - min(reps)) / T if reps else 0.0, **{f'{t}_ns': terms[t] for t in TERMS}))
    kernels = []
    for k in sorted({x['kernel'] for x in cases}):
        xs = [x for x in cases if x['kernel'] == k]; T = np.array([x['measured_ns'] for x in xs])
        F = np.array([[x[f'{t}_ns'] for t in TERMS] for x in xs])
        forms = {}
        if len(xs) > len(TERMS) + 2 and F.any():
            forms['sum of terms'] = leave_one_out(F, T)
            forms['roofline max(ops, mem) + rest'] = leave_one_out(np.column_stack([np.maximum(F[:, 0], F[:, 1]), F[:, 2], F[:, 3]]), T)
        best = min(forms, key=lambda f: median([rel(p, t) for p, t in zip(forms[f], T)])) if forms else None
        coef = ''
        if best:
            X = F if best == 'sum of terms' else np.column_stack([np.maximum(F[:, 0], F[:, 1]), F[:, 2], F[:, 3]])
            A = X / T[:, None]; s = np.linalg.norm(A, axis=0); s[s == 0] = 1; b = nnls(A / s, np.ones(len(T))) / s
            coef = ', '.join(f'{n}={v:.2f}' for n, v in zip(TERMS if best == 'sum of terms' else ('max(ops,mem)', 'branch', 'fault'), b) if v > 0)
        for x, p in zip(xs, forms[best] if best else [float('nan')] * len(xs)): x['formula_ns'] = float(p)
        inc = [rel(x['hw_ns'], x['measured_ns']) for x in xs if not x['beyond_llc']]; out_ = [rel(x['hw_ns'], x['measured_ns']) for x in xs if x['beyond_llc']]
        ops, mem = sum(x['ops_ns'] for x in xs), sum(x['mem_ns'] for x in xs)
        kernels.append(dict(kernel=k, cases=len(xs), hw_err=median([rel(x['hw_ns'], x['measured_ns']) for x in xs]), hw_over_measured=median([x['hw_ns'] / x['measured_ns'] for x in xs]),
                            hw_over_2x=sum(off2(x['hw_ns'], x['measured_ns']) for x in xs), pricer_err=median([rel(x['pricer_ns'], x['measured_ns']) for x in xs]),
                            err_in_cache=median(inc), err_beyond_llc=median(out_), bound='memory' if mem > ops else 'compute',
                            formula=best or '-', formula_err=median([rel(x['formula_ns'], x['measured_ns']) for x in xs]) if best else float('nan'), coefficients=coef,
                            timing_spread=median([x['spread'] for x in xs])))
    for name, table in (('cases.csv', cases), ('kernels.csv', kernels)):
        if table:
            with open(out_dir / name, 'w', newline='') as f: w = csv.DictWriter(f, list(table[0])); w.writeheader(); w.writerows(table)
    allerr = [rel(x['hw_ns'], x['measured_ns']) for x in cases]
    withf = [x for x in cases if x['formula_ns'] == x['formula_ns']]
    text = [f'## Kernels ({len(cases)} cases timed)\n\nhw.py: median error {pct(median(allerr))}, {sum(off2(x["hw_ns"], x["measured_ns"]) for x in cases)} cases off by more than 2x. '
            f'Per-kernel formulas of this machine (held-out): {pct(median([rel(x["formula_ns"], x["measured_ns"]) for x in withf]))}, {sum(off2(x["formula_ns"], x["measured_ns"]) for x in withf)} off by more than 2x. '
            f'Median timing spread between repetitions: {pct(median([x["spread"] for x in cases]))}.\n\n']
    ks = sorted(kernels, key=lambda k: -k['hw_err'])
    text.append(md([[k['kernel'], k['cases'], pct(k['hw_err']), f"{k['hw_over_measured']:.2f}x", k['hw_over_2x'], pct(k['err_in_cache']), pct(k['err_beyond_llc']), pct(k['pricer_err'])] for k in ks],
                   ['kernel', 'cases', 'hw.py error', 'predicted/measured', 'over 2x', 'error, arrays in LLC', 'error, beyond LLC', 'pricer error']))
    text.append('\n### Formula of each kernel\n\nTerms are the pricer\'s per-loop components (ops, mem, branch, fault). Coefficients are >= 0 and fitted on relative error; a coefficient near 1 means the term is '
                'right as it stands, a missing term carries no weight in this kernel. The form with the lower held-out error is shown (chosen on that same error, so slightly optimistic). '
                '"bound" is the pricer\'s view of which of ops and mem is larger.\n\n')
    text.append(md([[k['kernel'], k['bound'], k['formula'], k['coefficients'], pct(k['formula_err']), pct(k['hw_err'])] for k in ks], ['kernel', 'bound', 'form', 'coefficients', 'formula error', 'hw.py error']))
    worst = sorted(cases, key=lambda x: -abs(np.log(x['hw_ns'] / x['measured_ns'])))[:10]
    text.append('\n### Ten worst cases of hw.py\n\n' + md([[x['kernel'], x['args'], f"{x['measured_ns']:.0f}", f"{x['hw_ns']:.0f}", f"{x['hw_ns'] / x['measured_ns']:.2f}x",
                                                          f"{x['array_bytes'] / 1e6:.1f}"] for x in worst], ['kernel', 'arguments', 'measured ns', 'hw.py ns', 'ratio', 'arrays MB']))
    gathering = [x for x in cases if x['kernel'] == 'dot_cells']      # the one kernel made of gathers: 2 * nnz * n of them
    if gathering and c.get('gather_l1_ns'):
        rows = []
        for x in gathering:
            a = x['args'].split(); elements = 2 * int(a[0]) * int(a[1])
            if len(a) < 4 or a[3] == '0': rows.append([x['args'], f"{x['measured_ns'] / elements:.3f}", f"{x['array_bytes'] / 1e6:.2f}"])
        text.append('\n### Gather cost against the gathering kernel (dot_cells)\n\n' + md(rows, ['arguments', 'measured ns per gathered element', 'arrays MB']) +
                    '\nProbed, ns per element: ' + ', '.join(f"{l} {c[f'gather_{l}_ns']:.3f}" for l in ('l1', 'l2', 'llc', 'dram') if c.get(f'gather_{l}_ns')) + '\n')
    for k in ks:
        if k['hw_err'] > 0.3:
            where = 'beyond the last-level cache' if k['err_beyond_llc'] == k['err_beyond_llc'] and not k['err_in_cache'] > k['err_beyond_llc'] else 'with the arrays in cache'
            nxt.append(f"kernel {k['kernel']}: hw.py off by {pct(k['hw_err'])}, mostly {where}; formula error {pct(k['formula_err'])}")
    return ''.join(text)


def adapt_section(folder):
    doc = load(folder, 'adapt/converge_*.json')
    if not doc: return '## Adaptation of the simulator\n\n_not run_\n'
    g = doc.get('microbenchmark_guard') or []
    out = f"## Adaptation of the simulator (tracer: {doc.get('tracer')})\n\nConstants moved: {', '.join(doc.get('moved') or []) or 'none'}. Structure changed: {', '.join(doc.get('structure') or []) or 'none'}. "
    if len(g) == 2: out += f'Microbenchmark error probed -> moved: {pct(g[0])} -> {pct(g[1])}. '
    out += f"Lowering rules in use: {', '.join(k for k, v in (doc.get('rules') or {}).items() if v) or 'none'}.\n"
    if doc.get('unexplained'): out += '\nLeft unexplained (median error above 30%):\n\n' + md([[k, pct(v)] for k, v in doc['unexplained'].items()], ['kernel', 'median error'])
    return out


def cache_section(folder, nxt):
    doc = load(folder, 'cachecheck/cache_check_*.json')
    if not doc: return '## Cache model against drcachesim\n\n_not run_\n'
    rows = []
    pol = doc.get('tlb_policy') or {}
    unlike = bool(pol.get('drcachesim')) and pol['drcachesim'] != pol.get('hw')      # DynamoRIO 11.3 has only LFU TLBs
    for level in ('L1D', 'L2', 'LLC', 'DTLB1', 'DTLB2'):
        pairs = [(r['hw'][level], r['drcachesim'][level]) for r in doc['rows'] if max(r['hw'][level], r['drcachesim'][level]) >= 64]
        if not pairs: rows.append([level, 0, '-', '-', '-']); continue
        d = [abs(a - b) / max(a, b) for a, b in pairs]
        rows.append([level, len(pairs), sum(a for a, _ in pairs), sum(b for _, b in pairs), pct(median(d))])
        if median(d) > 0.2 and not (unlike and level.startswith('DTLB')): nxt.append(f'cache model: {level} misses differ from drcachesim by {pct(median(d))} (median)')
    note = f"\n\nDTLB rows are not like for like: drcachesim replaced {pol['drcachesim']}, hw.py {pol['hw']}." if unlike else ''
    return '## Cache model against drcachesim (both are simulators)\n\n' + md(rows, ['level', 'cases', 'hw.py misses', 'drcachesim misses', 'median difference']) + note


def converge_section(folder):
    doc = load(folder, 'converge/tracer_comparison_*.json')
    logs = glob.glob(str(folder / 'converge' / '*'))
    ran = sorted(os.path.basename(d) for d in logs if os.path.isdir(d))
    untraced = sorted({l.strip() for f in glob.glob(str(folder / 'converge/*/*.log')) for l in open(f, errors='replace') if l.startswith('NOT TRACED')})
    out = '## Tracers compared\n\n'
    if not doc: return out + ('_no comparison was written_; arms started: ' + ', '.join(ran) + '\n' if ran else '_not run_\n')
    arms = doc['arms']; names = sorted({m for a in arms.values() for m in a})
    fmt = lambda v: '-' if v is None or (isinstance(v, float) and v != v) else f'{v:.3f}' if isinstance(v, float) else v
    out += md([[m, *[fmt(arms[a].get(m)) for a in arms]] for m in names], ['', *arms])
    missing = [a for a in ran if a not in arms]
    if missing: out += f"\nStarted but left out: {', '.join(missing)}.\n"
    if untraced: out += '\n' + ''.join(f'- {u}\n' for u in untraced)
    return out


def routes_section(folder, nxt):
    doc = load(folder, 'routes/route_kernels.json')
    if not doc: return '## Registered routes\n\n_not recorded_\n'
    routes = doc['routes']; with_k = [r for r, v in routes.items() if v['kernels']]
    timed = folder / 'routes' / 'timed.csv'
    out = f"## Registered routes\n\n{len(routes)} routes, {len(with_k)} run at least one recorded kernel, {len({k for v in routes.values() for k in v['kernels']})} distinct kernels. "
    out += f'Timed cases: {sum(1 for _ in open(timed)) - 1}.\n' if timed.exists() else 'The routes were recorded but not timed.\n'
    if not timed.exists(): nxt.append('routes: no timings, so no route has a measured cost from this run')
    return out


def order_section(folder, nxt):
    found = sorted((folder / 'order').glob('order_check_*.json'), key=lambda p: p.stat().st_mtime)
    if not found: return '## Measured against simulated order\n\n_not run_\n'
    doc = json.loads(found[-1].read_text()); total = doc['totals']; by = doc.get('totals_by_kind') or {}
    lost = [f"{f['set']}: {f['error']}" for f in doc.get('not_simulated', [])]; never = doc.get('algorithms_never_compared') or []
    if lost: nxt.append(f'order: {len(lost)} sets not simulated ({found[-1].stem}.md)')
    if never: nxt.append(f"order: measured but never compared with a simulation: {', '.join(never)}")
    for what in ('reversed: revise the model', 'only simulated orders them: revise the model', 'only measured orders them: explore new configurations'):
        if total.get(what): nxt.append(f'order: {total[what]} pairs, {what} ({found[-1].stem}.md)')
    table = '| pairs | kernel sets | route sets | verdict |\n|---:|---:|---:|---|\n' + ''.join(f"| {n} | {by.get('kernels', {}).get(c, '')} | {by.get('routes', {}).get(c, '')} | {c} |\n" for c, n in total.items())
    return '## Measured against simulated order\n\n' + table + ''.join(f'\nNot simulated: {x}' for x in lost) + (f"\nNever compared: {', '.join(never)}\n" if never else '')


def report(folder, replay=True, jobs=None):
    out_dir = folder / 'postmortem'; out_dir.mkdir(exist_ok=True)
    nxt = []
    head, status = run_section(folder)
    machine, c = constants_section(folder)
    parts = [head, machine, validate_section(folder, nxt), pair_section(folder, c, out_dir, nxt), adapt_section(folder), cache_section(folder, nxt), converge_section(folder), routes_section(folder, nxt), order_section(folder, nxt)]
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from hw_hypotheses import coverage_section, hypotheses_section
    parts.append(hypotheses_section(folder, out_dir, md, nxt, jobs, replay))
    parts.append(coverage_section(folder, md, nxt))
    for stage, what in status.items():
        if 'FAILED' in what: nxt.insert(0, f'stage {stage} failed: fix and run it again')
    parts.append('## What to look at next (by fixed rules, not judgement)\n\n' + (''.join(f'- {n}\n' for n in nxt) or '_nothing crossed a threshold_\n'))
    path = out_dir / 'postmortem.md'
    path.write_text(f'# Post-mortem of {folder.name}\n\n' + '\n'.join(parts))
    return path


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('results', nargs='?', help='a results folder or its .tar.gz; default: the newest folder under $HW_OUT (or ./hw_results)')
    ap.add_argument('--out', help='with an archive: the folder to unpack into (default: next to the archive)')
    ap.add_argument('--no-replay', action='store_true', help='skip testing causes by replaying the simulator (minutes, all cores)')
    ap.add_argument('--jobs', type=int, help='processes for the replay (default: all cores)')
    a = ap.parse_args(argv)
    if not a.results:
        base = Path(os.environ.get('HW_OUT') or Path(__file__).resolve().parents[1] / 'hw_results')
        found = sorted((p for p in base.glob('hw_*') if p.is_dir()), key=lambda p: p.stat().st_mtime)
        if not found: sys.exit(f'no results folder under {base}')
        folder = found[-1]
    elif a.results.endswith(('.tar.gz', '.tgz')):
        where = Path(a.out or Path(a.results).resolve().parent); where.mkdir(parents=True, exist_ok=True)
        with tarfile.open(a.results) as t:
            tops = sorted({m.name.split('/')[0] for m in t.getmembers()})
            if len(tops) != 1 or not tops[0].startswith('hw_'): sys.exit(f'not a results archive (top folders: {tops[:4]})')
            folder = where / tops[0]
            if not folder.exists(): t.extractall(where, filter='data')
    else: folder = Path(a.results)
    if not folder.is_dir(): sys.exit(f'no such folder: {folder}')
    print(f'post-mortem: {report(folder, not a.no_replay, a.jobs)}')


if __name__ == '__main__':
    main()
