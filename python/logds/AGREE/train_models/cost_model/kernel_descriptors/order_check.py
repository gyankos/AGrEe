"""Does the fitted simulator rank alternative algorithms as the machine does?  For every set of alternatives on identical inputs (probe_cases.SETS): the order from the measured
repetitions, the order from hw.py, and their comparison pair by pair (cpo.py). The simulated spread comes from repeating the simulation with other warm-up windows of the sample.
--route-sets: also write the measured order of every set of routes timed on the same tensors (routes/sets.csv); hw.py has no per-route prediction, so these have no simulated side.
usage: order_check.py --probe <probe_kernel_cost> --constants <machine constants> --out <folder> [--rules extraction_rules.json] [--reps 5] [--core auto] [--quick] [--route-sets sets.csv]"""
import argparse, csv, json, os, subprocess, sys
HERE = os.path.dirname(os.path.abspath(__file__))
for p in (HERE, os.path.join(HERE, 'machine_sim', 'portable'), os.path.dirname(HERE)): sys.path.insert(0, p)
import converge as C
import cpo
import export_names as xn

WARM = (0.25, 0.5, 0.75)      # the simulated repetitions: the share of the sampled iterations that only warms the machine before the rest is timed (1.0 would leave nothing to time)
ITERS = 4000                # iterations sampled per simulation (on these kernels 2000 and 16000 differ by at most 4 %, and cost 0.6-20 s)


def route_orders(path):
    cases = {}
    for r in csv.DictReader(open(path)):
        if r['status'] == 'ok': cases.setdefault(r['case'], {}).setdefault(r['route'] if r['want'] == 'any' else f"{r['route']}>{r['want']}", []).append(float(r['ms']))
    return {c: cpo.order(v) for c, v in sorted(cases.items()) if len(v) > 1}


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0]); ap.add_argument('--probe', required=True); ap.add_argument('--constants', required=True); ap.add_argument('--out', required=True)
    ap.add_argument('--rules'); ap.add_argument('--reps', type=int, default=5); ap.add_argument('--core', default='auto'); ap.add_argument('--quick', action='store_true'); ap.add_argument('--route-sets')
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True); a.probe = os.path.realpath(a.probe)
    os.environ['BUILD_DIR_ABS'] = os.path.dirname(a.probe)
    vb = C.vector_bytes(a.constants)
    if vb == 32: os.environ['LOGDS_PROBE_NO_AVX512'] = '1'      # before anything counts or times a kernel
    import pair_hw as P, probe_cases, timing_core as tc
    from pinning import pinned
    model = xn.cpu_model(); when = xn.stamp(); out = lambda ext: os.path.join(a.out, xn.name('order_check', model, vb, when, ext))
    dpath = os.path.join(a.out, 'descriptors.json')
    subprocess.run([sys.executable, os.path.join(HERE, 'extract.py'), '--root', P.KERNELS, '--out', dpath], check=True, capture_output=True)
    desc = {f"{d['file']}::{d['function']}": d for d in json.load(open(dpath))}
    rules = (json.load(open(a.rules)).get('rules') if a.rules else None) or {}
    K = {k: v['value'] for k, v in json.load(open(a.constants))['constants'].items() if v['value'] is not None}
    core = tc.cpu(a.core); results = []
    for name, (base, variants, shapes) in probe_cases.SETS.items():
        shapes = shapes[::4] if a.quick else shapes
        measured = {}
        with pinned(a.core):                      # all timings of the set first, nothing else beside them
            for s in shapes: measured[s] = {v: P.measure(a.probe, core, base, [v, *s], a.reps) for v in variants}
        for s in shapes:
            simulated = {}
            for v in variants:
                prog = P.build(desc, base, [v, *s], vb // 4, rules)[0]; prog.state, _ = P.declared_state(prog, K)
                simulated[v] = [C.simulate(prog, C.bm.platform_from_constants(a.constants)[0], {}, 4, vb, ITERS, 1, warm_share=w).ns / 1e6 for w in WARM]
                if min(simulated[v]) <= 0: raise SystemExit(f'hw.py returned no time for {v} {s}: {simulated[v]}')
            m = cpo.order({v: [t / 1e6 for t in x] for v, x in measured[s].items()}); sim = cpo.order(simulated)
            diff = cpo.compare(m, sim)
            results.append(dict(set=name, shape=list(s), measured_ns=measured[s], simulated_ns={v: [t * 1e6 for t in x] for v, x in simulated.items()},
                                measured_order=cpo.show(m), simulated_order=cpo.show(sim), refused=m['refused'], compare=diff))
            print(f"{name} {' '.join(map(str, s))}\n  measured   {cpo.show(m)}\n  simulated  {cpo.show(sim)}\n  " + ', '.join(f'{len(v)} {k}' for k, v in diff.items() if v), flush=True)
    total = {c: sum(len(r['compare'][c]) for r in results) for c in cpo.CATEGORIES}
    pairs = sum(total.values())
    md = ['# Measured against simulated order', '', f'{model}; {vb}-byte vectors; {len(results)} sets of alternatives, {pairs} pairs.', '', '| pairs | verdict |', '|---:|---|']
    md += [f'| {n} | {c} |' for c, n in total.items()]
    md += ['', '## Per set', '']
    for r in results:
        md += [f"### {r['set']} {' '.join(map(str, r['shape']))}", '', f"- measured: {r['measured_order']}", f"- simulated: {r['simulated_order']}"]
        md += [f"- {c}: " + '; '.join(f'{x} / {y} (measured {p}, simulated {q})' for x, y, p, q in r['compare'][c]) for c in (cpo.REVERSED, cpo.CLAIMS, cpo.EXPLORE, cpo.WEAK) if r['compare'][c]] + ['']
    routes = route_orders(a.route_sets) if a.route_sets else {}
    if routes:
        md += ['## Routes on identical tensors: measured order only (hw.py has no per-route prediction)', '']
        md += [f"- **{c}**: {cpo.show(o)}" for c, o in routes.items()]
    open(out('md'), 'w').write('\n'.join(md) + '\n')
    json.dump(dict(schema='agree.order_check/1', machine=model, vector_bytes=vb, totals=total, sets=results, routes={c: dict(order=cpo.show(o), classes=o['classes']) for c, o in routes.items()}), open(out('json'), 'w'), indent=1)
    print('\n' + '\n'.join(f'{n:5d}  {c}' for c, n in total.items()) + f"\nwritten: {out('md')} and .json", flush=True)


if __name__ == '__main__': main()
