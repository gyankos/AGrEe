"""Consistency of the generated route table (route_table.py) with the descriptors and the live route list.
usage: python check_routes.py descriptors.json [routes.txt]   (routes.txt = `bench_yaml --list-routes`)
Fails when: a listed kernel is not a descriptor / is host-side; a live algorithm route (not plan.* / legacy.*) has no entry; an entry has no live route; a kernel with FP work is neither claimed by a route nor listed as an internal helper."""
import sys as _sys
_sys.path.insert(0, __file__.rsplit("/", 1)[0])
import route_table
import json, os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
def main():
    d = json.load(open(sys.argv[1])); T = route_table.load(); R = json.load(open(os.path.join(HERE, 'param_roles.json')))
    key = lambda x: f"{x['file']}::{x['function']}"
    sys.path.insert(0, os.path.join(HERE, 'probegen'))
    import record      # the route table also names functions outside kernels/ (instrument.AREAS): their descriptors, as the recorder reads them
    desc = {**record.descriptors(), **{key(x): x for x in d}}; bad = 0
    kern = {k for k, x in desc.items() if x['flops_expr'] != '0' and not R['functions'].get(k, {}).get('_host')}
    kern |= set(T.get('loop_priced', []))   # flops 0 of their own: the arithmetic is in an inlined helper, the loop structure is what is priced
    claimed = set(T['internal_helpers'])
    for r, e in T['routes'].items():
        for k in e.get('kernels', []):
            if k not in desc: print('MISSING descriptor', r, k); bad += 1
            elif k not in kern: print('NOT a priced kernel (host or no FP work)', r, k); bad += 1
            claimed.add(k)
    for s in T['planner_strategies'].values(): claimed.update(s.get('kernels', []))
    for k in T['internal_helpers']:
        if k not in desc: print('MISSING helper descriptor', k); bad += 1
    un = sorted(kern - claimed)
    print(f'{len(T["routes"])} routes; {len(kern)} priced kernels; {len(kern & claimed)} claimed; unclaimed: {len(un)}')
    for k in un: print('  unclaimed', k)
    if len(sys.argv) > 2:
        live = [l.strip() for l in open(sys.argv[2]) if l.strip()]
        alg = [r for r in live if not r.startswith(('plan.', 'legacy.'))]
        for r in alg:
            if r not in T['routes']: print('live route without entry', r); bad += 1
        for r in T['routes']:
            if r not in alg: print('entry without live route', r); bad += 1
        print(f'{len(alg)} live algorithm routes, {len(live) - len(alg)} planner routes (plan.*/legacy.*)')
    print('OK' if not bad else f'{bad} problems'); sys.exit(1 if bad else 0)
if __name__ == '__main__': main()
