"""Call-closure of the route table over the census: which traits are reachable from each registered route (by callee NAME among parsed functions;
same-name functions in different files are all followed, so reach is an over-approximation; library/std calls are leaves). Prints per trait: routes, functions."""
import sys as _sys
_sys.path.insert(0, __file__.rsplit("/", 1)[0])
import route_table
import json, collections, os
HERE = os.path.dirname(os.path.abspath(__file__))
c = json.load(open(os.path.join(HERE, 'results/census_v1.json'))); T = route_table.load()
byname = collections.defaultdict(list)
for o in c: byname[o['key'].split('::')[-1]].append(o)
bykey = {o['key']: o for o in c}
def reach(start):
    seen = set(); st = [start]
    while st:
        k = st.pop()
        if k in seen or k not in bykey: continue
        seen.add(k)
        for cal in bykey[k]['calls']:
            for o in byname.get(cal, []):
                # same file or same kernel dir only (names like `run`, `Row` repeat across kernels)
                if o['group'] == 'kernels' and (os.path.dirname(o['file']) == os.path.dirname(bykey[k]['file']) or o['file'].endswith(('kernel_support.cpp', 'csf_kernels.cpp', 'csf_simd.cpp', 'sparse_coo_kernels.cpp'))): st.append(o['key'])
    return seen
rows = collections.defaultdict(lambda: [set(), set(), 0]); rfn = {}
for r, v in T['routes'].items():
    ks = set()
    for l in ('kernels', 'host', 'internal_helpers'):
        for k in v.get(l, []): ks |= reach(k.split('/')[-1])
    rfn[r] = ks
    for k in ks:
        for t, (n, h) in bykey[k]['traits'].items():
            if h or t in ('TLS_WORKSPACE', 'SWITCH_DISPATCH', 'ALLOC_UNINIT', 'ALLOC_ZEROED', 'OPAQUE_LIB'): rows[t][0].add(r); rows[t][1].add(k); rows[t][2] += h
print('routes', len(T['routes']), ' functions reached (union)', len(set().union(*rfn.values())), ' of kernels group', sum(o['group'] == 'kernels' for o in c))
print('| trait | routes reaching | functions reached | hot sites |\n|---|---|---|---|')
for t, v in sorted(rows.items(), key=lambda kv: -len(kv[1][0])): print('| %s | %d | %d | %d |' % (t, len(v[0]), len(v[1]), v[2]))
un = [o['key'] for o in c if o['group'] == 'kernels' and o['key'] not in set().union(*rfn.values()) and o['loops']]
print('\nkernels-group functions with loops NOT reached from any route (%d): %s' % (len(un), un[:40]))
json.dump({r: sorted(v) for r, v in rfn.items()}, open(os.path.join(HERE, 'results/route_reach_v1.json'), 'w'))
