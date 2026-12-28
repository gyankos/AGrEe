"""compose.py - structural tuple of a kernel whose arithmetic sits in inlined helpers.
The extractor sees a caller loop `for i: Axpy(W+.., G+.., N)` as a loop with scalar loads and a call; the helper's vector loops, array ops and their trip counts are in the helper's own descriptor. compose() inlines them: every helper loop becomes a loop of the caller (parent = the call-site loop, trips = call-site trips x helper trips, arrays renamed to the caller's), and the helper's straight-line code becomes one pseudo-loop run once per call.
The result has the SAME schema as an extractor descriptor, so cost_terms.terms() prices it unchanged.
Table entries (the generated route table, "inline"; probegen/record.py):  kernel -> [{"callee": file::function, "at_loop": <loop id of the call site or null>, "arrays": {callee array: caller array}, "callee_roles": {callee symbol: canonical}}]"""
import copy

from features import canonical


def compose(desc_by_key, roles, table, key):
    d = copy.deepcopy(desc_by_key[key]); inl = table.get('inline', {}).get(key, [])
    for call in inl:
        cal = desc_by_key[call['callee']]; amap = call.get('arrays', {})
        at = next((l for l in d['loops'] if l['id'] == call['at_loop']), None) if call.get('at_loop') is not None else None
        at_t, at_te = (at['trips'], at['trips_exact']) if at else ('1', '1'); depth0 = at['depth'] + 1 if at else 0
        ren = lambda m: {amap.get(a, a): v for a, v in m.items()}
        cr = dict(roles); cr['functions'] = dict(roles['functions']); cr['functions'][f"{cal['file']}::{cal['function']}"] = {**roles['functions'].get(f"{cal['file']}::{cal['function']}", {}), **call.get('callee_roles', {})}
        cexpr = lambda x: canonical(cal, cr, x)['flops'] if x else '1'
        nid = max([l['id'] for l in d['loops']] + [-1]) + 1; idmap = {}
        def add(src, parent, depth, trips, trips_exact, gat, gat_exact):
            nonlocal nid
            l = copy.deepcopy(src); l['id'] = nid; idmap[src.get('id', -1)] = nid; nid += 1
            l['parent'] = parent; l['depth'] = depth; l['trips'] = trips; l['trips_exact'] = trips_exact
            l['array_ops'] = ren(src.get('array_ops') or {}); l['stream_class'] = ren(src.get('stream_class') or {})
            l['gather_by_array'] = {amap.get(a, a): f'({at_t})*({cexpr(v)})' for a, v in (src.get('gather_by_array') or {}).items()}
            l['gather_by_array_exact'] = {amap.get(a, a): f'({at_te})*({cexpr(v)})' for a, v in (src.get('gather_by_array_exact') or {}).items()}
            l['gathers'] = [amap.get(a, a) for a in src.get('gathers') or []]
            d['loops'].append(l); return l
        for cl in cal['loops']:
            p = idmap.get(cl.get('parent'), at['id'] if at else None) if cl.get('parent') is not None else (at['id'] if at else None)
            add(cl, p, depth0 + cl['depth'], f"({at_t})*({cexpr(cl['trips'])})", f"({at_te})*({cexpr(cl['trips_exact'])})", None, None)
        if cal.get('array_ops_outside') or any((cal['fp_outside'].get('classes') or {}).values()):     # straight-line part of the helper: once per call
            tmpl = copy.deepcopy(cal['loops'][0]) if cal['loops'] else {'id': -1}
            tmpl.update(dict(id=-1, classes=cal['fp_outside'].get('classes') or {}, array_ops=cal.get('array_ops_outside') or {}, chains=0, gather_by_array={}, gather_by_array_exact={}, gathers=[], stream_class={}))
            add(tmpl, at['id'] if at else None, depth0, at_t, at_te, None, None)
    return d
