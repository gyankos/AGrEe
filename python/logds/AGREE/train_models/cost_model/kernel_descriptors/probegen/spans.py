"""Per-array access patterns from the source (tree-sitter) and the array footprints / random-start fractions derived from them.
  pattern(P) = dict(kind, idx, scale, run, offset, elem)
     kind 'ptr_ind' : P + idx[e]*scale (+ loop-var run)   a row / run start taken from an index array      span = (max(idx)*scale + run) * elem
          'sub_ind' : P[idx[e]]                           an element gather                              span = (max(idx) + 1) * elem
          'direct'  : P[e (+ k)]                          unit walk of a loop                            span = (trips + k) * elem
  The size symbols (scale, run, trips) are canonical roles (features.canonical): the footprint is computed from the case's shapes, never fed by hand.
  The index array's runtime range and the share of random run starts come from IndexSketch (a data property, measured on the index array)."""
import os, re, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import extract as X
from features import canonical

ELEM = {'float': 4, 'double': 8, 'uint32_t': 4, 'int32_t': 4, 'uint64_t': 8, 'int64_t': 8, 'size_t': 8, 'int': 4}
CAST = re.compile(r'static_cast<[^<>]*>|std::')


def elem_bytes(ptype): return ELEM.get(CAST.sub('', ptype).replace('const', '').replace('*', '').strip(), 8)


def flatten(F, n, depth=0):
    """additive terms of an address expression, aliases (x = G + grow[e]*N + n) expanded"""
    n = X.strip(n)
    if n is None or depth > 6: return []
    if n.type == 'binary_expression' and X.op_of(n) == '+': return flatten(F, n.child_by_field_name('left'), depth) + flatten(F, n.child_by_field_name('right'), depth)
    if n.type == 'identifier' and X.txt(n) in F.defs:
        d = F.defs[X.txt(n)]; return flatten(F, d, depth + 1) or [n]
    if n.type == 'call_expression' and X.short(X.callee(n)) in X.CASTS and n.child_by_field_name('arguments').named_children: return flatten(F, n.child_by_field_name('arguments').named_children[0], depth)
    if n.type == 'cast_expression': return flatten(F, n.child_by_field_name('value'), depth)
    return [n]


def index_term(F, t, params):
    """term -> (index array, scale text) when it is idx[...] or idx[...]*scale / scale*idx[...]; else None"""
    t = X.strip(t)
    def sub(n):
        n = X.strip(n)
        while n is not None and (n.type == 'cast_expression' or (n.type == 'call_expression' and X.short(X.callee(n)) in X.CASTS)):
            n = X.strip(n.child_by_field_name('value') if n.type == 'cast_expression' else (n.child_by_field_name('arguments').named_children or [None])[0])
        if n is not None and n.type == 'subscript_expression':
            b = F.base_and_offset(n.child_by_field_name('argument')); return b if b in params else None
    if t.type == 'binary_expression' and X.op_of(t) == '*':
        l, r = t.child_by_field_name('left'), t.child_by_field_name('right')
        for a, b in ((l, r), (r, l)):
            i = sub(a)
            if i: return i, CAST.sub('', X.norm(X.txt(b)))
    i = sub(t)
    return (i, '1') if i else None


def idents(F, text, seen=None):
    """identifiers of an expression text, aliases (e1 = optr[j + 1]) expanded transitively"""
    seen = set() if seen is None else seen
    for w in re.findall(r'[A-Za-z_]\w*', text):
        if w in seen: continue
        seen.add(w)
        if w in F.defs: idents(F, X.txt(F.defs[w]), seen)
    return seen


def distinct_trips(F, desc, var):
    """iterations that move `var`'s index: its own loop times the ancestors its bounds depend on (not loops that only re-walk the same elements, e.g. the column-block loop around a row walk)"""
    byid = {l['id']: l for l in desc['loops']}; own = next((l for l in desc['loops'] if l['var'] == var), None)
    if own is None: return None
    dep = idents(F, f"{own['bound']} {own['init']}"); out = [X.trip_expr(own)]; a = own['parent']
    while a is not None:
        L = byid[a]
        if L['var'] and L['var'] in dep: out.append(X.trip_expr(L))
        a = L['parent']
    return '*'.join(f'({t})' for t in out)


def patterns(fn_node, desc):
    F = X.Func(fn_node); ptr = {p['name']: p for p in desc['params'] if p['pointer']}; var_bound = {l['var']: l['bound'] for l in desc['loops'] if l['var']}
    found = {}
    def note(p, pat):
        rank = {'ptr_ind': 3, 'sub_ind': 2, 'direct': 1}
        if p not in found or rank[pat['kind']] > rank[found[p]['kind']]: found[p] = pat
        elif pat['kind'] == found[p]['kind'] == 'direct': found[p]['offset'] = max(found[p]['offset'], pat['offset'])      # optr[j] and optr[j + 1]: the footprint is nrows + 1 elements
        else:                                                       # same kind: keep the widest run
            cur = found[p]
            if pat['kind'] == cur['kind'] == 'ptr_ind' and pat['run'] != '1' and cur['run'] == '1': found[p] = pat
    for n in X.walk(F.body):
        if n.type == 'subscript_expression':
            parent = n.parent
            if parent is not None and parent.type == 'subscript_expression' and X.strip(parent.child_by_field_name('argument')) == n: continue
            base = F.base_and_offset(n.child_by_field_name('argument'))
            if base not in ptr: continue
            ix = X.norm(X.txt(X.subscript_index(n))); it = index_term(F, X.subscript_index(n), ptr)
            if it: note(base, dict(kind='sub_ind', idx=it[0], scale='1', run='1', offset=0, elem=elem_bytes(ptr[base]['type'])))
            else:
                m = re.fullmatch(r'(\w+)(?:\+(\d+))?', ix)
                note(base, dict(kind='direct', var=m.group(1) if m else ix, trips=distinct_trips(F, desc, m.group(1) if m else ix), offset=int(m.group(2) or 0) if m else 0, idx=None, scale='1', run='1', elem=elem_bytes(ptr[base]['type'])))
        elif n.type == 'binary_expression' and X.op_of(n) == '+' and not (n.parent is not None and n.parent.type == 'binary_expression' and X.op_of(n.parent) == '+') or n.type == 'init_declarator':
            node = n.child_by_field_name('value') if n.type == 'init_declarator' else n
            if node is None: continue
            terms = flatten(F, node)
            base = next((X.txt(X.strip(t)) for t in terms if X.strip(t).type == 'identifier' and X.txt(X.strip(t)) in ptr), None)   # the base is a plain pointer: a subscript term is an index term, never the base
            if base is None: continue
            idx = None; run = '1'
            for t in terms:
                it = index_term(F, t, ptr)
                if it: idx = it
                elif X.strip(t).type == 'identifier' and X.txt(X.strip(t)) in var_bound: run = var_bound[X.txt(X.strip(t))]
            if run == '1' and idx and idx[1] != '1': run = idx[1]      # no loop-variable run: one row (the index moves in row units)
            if idx: note(base, dict(kind='ptr_ind', idx=idx[0], scale=idx[1], run=run, offset=0, elem=elem_bytes(ptr[base]['type'])))
    return found


class IndexSketch:
    """Locality sketch of an index array, measured once (at load): range and up to MAXP consecutive pairs sampled evenly (no allocation beyond the sample). The share of RANDOM run starts depends on how
    far an index moves in BYTES, so it is evaluated against the consumer's row stride and run length: a start is sequential when it begins within WINDOW bytes after the end of the previous run
    (forward, prefetchable), random otherwise (backward or far). This is the corrected form of the proposed sketch: min/max from indices[0], jumps scaled by the row stride, continuation of the previous run is not a jump."""
    MAXP = 2048; WINDOW = 64            # one cache line: the next-line unit (same threshold as the proposed sketch); 64..1024 B give the same scores on the 76 cases, 0 and 4096 do not (see results/probegen_derived_v1.txt)

    def __init__(self, idx):
        n = len(idx); self.n = n; self.min = int(idx.min()) if n else 0; self.max = int(idx.max()) if n else 0
        step = max(1, (n - 1) // self.MAXP) if n > 1 else 1; i = range(0, max(0, n - 1), step)
        self.a = [int(idx[k]) for k in i]; self.b = [int(idx[k + 1]) for k in i]

    def frac(self, scale_bytes, run_bytes, window=None):
        w = self.WINDOW if window is None else window
        if not self.a: return 0.0
        rnd = sum(0 if 0 <= (b - a) * scale_bytes - run_bytes < w else 1 for a, b in zip(self.a, self.b)); return rnd / len(self.a)


def footprint(desc, roles, pats, env, stats, window=None):
    """-> ({array: bytes}, {array: random-start fraction}); env: canonical size symbols of the case; stats: {index array name: IndexSketch}"""
    from probegen.forward import evaluate
    ev = lambda t: float(evaluate(canonical(desc, roles, t)['flops'], env))
    lv = {l['var']: l for l in desc['loops'] if l['var']}; ab, fr = {}, {}
    for p, pt in pats.items():
        e = pt['elem']
        if pt['kind'] == 'direct':
            trips = ev(pt['trips']) if pt.get('trips') else 0.0; ab[p] = (trips + pt['offset']) * e; fr[p] = 0.0
        else:
            s = stats[pt['idx']]; scale = ev(pt['scale']) if pt['scale'] != '1' else 1.0; run = ev(pt['run']) if pt['run'] != '1' else 1.0
            ab[p] = (s.max * scale + run) * e if pt['kind'] == 'ptr_ind' else (s.max + 1) * e
            fr[p] = s.frac(scale * e, run * e, window)
    return ab, fr
