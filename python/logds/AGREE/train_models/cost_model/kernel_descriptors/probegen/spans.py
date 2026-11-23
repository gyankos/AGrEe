"""Per-array access patterns from the source (tree-sitter) and the array footprints / random-start fractions derived from them.
  pattern(P) = dict(kind, idx, scale, run, offset, elem)
     kind 'ptr_ind' : P + idx[e]*scale (+ loop-var run)   a row / run start taken from an index array      span = (max(idx)*scale + run) * elem
          'sub_ind' : P[idx[e]]                           an element gather                              span = (max(idx) + 1) * elem
          'direct'  : P[e (+ k)]                          unit walk of a loop                            span = (trips + k) * elem
  The size symbols (scale, run, trips) are canonical roles (features.canonical): the footprint is computed from the case's shapes, never fed by hand.
  The index array's runtime range and the share of random run starts come from IndexSketch (a data property, measured on the index array by the C++ sketch)."""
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
    dep = idents(F, f"{own['bound']} {own['init']}"); a = own['parent']
    st = own['step'] or '1'; stepped = st not in ('1', '?') and not own.get('carry')
    out = [(own['bound'] if own['init'] in ('0', '') else f"({own['bound']})-({own['init']})") if stepped else X.trip_expr(own)]   # a step-s loop touches every element of each chunk [e, e+s)
    while a is not None:
        L = byid[a]
        if L['var'] and L['var'] in dep: out.append(X.trip_expr(L))
        a = L['parent']
    return '*'.join(f'({t})' for t in out)


def loopvar_term(F, t, var_bound):
    """term -> (loop variable, scale text) for `var * scale` / `scale * var` (a strided walk of a loop variable), (var, '1') for a bare loop variable; else None"""
    t = X.strip(t)
    if t.type == 'identifier' and X.txt(t) in var_bound: return X.txt(t), '1'
    if t.type == 'binary_expression' and X.op_of(t) == '*':
        l, r = X.strip(t.child_by_field_name('left')), X.strip(t.child_by_field_name('right'))
        for a, b in ((l, r), (r, l)):
            if a.type == 'identifier' and X.txt(a) in var_bound and X.txt(a) not in F.defs: return X.txt(a), CAST.sub('', X.norm(X.txt(b)))
    return None


def loopvars(F, t, var_bound):
    """[(loop variable, coefficient text)] of one additive term: the single `var * scale` form, or the linear expansion of a product of sums ((s*B + b)*ny = s*(B*ny) + b*ny)"""
    one = loopvar_term(F, t, var_bound)
    if one: return [one]
    t = X.strip(t); names = idents(F, X.txt(t)); vs = [v for v in var_bound if v in names and v not in F.defs]
    if not vs or t.type not in ('binary_expression', 'parenthesized_expression'): return []
    import sympy as sp
    try:
        text = CAST.sub('', X.norm(X.txt(t))); syms = {n: sp.Symbol(n) for n in re.findall(r'[A-Za-z_]\w*', text)}; ex = sp.expand(sp.sympify(text, locals=syms))
    except Exception: return []
    out = []
    for v in vs:
        c = sp.diff(ex, syms[v])
        if c == 0 or any(x.name in var_bound for x in c.free_symbols): return []                  # not linear in the loop variables: no claim
        out.append((v, '1' if c == 1 else str(c)))
    return out


def patterns(fn_node, desc):
    """access pattern of every pointer parameter: dict(kind, idx, iscale, ext, run, elem[, var, trips, offset])
       kind 'ptr_ind' : P + idx[e]*iscale + (loop-variable terms)           elements = max(idx)*iscale + sum(ext) + run
            'sub_ind' : P[idx[e]]                                           elements = max(idx) + 1
            'affine'  : P + var*scale + var2 (no index array)               elements = sum(ext) + run
            'direct'  : P[e (+ k)]                                          elements = distinct iterations of the loops that move e (+ k)
       ext = one text per loop-variable term: (bound(var) - 1) * scale (the largest offset the variable reaches); run = contiguous elements at the end of the walk: 1 if a bare loop variable is already a term,
       otherwise the largest scale (a row handed to a callee / a stored row); subscripts keep run 1 (single elements)."""
    F = X.Func(fn_node); ptr = {p['name']: p for p in desc['params'] if p['pointer']}; var_bound = {l['var']: l['bound'] for l in desc['loops'] if l['var']}
    var_depth = {l['var']: l['depth'] for l in reversed(desc['loops']) if l['var']}
    found = {}; rank = {'ptr_ind': 4, 'sub_ind': 3, 'affine': 2, 'direct': 1}

    def note(p, pat):
        cur = found.get(p)
        if cur is None or rank[pat['kind']] > rank[cur['kind']]: found[p] = pat
        elif pat['kind'] == cur['kind'] == 'direct': cur['offset'] = max(cur['offset'], pat['offset'])      # optr[j] and optr[j + 1]: the footprint is nrows + 1 elements
        elif pat['kind'] == cur['kind'] and (len(pat['ext']), pat['run'] != '1') > (len(cur['ext']), cur['run'] != '1'): found[p] = pat    # the fullest description of the walk

    def terms_of(terms, origin):
        idx = None; ext = []; bare = None; scales = []; barevar = None
        for t in terms:
            it = index_term(F, t, ptr)
            if it: idx = it; continue
            for var, sc in loopvars(F, t, var_bound):
                if sc == '1':
                    if barevar is None or var_depth[var] < var_depth[barevar]: bare = f'({var_bound[var]})'; barevar = var      # several bare variables (e + q): the outermost one owns the walk
                else: ext.append(f'(({var_bound[var]})-1)*({sc})'); scales.append((var_depth[var], sc))
        run = bare or ('1' if origin == 'sub' else (max(scales)[1] if scales else '1'))          # no bare variable: the contiguous run is the scale of the DEEPEST loop variable
        if run == '1' and not bare and idx and idx[1] != '1' and origin != 'sub': run = idx[1]            # no loop-variable term: one row (the index moves in row units)
        terms_of.bare = barevar
        return idx, ext, run

    for n in X.walk(F.body):
        if n.type == 'subscript_expression':
            parent = n.parent
            if parent is not None and parent.type == 'subscript_expression' and X.strip(parent.child_by_field_name('argument')) == n:       # r[j][i]: m separate arrays reached through r; the walk is the outer index, `copies` = trips of the inner one
                base = F.base_and_offset(n.child_by_field_name('argument'))
                if base in ptr and X.strip(n.child_by_field_name('argument')) is not None:
                    inner = X.norm(X.txt(X.subscript_index(n))); e = elem_bytes(ptr[base]['type']); oterms = flatten(F, X.subscript_index(parent)); idx, ext, run = terms_of(oterms, 'sub')
                    cop = distinct_trips(F, desc, inner) if inner in var_bound else None
                    if cop and not idx: note(base, dict(kind='affine', idx=None, iscale='1', ext=ext, run=run if run != '1' else '1', elem=e, copies=cop)); continue
                continue
            if X.strip(n.child_by_field_name('argument')).type == 'subscript_expression': continue         # the outer index of r[j][i] is read at the inner node
            base = F.base_and_offset(n.child_by_field_name('argument'))
            if base not in ptr: continue
            e = elem_bytes(ptr[base]['type']); terms = flatten(F, X.subscript_index(n)); alias = [t for t in flatten(F, n.child_by_field_name('argument')) if not (X.strip(t).type == 'identifier' and X.txt(X.strip(t)) == base)]
            idx, ext, run = terms_of(terms + alias, 'sub')
            if base in ptr and '**' in ptr[base]['type'].replace(' ', ''): continue
            if idx and not ext and idx[1] == '1': note(base, dict(kind='sub_ind', idx=idx[0], iscale='1', ext=[], run='1', elem=e)); continue
            if idx: note(base, dict(kind='ptr_ind', idx=idx[0], iscale=idx[1], ext=ext, run='1', elem=e)); continue
            ix = X.norm(X.txt(X.subscript_index(n))); m = re.fullmatch(r'(\w+)(?:\+(\d+))?', ix)
            if terms_of.bare and not ext and not m and distinct_trips(F, desc, terms_of.bare): note(base, dict(kind='direct', var=terms_of.bare, trips=distinct_trips(F, desc, terms_of.bare), offset=0, idx=None, iscale='1', ext=[], run='1', elem=e))
            elif m and len(terms) <= 2: note(base, dict(kind='direct', var=m.group(1), trips=distinct_trips(F, desc, m.group(1)), offset=int(m.group(2) or 0), idx=None, iscale='1', ext=[], run='1', elem=e))
            elif ext or run != '1': note(base, dict(kind='affine', idx=None, iscale='1', ext=ext, run=run, elem=e))
        elif (n.type == 'binary_expression' and X.op_of(n) == '+' and not (n.parent is not None and n.parent.type == 'binary_expression' and X.op_of(n.parent) == '+')) or n.type == 'init_declarator':
            node = n.child_by_field_name('value') if n.type == 'init_declarator' else n
            if node is None: continue
            terms = flatten(F, node)
            base = next((X.txt(X.strip(t)) for t in terms if X.strip(t).type == 'identifier' and X.txt(X.strip(t)) in ptr), None)   # the base is a plain pointer: a subscript term is an index term, never the base
            if base is None: continue
            idx, ext, run = terms_of(terms, 'chain'); e = elem_bytes(ptr[base]['type'])
            if idx: note(base, dict(kind='ptr_ind', idx=idx[0], iscale=idx[1], ext=ext, run=run, elem=e))
            elif terms_of.bare and not ext and distinct_trips(F, desc, terms_of.bare) and (len(terms) <= 2 or not X.strip(terms[0]).type != 'identifier'):    # P + e (+ k): the loop that owns `e` walks the array once
                note(base, dict(kind='direct', var=terms_of.bare, trips=distinct_trips(F, desc, terms_of.bare), offset=0, idx=None, iscale='1', ext=[], run='1', elem=e))
            elif ext or run != '1': note(base, dict(kind='affine', idx=None, iscale='1', ext=ext, run=run, elem=e))
    return found


class SeqW:
    """Machine-measured weight of a run start as a function of the forward gap past the end of the previous run AND the span of the indexed array (machine.conf `seq_w_<span>_<gap>`, calibrate_window.py):
    0 = streamed continuation, 1 = full random start. Same interpolation as hw::SeqWeightsBySpan (include/logds/AGREE/hw/index_sketch.hpp): per span linear from gap 0 to the first point then log2-linear in the gap;
    between two measured spans log2-linear in the span; backward jumps and gaps past the last point weigh 1."""
    def __init__(self, m):
        by = {}
        for k, v in m.items():
            q = k.split('_')
            if len(q) == 4 and q[0] == 'seq' and q[1] == 'w' and q[2].isdigit() and q[3].isdigit(): by.setdefault(int(q[2]), []).append((int(q[3]), v))
        if not by: raise RuntimeError('machine.conf has no seq_w_<span>_<gap> weights: run calibrate_window.py on this machine first (random-start fractions are not derived from a guessed constant)')
        self.spans = sorted(by); self.cur = {s: sorted(p) for s, p in by.items()}

    @staticmethod
    def _curve(pts, gap):
        import math
        if gap < 0 or gap > pts[-1][0]: return 1.0
        for i in range(1, len(pts)):
            if gap > pts[i][0]: continue
            (g0, w0), (g1, w1) = pts[i - 1], pts[i]
            f = (gap - g0) / (g1 - g0) if g0 <= 0 else (math.log2(max(gap, 1)) - math.log2(g0)) / (math.log2(g1) - math.log2(g0))
            return w0 + min(1.0, max(0.0, f)) * (w1 - w0)
        return pts[-1][1]

    def __call__(self, gap, span):
        import math
        sp = self.spans
        if span <= sp[0]: return self._curve(self.cur[sp[0]], gap)
        for i in range(1, len(sp)):
            if span > sp[i]: continue
            f = (math.log2(span) - math.log2(sp[i - 1])) / (math.log2(sp[i]) - math.log2(sp[i - 1])); a, b = self._curve(self.cur[sp[i - 1]], gap), self._curve(self.cur[sp[i]], gap); return a + f * (b - a)
        return self._curve(self.cur[sp[-1]], gap)


class IndexSketch:
    """Locality sketch of an index array (the Python form of hw::IndexSketch): exact range + consecutive index differences. Built from the sketch line the C++ probe prints on the real arrays (from_probe), or from an array (tests).
    The expected share of a random start depends on how far an index moves in BYTES, so it is evaluated against the consumer's row stride and run length and the machine's measured SeqW curve."""
    MAXP = 1024

    def __init__(self, idx=None, delta=(), lo=0, hi=0):
        if idx is not None:
            n = len(idx); self.min = int(idx.min()) if n else 0; self.max = int(idx.max()) if n else 0
            step = max(1, (n - 1) // self.MAXP) if n > 1 else 1; self.delta = [int(idx[k + 1]) - int(idx[k]) for k in range(0, max(0, n - 1), step)][:self.MAXP]
        else: self.min, self.max, self.delta = lo, hi, list(delta)

    @staticmethod
    def from_probe(line):
        f = line.split(); n, lo, hi, np_ = int(f[2]), int(f[3]), int(f[4]), int(f[5]); return IndexSketch(delta=[int(x) for x in f[6:6 + np_]], lo=lo, hi=hi)

    def page_frac(self, scale_bytes, page_bytes):
        """share of consecutive starts that move at least one page (|step| * scale >= page): DTLB / page-walk exposure; page_bytes = the machine's page size (os.sysconf)"""
        return sum(abs(d * scale_bytes) >= page_bytes for d in self.delta) / len(self.delta) if self.delta else 0.0

    def frac(self, scale_bytes, run_bytes, sw, span_bytes):
        return sum(sw(d * scale_bytes - run_bytes, span_bytes) for d in self.delta) / len(self.delta) if self.delta else 0.0


def footprint(desc, roles, pats, env, stats, sw):
    """-> ({array: bytes}, {array: random-start fraction}, {array: page-crossing fraction}); env: canonical size symbols of the case; stats: {index array name: IndexSketch}"""
    from probegen.forward import evaluate
    ev = lambda t: float(evaluate(canonical(desc, roles, t)['flops'], env))
    ab, fr, pg = {}, {}, {}; page = float(os.sysconf('SC_PAGE_SIZE'))
    for p, pt in pats.items():
        e = pt['elem']
        if pt['kind'] == 'direct':
            trips = ev(pt['trips']) if pt.get('trips') else 0.0; ab[p] = (trips + pt['offset']) * e; fr[p] = 0.0; pg[p] = 0.0
        elif pt['kind'] == 'affine':
            ab[p] = (sum(ev(x) for x in pt['ext']) + (ev(pt['run']) if pt['run'] != '1' else 1.0)) * e * (ev(pt['copies']) if pt.get('copies') else 1.0); fr[p] = 0.0; pg[p] = 0.0
        else:
            s = stats[pt['idx']]; scale = ev(pt['iscale']) if pt['iscale'] != '1' else 1.0; run = ev(pt['run']) if pt['run'] != '1' else 1.0
            ab[p] = ((s.max * scale + sum(ev(x) for x in pt['ext']) + run) if pt['kind'] == 'ptr_ind' else (s.max + 1)) * e
            fr[p] = s.frac(scale * e, run * e, sw, ab[p]); pg[p] = s.page_frac(scale * e, page)
    return ab, fr, pg


def passthrough(caller_desc, pats, sites, callee_pats, callee_desc):
    """pointer parameters the caller only HANDS to a callee (OuterRows: b -> Row): take the callee's pattern of the matching parameter with the callee's size symbols replaced by the caller's argument expressions.
       Only 'direct' callee patterns (a walk over the callee's own loops) are carried; returns {caller param: pattern}"""
    out = {}; cps = [p['name'] for p in callee_desc['params']]
    for s in sites:
        for i, a in enumerate(s['args']):
            if i >= len(cps) or a not in {p['name'] for p in caller_desc['params'] if p['pointer']} or a in pats or a in out: continue
            cp = callee_pats.get(cps[i])
            if cp is None or cp['kind'] != 'direct' or not cp.get('trips'): continue
            sub = {cps[j]: f'({s["args"][j]})' for j in range(min(len(cps), len(s['args'])))}
            out[a] = dict(cp, trips=re.sub(r'\b(\w+)\b', lambda mm: sub.get(mm.group(1), mm.group(1)), cp['trips']), var=None)
    return out


def callee_ws(g, nodes, c, x, roles, lanes, sw, patterns_fn=None):
    """per-call working set of a callee's arrays: its own derived spans (direct / affine walks) at the callee's environment, where smaller than what the caller handed down -> the reuse tier of cost_terms.terms(array_ws=...)"""
    key = g.name.get(c)
    if key is None or key not in nodes: return None
    d = g.node[c]; pc = {a: pt for a, pt in (patterns_fn or patterns)(nodes[key], d).items() if pt['kind'] in ('direct', 'affine')}
    try: w, _, _ = footprint(d, roles, pc, {**x.env, 'lanes': lanes}, {}, sw)
    except Exception: return None
    return {a: v for a, v in w.items() if v < x.array_bytes.get(a, 1e30)}
