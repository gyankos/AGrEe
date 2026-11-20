#!/usr/bin/env python3
"""Kernel descriptors from the C++ sources with tree-sitter (static analysis; the cost model's per-kernel inputs).

For every function of every .cpp/.hpp under --root (recursively) it writes a descriptor:
  loops     : nest (id, parent, depth, kind, var, init, bound, step, leaf) - the trip count is bound/step
  leaves    : per innermost loop: the memory STREAMS (base array, role r/w/rw/?, stride class wrt the loop variable) and the Highway op counts
  calls     : callee names (library calls: mkl_*/cblas_*, memset, memcpy, nested kernels)
Stride classes (wrt the innermost loop variable of the access): unit (+1 element per iteration), invariant (0), strided (a constant / symbolic factor, e.g. N), indirect (the address goes through a
subscripted index array: gather / scatter), unknown (non-affine). Pointer aliases (`x = G + grow[e]*N + n`) are resolved before the analysis.

NOT covered (stated, not hidden): data-dependent trip counts (nnz, row skew) stay symbolic names; scalar arithmetic is not counted (only Highway ops); calls into other kernels are not inlined; template/macro-generated
code is analysed as written; closed-source libraries (MKL) appear only as calls (their cost is an algorithmic floor, see the model).
Run with an interpreter that has tree_sitter + tree_sitter_cpp:  python -I extract.py --root <kernels dir> --out descriptors.json
"""
import argparse, json, os, re, sys
import tree_sitter_cpp as tscpp
from tree_sitter import Language, Parser

PARSER = Parser(Language(tscpp.language()))
LOAD_PTR = {'Load': 1, 'LoadU': 1, 'LoadN': 1, 'LoadNOr': 2, 'MaskedLoad': 2, 'MaskedLoadOr': 3, 'LoadDup128': 1, 'GatherIndex': 1, 'GatherOffset': 1, 'MaskedGatherIndex': 2, 'GatherIndexN': 1}
STORE_PTR = {'Store': 2, 'StoreU': 2, 'StoreN': 2, 'BlendedStore': 3, 'CompressStore': 3, 'CompressBlendedStore': 3, 'MaskedStore': 3, 'ScatterIndex': 2, 'ScatterOffset': 2}
GATHER_SCATTER = {'GatherIndex', 'GatherOffset', 'MaskedGatherIndex', 'GatherIndexN', 'ScatterIndex', 'ScatterOffset'}
CASTS = {'static_cast', 'reinterpret_cast', 'const_cast', 'size_t', 'uint64_t', 'uint32_t', 'int64_t', 'int32_t', 'int', 'double', 'float', 'unsigned'}
LOOPS = ('for_statement', 'for_range_loop', 'while_statement', 'do_statement')
HWY_PREFIXES = ('hn::', 'hwy::')


MACROS = [(r'\bHWY_RESTRICT\b', '__restrict__'), (r'\bHWY_INLINE\b', 'inline'), (r'\bHWY_NOINLINE\b', 'inline'), (r'\bHWY_ATTR\b', ''), (r'\bHWY_MAYBE_UNUSED\b', ''), (r'\bHWY_FLATTEN\b', '')]   # attribute macros the grammar cannot parse (an ERROR node would swallow the declared name)
def preprocess(src):
    for pat, rep in MACROS: src = re.sub(pat, rep, src)
    return src
def txt(n): return n.text.decode() if n is not None else ''
def norm(s): return re.sub(r'\s+', '', s)
def walk(n):
    yield n
    for c in n.children: yield from walk(c)
def strip(n):
    while n is not None and n.type in ('parenthesized_expression',) and n.named_child_count == 1: n = n.named_children[0]
    return n
def callee(n):
    f = n.child_by_field_name('function'); s = txt(f)
    if f is not None and f.type == 'template_function': s = txt(f.child_by_field_name('name'))
    return s
def short(name): return name.split('::')[-1]
def op_of(n):
    o = n.child_by_field_name('operator'); return txt(o) if o is not None else ''
def subscript_index(n):
    ix = n.child_by_field_name('indices')
    if ix is not None and ix.named_children: return ix.named_children[0]
    return n.child_by_field_name('index')


class Aff:
    """Address as a function of one loop variable: coefficient text ('0', '1', 'N', ...), or kind 'ind' (through an index array) / 'nonlin'."""
    def __init__(self, coef='0', kind='lin', via=()): self.coef, self.kind, self.via = coef, kind, tuple(via)   # kind: lin | ind (through an index array) | cnt (a counter advanced inside the loop: compaction / append) | nonlin
    @property
    def dep(self): return self.kind != 'lin' or self.coef != '0'
    def cls(self):
        if self.kind == 'ind': return 'indirect'
        if self.kind == 'cnt': return 'append'
        if self.kind == 'nonlin': return 'unknown'
        return 'invariant' if self.coef == '0' else 'unit' if self.coef == '1' else 'strided'


def ind(*xs):
    via = tuple(v for x in xs for v in x.via)
    return Aff('?', 'ind', via)


class Func:
    def __init__(self, node):
        self.node = node; self.body = node.child_by_field_name('body')
        assigned = set()
        for n in walk(self.body):
            if n.type == 'assignment_expression': l = strip(n.child_by_field_name('left')); assigned.add(txt(l)) if l is not None and l.type == 'identifier' else None
            elif n.type == 'update_expression': a = strip(n.child_by_field_name('argument')); assigned.add(txt(a)) if a is not None else None
        self.types = {}          # identifier -> 'fp' | 'int' (element type for pointers / arrays): declared types of the parameters and locals
        self._collect_types(node)
        self.counters = set()   # set per innermost loop: identifiers advanced inside it (w++, n += k): the address is data-dependent but monotone
        self.defs = {}   # alias definitions: identifiers declared with an initializer and never reassigned
        for n in walk(self.body):
            if n.type == 'init_declarator':
                d = n.child_by_field_name('declarator'); v = n.child_by_field_name('value')
                while d is not None and d.type in ('pointer_declarator', 'reference_declarator'): d = d.child_by_field_name('declarator')
                if d is not None and d.type == 'identifier' and v is not None and txt(d) not in assigned and txt(d) not in self.defs: self.defs[txt(d)] = v

    INT_RE = re.compile(r'\b(u?int\d*_t|size_t|ptrdiff_t|int|unsigned|long|short|bool|char|MKL_INT|Key|Dims)\b')
    def _type_class(self, tnode, decl_text=''):
        t = txt(tnode) if tnode is not None else ''
        if re.search(r'\b(float|double)\b', t): return 'fp'
        if t.strip() in ('auto', 'const auto', 'auto&', 'const auto&') or (tnode is not None and tnode.type == 'placeholder_type_specifier'): return 'auto'
        if 'Vec' in t: return 'vec'
        if self.INT_RE.search(t): return 'int'
        return 'unk'                                            # class types (V = hn::Vec<..>, iterators, ...): not guessed
    def _declared(self, d):
        """(name, is_pointer_or_array) of a declarator."""
        ptr = 0
        while d is not None and d.type in ('pointer_declarator', 'reference_declarator', 'array_declarator', 'init_declarator', 'parenthesized_declarator'):
            ptr += 1 if d.type in ('pointer_declarator', 'array_declarator') else 0; d = d.child_by_field_name('declarator')
        return (txt(d), ptr) if d is not None and d.type == 'identifier' else (None, ptr)
    def _collect_types(self, fn):
        self.ptrs = set(); self.depth = {}                      # names with pointer / array / container depth > 0 and that depth
        decl = fn.child_by_field_name('declarator'); params = None
        for n in (walk(decl) if decl is not None else []):
            if n.type == 'parameter_list': params = n; break
        def put(nm, tc, ptr, tnode, init=None):
            if tc == 'auto':
                k = self.fp(init) if init is not None else 'unk'
                if k == 'ptr': self.ptrs.add(nm); self.depth[nm] = 1; k = 'unk'
                tc = k if k in ('fp', 'int', 'vec') else 'unk'
            self.types[nm] = tc
            d_ = int(ptr) + (txt(tnode).count('*') if tnode is not None else 0) + (1 if (tnode is not None and '<' in txt(tnode)) else 0)
            if d_: self.ptrs.add(nm); self.depth[nm] = d_
        for p in (params.named_children if params is not None else []):
            if p.type == 'parameter_declaration':
                nm, ptr = self._declared(p.child_by_field_name('declarator'))
                if nm: put(nm, self._type_class(p.child_by_field_name('type')), ptr, p.child_by_field_name('type'))
        for n in walk(self.body):
            if n.type == 'declaration':
                tn = n.child_by_field_name('type'); tc = self._type_class(tn)
                for c in n.children_by_field_name('declarator'):
                    nm, ptr = self._declared(c)
                    if nm: put(nm, tc, ptr, tn, c.child_by_field_name('value') if c.type == 'init_declarator' else None)
            elif n.type == 'for_range_loop':
                nm, ptr = self._declared(n.child_by_field_name('declarator')); tn = n.child_by_field_name('type')
                if nm: put(nm, self._type_class(tn), ptr, tn)
    MATH = {'exp', 'expf', 'log', 'logf', 'log2', 'sqrt', 'sqrtf', 'pow', 'powf', 'tanh', 'fabs', 'abs', 'fabsf', 'floor', 'ceil', 'fmax', 'fmin', 'erf', 'sin', 'cos'}
    def fp(self, n):
        """'fp' | 'int' | 'unk' | 'vec': the arithmetic type of an expression, from declared types (fields of objects, e.g. S.val, are unknown)."""
        n = strip(n)
        if n is None: return 'unk'
        t = n.type
        if t == 'number_literal':
            x = txt(n).lower(); return 'fp' if (not x.startswith('0x') and (any(c in x for c in '.') or 'e' in x or x.endswith('f'))) else 'int'
        if t == 'identifier': return 'ptr' if txt(n) in self.ptrs else self.types.get(txt(n), 'unk')
        if t == 'subscript_expression':
            b = strip(n.child_by_field_name('argument')); k = 1
            while b is not None and b.type == 'subscript_expression': b = strip(b.child_by_field_name('argument')); k += 1
            if b is None or b.type != 'identifier': return 'unk'
            return 'ptr' if self.depth.get(txt(b), 1) - k > 0 else self.types.get(txt(b), 'unk')   # p[0] of a pointer-to-pointer is still a pointer
        if t == 'cast_expression': return 'fp' if re.search(r'\b(float|double)\b', txt(n.child_by_field_name('type'))) else 'int'
        if t == 'call_expression':
            c = callee(n); s_ = short(c)
            if c.startswith(('hn::', 'hwy::')): return 'int' if s_ in ('CountTrue', 'FindFirstTrue', 'FindKnownFirstTrue', 'Lanes', 'AllTrue', 'AllFalse', 'StoreMaskBits', 'CompressStore', 'CompressBlendedStore', 'CompressBitsStore') else 'fp' if s_ in ('ReduceSum', 'GetLane', 'ExtractLane', 'ReduceMax', 'ReduceMin') else 'vec'
            if re.match(r'(static_cast|reinterpret_cast)\s*<', txt(n.child_by_field_name('function'))): return 'fp' if re.search(r'\b(float|double)\b', txt(n.child_by_field_name('function'))) else 'int'
            if s_ in ('float', 'double'): return 'fp'
            if s_ in CASTS: return 'int'
            return 'fp' if s_ in self.MATH else 'unk'
        if t == 'unary_expression' or t == 'pointer_expression': return self.fp(n.child_by_field_name('argument'))
        if t == 'conditional_expression':
            a, b = self.fp(n.child_by_field_name('consequence')), self.fp(n.child_by_field_name('alternative')); return 'fp' if 'fp' in (a, b) else ('int' if (a, b) == ('int', 'int') else 'unk')
        if t == 'binary_expression':
            op = op_of(n)
            if op in ('<', '>', '<=', '>=', '==', '!=', '&&', '||'): return 'int'
            if op in ('&', '|', '^', '<<', '>>', '%'): return 'int'
            a, b = self.fp(n.child_by_field_name('left')), self.fp(n.child_by_field_name('right'))
            if 'ptr' in (a, b): return 'ptr'                                     # pointer arithmetic is address math, not flops
            if 'vec' in (a, b): return 'vec'
            return 'fp' if 'fp' in (a, b) else ('int' if (a, b) == ('int', 'int') else 'unk')
        if t == 'assignment_expression': return self.fp(n.child_by_field_name('left'))
        return 'unk'

    def aff(self, n, v, seen=()):
        n = strip(n)
        if n is None: return Aff()
        t = n.type
        if t == 'identifier':
            if txt(n) == v: return Aff('1')
            if txt(n) in self.counters: return Aff('c', 'cnt', (txt(n),))
            if txt(n) in self.defs and txt(n) not in seen: return self.aff(self.defs[txt(n)], v, seen + (txt(n),))
            return Aff()
        if t in ('number_literal', 'string_literal', 'char_literal', 'true', 'false', 'null', 'nullptr', 'sizeof_expression', 'qualified_identifier', 'field_expression', 'this'):
            if t in ('field_expression', 'qualified_identifier') and v in re.findall(r'[A-Za-z_]\w*', txt(n)): return Aff('?', 'nonlin')
            return Aff()
        if t == 'unary_expression' or t == 'pointer_expression':
            a = self.aff(n.child_by_field_name('argument'), v, seen); return a if a.kind != 'lin' or a.coef == '0' or op_of(n) != '-' else Aff('-(' + a.coef + ')')
        if t == 'cast_expression': return self.aff(n.child_by_field_name('value'), v, seen)
        if t == 'update_expression': return self.aff(n.child_by_field_name('argument'), v, seen)
        if t == 'call_expression':
            name = short(callee(n)); args = [a for a in n.child_by_field_name('arguments').named_children]
            if name in CASTS and len(args) == 1: return self.aff(args[0], v, seen)
            parts = [self.aff(a, v, seen) for a in args]
            return Aff('?', 'nonlin') if any(p.dep for p in parts) else Aff()
        if t == 'subscript_expression':
            a = self.aff(n.child_by_field_name('argument'), v, seen); i = self.aff(subscript_index(n), v, seen)
            if a.dep or i.dep: return Aff('?', 'ind', a.via + i.via + (txt(strip(n.child_by_field_name('argument'))),))
            return Aff()
        if t == 'binary_expression':
            op = op_of(n); l = self.aff(n.child_by_field_name('left'), v, seen); r = self.aff(n.child_by_field_name('right'), v, seen)
            if op in ('+', '-'):
                if l.kind == 'ind' or r.kind == 'ind': return ind(l, r) if not (l.kind == 'nonlin' or r.kind == 'nonlin') else Aff('?', 'nonlin')
                if l.kind == 'nonlin' or r.kind == 'nonlin': return Aff('?', 'nonlin')
                if l.kind == 'cnt' or r.kind == 'cnt':
                    o = r if l.kind == 'cnt' else l; return Aff('c', 'cnt', l.via + r.via) if (o.kind == 'cnt' or o.coef == '0') else Aff('?', 'nonlin')
                if r.coef == '0': return l
                rc = r.coef if op == '+' else '-(' + r.coef + ')'
                return Aff(rc) if l.coef == '0' else Aff(l.coef + '+' + rc)
            if op == '*':
                if l.kind == 'cnt' or r.kind == 'cnt': return Aff('?', 'nonlin')
                if l.dep and r.dep: return Aff('?', 'nonlin')
                dep, free = (l, n.child_by_field_name('right')) if l.dep else (r, n.child_by_field_name('left'))
                if not dep.dep: return Aff()
                if dep.kind != 'lin': return dep
                f = norm(txt(free)); return Aff(f if dep.coef == '1' else dep.coef if f == '1' else f + '*' + dep.coef)
            if (l.kind == 'ind' or r.kind == 'ind') and 'nonlin' not in (l.kind, r.kind): return ind(l, r)   # k / K, k % K, k >> s ... of an indirect index stays indirect
            return Aff('?', 'nonlin') if (l.dep or r.dep) else Aff()
        if t == 'conditional_expression':
            parts = [self.aff(c, v, seen) for c in n.named_children]; return Aff('?', 'nonlin') if any(p.dep for p in parts) else Aff()
        parts = [self.aff(c, v, seen) for c in n.named_children]
        return Aff('?', 'nonlin') if any(p.dep for p in parts) else Aff()

    def base_and_offset(self, n, seen=()):
        """Leftmost additive term of an address expression (the array), after alias resolution."""
        n = strip(n)
        if n is None: return ''
        if n.type == 'identifier':
            d = strip(self.defs.get(txt(n)))
            if d is not None and txt(n) not in seen and (d.type in ('identifier', 'cast_expression') or (d.type == 'binary_expression' and op_of(d) in ('+', '-')) or (d.type == 'call_expression' and short(callee(d)) in CASTS)):
                return self.base_and_offset(d, seen + (txt(n),))      # a pointer alias (x = G + grow[e]*N + n); a vector initialised by a call (ord = S.order()) is an array of its own
            return txt(n)
        if n.type == 'binary_expression' and op_of(n) in ('+', '-'): return self.base_and_offset(n.child_by_field_name('left'), seen)
        if n.type == 'call_expression' and short(callee(n)) in CASTS and n.child_by_field_name('arguments').named_children: return self.base_and_offset(n.child_by_field_name('arguments').named_children[0], seen)
        if n.type == 'cast_expression': return self.base_and_offset(n.child_by_field_name('value'), seen)
        if n.type == 'subscript_expression': return txt(strip(n.child_by_field_name('argument')))
        return norm(txt(n))


def role_of(n):
    """Context of a subscript: written (= / op=) when it is exactly the left operand of an assignment, read otherwise."""
    p = n.parent
    while p is not None and p.type == 'parenthesized_expression': n, p = p, p.parent
    if p is not None and p.type == 'assignment_expression' and p.child_by_field_name('left') == n: return 'w' if op_of(p) == '=' else 'rw'
    if p is not None and p.type == 'update_expression': return 'rw'
    return 'r'


def loop_info(n):
    t = n.type
    if t == 'for_statement':
        init, cond, upd = n.child_by_field_name('initializer'), n.child_by_field_name('condition'), n.child_by_field_name('update')
        var = init_v = ''
        if init is not None:
            for d in walk(init):
                if d.type == 'init_declarator': var = txt(d.child_by_field_name('declarator')); init_v = norm(txt(d.child_by_field_name('value'))); break
                if d.type == 'assignment_expression' and not var: var = txt(d.child_by_field_name('left')); init_v = norm(txt(d.child_by_field_name('right'))); break
        step = ''
        if upd is not None:
            u = strip(upd)
            if u.type == 'update_expression': var = var or txt(u.child_by_field_name('argument')); step = '1' if '+' in txt(u) else '-1'
            elif u.type == 'assignment_expression': var = var or txt(u.child_by_field_name('left')); step = norm(txt(u.child_by_field_name('right'))); step = step if op_of(u) == '+=' else ('-' + step if op_of(u) == '-=' else step)
        bound = ''
        if cond is not None:
            c = strip(cond.child_by_field_name('value') if cond.type == 'condition_clause' else cond)
            while c is not None and c.type == 'binary_expression' and op_of(c) in ('&&', '||'):       # `b < B && x`: the clause on the loop variable
                l_, r_ = strip(c.child_by_field_name('left')), strip(c.child_by_field_name('right'))
                c = l_ if (var and var in re.findall(r'[A-Za-z_]\w*', txt(l_))) else r_
            if c is not None and c.type == 'binary_expression' and op_of(c) in ('<', '<=', '>', '>=', '!='):
                l, r = c.child_by_field_name('left'), c.child_by_field_name('right')
                bound = norm(txt(r)) if var and var in re.findall(r'[A-Za-z_]\w*', txt(l)) else norm(txt(l))
        return 'for', var, init_v, bound, step
    if t == 'for_range_loop': return 'range', txt(n.child_by_field_name('declarator')), '', norm(txt(n.child_by_field_name('right'))), '1'
    cond = n.child_by_field_name('condition'); return ('while' if t == 'while_statement' else 'do'), '', '', norm(txt(cond)), ''


def analyse_function(fn, file):
    F = Func(fn); name_n = fn.child_by_field_name('declarator')
    while name_n is not None and name_n.type not in ('identifier', 'qualified_identifier', 'field_identifier', 'operator_name', 'destructor_name'): name_n = name_n.child_by_field_name('declarator')
    name = txt(name_n) or '?'
    loops = []; stack = []
    def visit(n, parent, depth):
        if n.type == 'lambda_expression': pass
        if n.type in LOOPS:
            kind, var, init, bound, step = loop_info(n); lid = len(loops)
            loops.append(dict(id=lid, parent=parent, depth=depth, kind=kind, var=var, init=init, bound=bound, step=step, line=n.start_point[0] + 1, leaf=True, _node=n))
            if parent is not None: loops[parent]['leaf'] = False
            for c in n.children: visit(c, lid, depth + 1)
            return
        for c in n.children: visit(c, parent, depth)
    visit(F.body, None, 0)
    calls = {}; hwy = False
    for n in walk(F.body):
        if n.type == 'call_expression':
            c = callee(n); s = short(c)
            if s in CASTS or c.startswith(('static_cast', 'reinterpret_cast')): continue
            if c.startswith(HWY_PREFIXES) or s.startswith('HWY_'): hwy = True
            if not c.startswith('hn::'): calls[c] = calls.get(c, 0) + 1
    leaves = []
    for L in loops:
        if not L['leaf']: continue
        node = L['_node']; v = L['var']; acc = {}; ops = {}; cnt = set()
        for n in walk(node.child_by_field_name('body')):
            if n.type == 'update_expression': a_ = strip(n.child_by_field_name('argument')); cnt.add(txt(a_)) if a_ is not None and a_.type == 'identifier' else None
            elif n.type == 'assignment_expression' and op_of(n) in ('+=', '-='): a_ = strip(n.child_by_field_name('left')); cnt.add(txt(a_)) if a_ is not None and a_.type == 'identifier' else None
        F.counters = cnt - {v}
        def add(arr, role, a, via_pf=False):
            e = acc.setdefault(arr, dict(array=arr, role=set(), stride='invariant', coef='0', via=set())); e['role'].add(role)
            rank = {'invariant': 0, 'unit': 1, 'strided': 2, 'append': 3, 'indirect': 4, 'unknown': 5}
            if rank[a.cls()] >= rank[e['stride']]: e['stride'], e['coef'] = a.cls(), a.coef
            e['via'].update(a.via)
        body = node.child_by_field_name('body')
        for n in walk(body):
            if n.type == 'subscript_expression':
                arr = F.base_and_offset(n.child_by_field_name('argument')); a = F.aff(subscript_index(n), v)
                add(arr, role_of(n), a if a.kind != 'lin' or a.coef != '0' else Aff())
            elif n.type == 'call_expression':
                c = callee(n); s = short(c); args = n.child_by_field_name('arguments').named_children
                if c.startswith('hn::') or c.startswith('hwy::'):
                    ops[s] = ops.get(s, 0) + 1
                    if s in LOAD_PTR or s in STORE_PTR:
                        k = LOAD_PTR.get(s, STORE_PTR.get(s)); p = args[k] if k < len(args) else None
                        if p is not None:
                            a = F.aff(p, v)
                            if s in GATHER_SCATTER: a = Aff('?', 'ind', a.via + ('vector-index',))
                            add(F.base_and_offset(p), 'r' if s in LOAD_PTR else 'w', a)
                elif s in ('memset', 'memcpy', 'memmove'): pass
                elif s in ('__builtin_prefetch', 'Prefetch'): ops['Prefetch'] = ops.get('Prefetch', 0) + 1
                elif s not in CASTS:
                    for a_ in args:
                        a_ = strip(a_); r_ = strip(F.defs[txt(a_)]) if a_.type == 'identifier' and txt(a_) in F.defs else a_   # a pointer alias passed on (o = out + i*nB; Row(.., o))
                        if r_.type == 'binary_expression' and op_of(r_) in ('+', '-'): add(F.base_and_offset(a_), '?', F.aff(a_, v))
        streams = []
        for arr, e in sorted(acc.items()):
            r = e['role'] - {'?'} if (e['role'] - {'?'}) else e['role']; role = 'rw' if ('rw' in r or ('r' in r and 'w' in r)) else (sorted(r)[0] if len(r) == 1 else '?')
            if not arr or arr in ('d', 'L'): continue
            streams.append(dict(array=arr, role=role, stride=e['stride'], coef=e['coef'], via=sorted(e['via'])))
        leaves.append(dict(loop=L['id'], fp=None, var=v, init=L['init'], bound=L['bound'], step=L['step'], depth=L['depth'], streams=streams, ops=dict(sorted(ops.items()))))
    for L in loops:                                           # carried loops: empty init, the same variable driven by an earlier sibling loop
        if L['kind'] == 'for' and L['var'] and not L['init']:
            prev = [M for M in loops if M['parent'] == L['parent'] and M['var'] == L['var'] and M['line'] < L['line'] and M['step']]
            if prev: L['carry'] = prev[-1]['step']
    # flops: every loop's OWN body times the trip counts of its enclosing nest; straight-line code outside any loop once
    fl = []
    for L in loops:
        c = fp_count(F, L['_node'].child_by_field_name('body')); chain = []; k = L['id']
        while k is not None: chain.append(trip_expr(loops[k])); k = loops[k]['parent']
        L['fp'] = c; L['trips'] = '*'.join(f'({t})' for t in reversed(chain))
        per = '+'.join(x for x in (str(c['scalar_flops']) if c['scalar_flops'] else '', f"{c['vec_flops_per_lane']:g}*L" if c['vec_flops_per_lane'] else '') if x) or '0'
        L['flops_per_iter'] = per
        if per != '0': fl.append(f"({per})*{L['trips']}")
    oc = fp_count(F, F.body)                                   # straight-line code outside every loop (once)
    po = '+'.join(x for x in (str(oc['scalar_flops']) if oc['scalar_flops'] else '', f"{oc['vec_flops_per_lane']:g}*L" if oc['vec_flops_per_lane'] else '') if x)
    if po: fl.append(po)
    for lf in leaves: lf['fp'] = loops[lf['loop']]['fp']; lf['flops_per_iter'] = loops[lf['loop']]['flops_per_iter']; lf['trips'] = loops[lf['loop']]['trips']
    for L in loops: L.pop('_node')
    params = []
    for n_ in walk(fn.child_by_field_name('declarator')):
        if n_.type == 'parameter_declaration':
            nm, ptr = F._declared(n_.child_by_field_name('declarator'))
            if nm: params.append(dict(name=nm, type=norm(txt(n_.child_by_field_name('type'))) + ('*' if ptr else ''), pointer=bool(ptr)))
    locals_ = {k: norm(txt(v_)) for k, v_ in F.defs.items()}      # alias / local definitions (e0 = optr[j]): what a loop bound symbol stands for
    return dict(file=file, function=name, params=params, locals=locals_, line=fn.start_point[0] + 1, loops=loops, n_loops=len(loops), max_depth=max([l['depth'] for l in loops], default=-1) + 1 if loops else 0,
                leaves=leaves, flops_expr=' + '.join(fl) if fl else '0', fp_outside=oc, unknown_arith=sum(l['fp']['unknown_arith'] for l in loops) + oc['unknown_arith'], special={k: v for l in loops for k, v in l['fp']['special'].items()}, calls=dict(sorted(calls.items())), highway=hwy, mkl=any(c.startswith(('mkl_', 'cblas_')) for c in calls))


HWY_FLOPS = {'Add': 1, 'Sub': 1, 'Mul': 1, 'Div': 1, 'MulAdd': 2, 'MulSub': 2, 'NegMulAdd': 2, 'NegMulSub': 2, 'Sqrt': 1, 'ReduceSum': 1, 'SumOfLanes': 1, 'MulFixedPoint15': 1}   # flops per LANE of one vector op


def own_nodes(root):
    """Nodes of a statement list without descending into nested loops (their own bodies are analysed separately)."""
    st = [root]
    while st:
        n = st.pop(); yield n
        for c in n.children:
            if c.type in LOOPS: continue                    # the loop's own header and body belong to the nested loop
            st.append(c)


def in_index(n, stop):
    p = n.parent
    while p is not None and p != stop:
        if p.type == 'subscript_argument_list': return True
        p = p.parent
    return False


def fp_count(F, root):
    """Floating-point work of a statement list (own level): scalar ops by kind (certain = operand types known), unknown-typed arithmetic, math-library calls, Highway ops -> flops per lane."""
    sc = {}; unk = 0; special = {}; vec = 0.0; vops = {}
    for n in own_nodes(root):
        if n.type == 'binary_expression' and op_of(n) in ('+', '-', '*', '/'):
            t = F.fp(n)
            if t == 'fp': sc[op_of(n)] = sc.get(op_of(n), 0) + 1
            elif t == 'vec': vec += 1
            elif t == 'unk' and not in_index(n, root): unk += 1
        elif n.type == 'assignment_expression' and op_of(n) in ('+=', '-=', '*=', '/='):
            t = F.fp(n.child_by_field_name('left'))
            if t == 'fp': k = op_of(n)[0]; sc[k] = sc.get(k, 0) + 1
            elif t == 'vec': vec += 1
            elif t == 'unk': unk += 1
        elif n.type == 'call_expression':
            c = callee(n); s_ = short(c)
            if c.startswith('hn::') and s_ in HWY_FLOPS: vec += HWY_FLOPS[s_]; vops[s_] = vops.get(s_, 0) + 1
            elif s_ in Func.MATH and not c.startswith('hn::'): special[s_] = special.get(s_, 0) + 1
    return dict(scalar={k: v for k, v in sorted(sc.items())}, scalar_flops=sum(sc.values()), unknown_arith=unk, special=special, vec_flops_per_lane=vec)


def trip_expr(L):
    b, i, st = L['bound'] or '?', L['init'] or '0', L['step'] or '?'
    if L.get('carry'):                                         # continues the induction variable of the previous loop (`for (; i + L <= n; i += L)` after the 2L loop): it only runs on the remainder,
        return f"(({L['carry']})-1)/2" if st == '1' else f"(({L['carry']})/({st})-1)/2"   # uniformly distributed in [0, previous step): (P/s - 1)/2 iterations on average
    num = b if i in ('0', '') else f'({b})-({i})'
    return num if st == '1' else f'({num})/({st})'


def functions_in(root):
    stack = [root]
    while stack:
        n = stack.pop()
        if n.type == 'function_definition':
            if n.child_by_field_name('body') is not None and n.child_by_field_name('body').type == 'compound_statement': yield n   # `= default` / `= delete` have no body
            continue          # nested functions / lambdas stay inside their parent
        stack.extend(reversed(n.children))


def extract_file(path, rel):
    tree = PARSER.parse(preprocess(open(path, encoding='utf-8', errors='replace').read()).encode()); out = []; seen = {}
    for fn in functions_in(tree.root_node):
        d = analyse_function(fn, rel); k = seen.get(d['function'], 0); seen[d['function']] = k + 1; d['index'] = k; out.append(d)
    return out


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--root', required=True); ap.add_argument('--out', default='descriptors.json'); a = ap.parse_args()
    res = []
    for sub, _, files in os.walk(a.root):                              # recursive (the first version of this script only reached the top level)
        for f in sorted(files):
            if f.endswith(('.cpp', '.hpp', '.cc', '.h')): res += extract_file(os.path.join(sub, f), os.path.relpath(os.path.join(sub, f), a.root))
    json.dump(res, open(a.out, 'w'), indent=1)
    print(f'{len(res)} functions, {sum(r["n_loops"] for r in res)} loops, {sum(len(r["leaves"]) for r in res)} innermost loops -> {a.out}')


if __name__ == '__main__': main()
