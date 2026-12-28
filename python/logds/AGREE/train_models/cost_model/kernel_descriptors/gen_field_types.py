#!/usr/bin/env python3
"""Field-type table of the project's own data structures (Coo, csf::View, csf::Tensor, SparseOut, plan/shape structs ...) from their definitions, so that the extractor knows the arithmetic type of S.val, S.key, v.vals, v.ptr[l] ... (the class types
that extract.py would otherwise call 'unknown'). Output field_types.json:  {StructKey: {"fields": {name: [class, depth]}, "methods": {name: class}}}
class = fp | int ; depth = pointer / array / span / vector nesting (0 = scalar).   usage: python gen_field_types.py <include dir> <src dir> [out.json]   (needs tree_sitter)"""
import json, os, re, sys
import tree_sitter_cpp as tscpp
from tree_sitter import Language, Parser
P = Parser(Language(tscpp.language()))
G = 'logds/AGREE/computation_graph/'
STRUCTS = [(G + 'operands/intermediate/sparse_coo.hpp', 'Coo', 'Coo'), (G + 'operands/intermediate/csf.hpp', 'View', 'View'), (G + 'operands/intermediate/csf.hpp', 'Tensor', 'csf::Tensor'),
           (G + 'components/nodes/ForeSum/kernels/csf_kernels.hpp', 'SparseOut', 'SparseOut')]
INT_RE = re.compile(r'\b(u?int\d*_t|size_t|ptrdiff_t|int|unsigned|long|short|bool|char|Key)\b')
def txt(n): return n.text.decode() if n is not None else ''
def walk(n):
    yield n
    for c in n.children: yield from walk(c)
def klass(t):
    if re.search(r'\b(float|double)\b', t): return 'fp'
    return 'int' if INT_RE.search(t) else None
def depth_of(tnode, decl):
    t = txt(tnode); d = t.count('*') + len(re.findall(r'\b(?:span|vector|array)\s*<', t))
    while decl is not None and decl.type in ('pointer_declarator', 'array_declarator', 'reference_declarator', 'init_declarator'):
        d += decl.type in ('pointer_declarator', 'array_declarator'); decl = decl.child_by_field_name('declarator')
    return d, decl
def scan(root):
    """every struct/class with its fields and scalar-returning methods (key = name; ambiguous names with different bodies are dropped, the qualified key Ns::Name is kept), enum names, namespace-level constexpr constants."""
    found = {}; enums = set(); consts = {}; rets = {}
    for dp, _, fs in os.walk(root):
        for f in fs:
            if not f.endswith(('.hpp', '.h', '.cpp')): continue
            tree = P.parse(open(os.path.join(dp, f), 'rb').read())
            for n in walk(tree.root_node):
                if n.type == 'enum_specifier' and n.child_by_field_name('name') is not None: enums.add(txt(n.child_by_field_name('name')))
                elif n.type == 'declaration' and 'constexpr' in txt(n)[:40]:
                    t = n.child_by_field_name('type')
                    for d in n.children_by_field_name('declarator'):
                        nm = d.child_by_field_name('declarator') if d.type == 'init_declarator' else d
                        k = klass(txt(t))
                        if nm is not None and nm.type == 'identifier' and k and depth_of(t, d)[0] == 0: consts[txt(nm)] = k
                elif n.type == 'function_definition' and n.child_by_field_name('type') is not None:
                    d = n.child_by_field_name('declarator')
                    while d is not None and d.type in ('pointer_declarator', 'reference_declarator'): d = d.child_by_field_name('declarator')
                    if d is not None and d.type == 'function_declarator' and d.child_by_field_name('declarator') is not None:
                        rets[txt(d.child_by_field_name('declarator')).split('::')[-1]] = re.sub(r'\b(const|static|inline)\b', '', txt(n.child_by_field_name('type'))).strip().split('::')[-1]
                elif n.type in ('struct_specifier', 'class_specifier') and n.child_by_field_name('name') is not None and n.child_by_field_name('body') is not None:
                    ns = [txt(a.child_by_field_name('name')) for a in _ancestors(n) if a.type == 'namespace_definition' and a.child_by_field_name('name') is not None]
                    fl, me = members(n.child_by_field_name('body'))
                    if fl or me: found.setdefault(txt(n.child_by_field_name('name')), []).append((ns[-1] if ns else '', fl, me))
    out = {}
    for name, lst in found.items():
        if len({json.dumps([a, b], sort_keys=True) for _, a, b in lst}) == 1: out[name] = dict(fields=lst[0][1], methods=lst[0][2])
        for ns, a, b in lst:
            if ns: out[ns + '::' + name] = dict(fields=a, methods=b)
    return out, sorted(enums), consts, {k: v for k, v in rets.items() if v in out}
def _ancestors(n):
    while n.parent is not None: n = n.parent; yield n
def members(body):
    fields, methods = {}, {}
    for m in body.named_children:
        if m.type == 'field_declaration':
            t = m.child_by_field_name('type')
            for d in m.children_by_field_name('declarator'):
                dd, dn = depth_of(t, d)
                if dn is None: continue
                if dn.type == 'function_declarator':
                    k = klass(txt(t)); nm = txt(dn.child_by_field_name('declarator'))
                    if k and dd == 0: methods[nm] = k
                elif dn.type in ('identifier', 'field_identifier') and klass(txt(t)): fields[txt(dn)] = [klass(txt(t)), dd]
        elif m.type in ('function_definition', 'declaration'):
            t = m.child_by_field_name('type'); d = m.child_by_field_name('declarator')
            if d is not None and d.type == 'function_declarator':
                k = klass(txt(t)); dd = depth_of(t, None)[0]
                if k and dd == 0 and '&' not in txt(d): methods[txt(d.child_by_field_name('declarator'))] = k
    return fields, methods
def main():
    roots = [a for a in sys.argv[1:] if os.path.isdir(a)]; out, enums, consts, rets = {}, set(), {}, {}
    for r in roots:
        o, e, c, rt = scan(r); out.update(o); enums |= set(e); consts.update(c); rets.update(rt)
    enums = sorted(enums)
    out['_enums'] = enums; out['_consts'] = consts; out['_returns'] = {k: v for k, v in rets.items() if v in out}
    path = next((a for a in sys.argv[1:] if a.endswith('.json')), None) or os.path.join(os.path.dirname(os.path.abspath(__file__)), 'field_types.json')
    json.dump(out, open(path, 'w'), indent=1, sort_keys=True); print(len([k for k in out if not k.startswith('_')]), 'structs', len(enums), 'enums', len(consts), 'constants ->', path)
if __name__ == "__main__": main()
