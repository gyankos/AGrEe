#!/usr/bin/env python3
"""From kernel descriptors (extract.py) to cost-model quantities, in NORMALISED parameter names.
  canonical(desc, roles)  -> FLOPs expression with every size symbol renamed to its role (N, nnz, rows, row_nnz, lanes ...), and the symbols that have no role
  evaluate(expr, env)     -> number, given values of the canonical symbols (e.g. {'N': 128, 'rows': 1000, 'row_nnz': 20, 'lanes': 16})
CLI:  python features.py descriptors.json [param_roles.json]    prints the coverage (functions whose FLOPs are fully expressed in canonical symbols) and the most frequent unresolved symbols.
No tree-sitter needed."""
import json, os, re, sys
from collections import Counter

HERE = os.path.dirname(os.path.abspath(__file__))
IGNORE = {'static_cast', 'reinterpret_cast', 'std', 'size_t', 'int64_t', 'uint64_t', 'uint32_t', 'int32_t', 'int', 'double', 'float', 'unsigned', 'min', 'max', 'log2', 'exp', 'sqrt'}


def clean(expr):
    e = re.sub(r'static_cast<[^<>]*>', '', expr); e = re.sub(r'std::size_t\{(\d+)\}', r'\1', e); e = re.sub(r'(?:std::)?(?:u?int\d+_t|size_t)', '', e)
    return e


def symbols(expr): return [s for s in dict.fromkeys(re.findall(r'(?<![\w.>])([A-Za-z_]\w*)(?!\w*\()', clean(expr))) if s not in IGNORE]


def canonical(desc, roles, expr=None):
    key = f"{desc['file']}::{desc['function']}"; fr = roles['functions'].get(key, {}); dflt = roles['defaults_by_name']
    e = clean(desc['flops_expr'] if expr is None else expr)
    for k, role in fr.items():                                  # expression patterns first: (e1)-(e0) -> row_nnz
        if k.startswith('expr:'): e = e.replace(k[5:], role)
    sym = symbols(e); out = {}; unresolved = []
    for s in sym:
        r = fr.get(s) or dflt.get(s)
        if r: out[s] = r
        elif s in roles['vocabulary']: out[s] = s              # already canonical (row_nnz, lanes)
        else: unresolved.append(s)
    ce = e
    for s, r in sorted(out.items(), key=lambda kv: -len(kv[0])): ce = re.sub(rf'(?<![\w.>]){re.escape(s)}(?!\w)', r, ce)
    return dict(flops=ce, resolved=sorted(set(out.values())), unresolved=unresolved)


def evaluate(expr, env):
    ns = {k: float(v) for k, v in env.items()}
    return float(eval(expr, {'__builtins__': {}, 'min': min, 'max': max}, ns))   # expr is produced by extract.py (not user input)


def route_flops(route, desc, roles, table, env):
    """FLOPs a route's kernels execute for the canonical sizes in env (N, nnz, rows, lanes, ...): sum over table['routes'][route]['kernels'].
    Returns None when the route has no priced kernel (opaque / host-only) or a needed symbol is missing from env."""
    e = table['routes'].get(route)
    if not e or not e.get('kernels'): return None
    idx = {f"{d['file']}::{d['function']}": d for d in desc}; tot = 0.0
    for k in e['kernels']:
        ov = table.get('flops_override', {}).get(k)
        c = dict(flops=ov) if ov else canonical(idx[k], roles)
        try: tot += evaluate(c['flops'], env)
        except NameError: return None
    return tot


def main():
    desc = json.load(open(sys.argv[1])); roles = json.load(open(sys.argv[2] if len(sys.argv) > 2 else os.path.join(HERE, 'param_roles.json')))
    withf = [d for d in desc if d['flops_expr'] != '0']; full = 0; cnt = Counter(); host = 0
    for d in list(withf):
        if roles['functions'].get(f"{d['file']}::{d['function']}", {}).get('_host'): host += 1; withf.remove(d)
    for d in withf:
        c = canonical(d, roles)
        if not c['unresolved']: full += 1
        cnt.update(c['unresolved'])
    print(f'{len(desc)} functions; {host} host-side (planner/probe/bookkeeping, excluded); {len(withf)} kernels with floating-point work; {full} fully expressed in canonical symbols; {len(withf) - full} have unresolved symbols')
    print('most frequent unresolved symbols (to annotate in param_roles.json):', ', '.join(f'{k}({v})' for k, v in cnt.most_common(25)))


if __name__ == '__main__': main()
