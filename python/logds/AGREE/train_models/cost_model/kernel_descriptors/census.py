#!/usr/bin/env python3
"""Trait census: which cost-relevant constructs actually occur in the C++ kernels, per function, and in which routes.
Every function_definition under --roots is parsed (tree-sitter); a trait is recorded with `hot` = inside a loop of that function.
Outputs results/census_v1.json (per function) and results/census_v1.md (per trait: functions, hot functions, routes reaching it,
kernels the route table prices vs unpriced; plus the callees that occur in loops and match NO trait = candidates for missing traits).
usage: /tmp/ts_env/bin/python census.py <repo root> """
import sys as _sys
_sys.path.insert(0, __file__.rsplit("/", 1)[0])
import route_table
import collections, json, os, re, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import extract as X
ROOT = sys.argv[1]; HERE = os.path.dirname(os.path.abspath(__file__))
ROOTS = ['src/computation_graph', 'include/logds/AGREE/computation_graph', 'include/logds/AGREE/grad_engine']
LOOP = X.LOOPS
table = route_table.load()
fn_routes = collections.defaultdict(set); priced = set()
for r, v in table['routes'].items():
    for lst in ('kernels', 'host', 'internal_helpers'):
        for k in v.get(lst, []): fn_routes[k.split('/')[-1]].add(r); (priced.add(k.split('/')[-1]) if lst == 'kernels' else None)
for k in table.get('internal_helpers', []): priced.add(k.split('/')[-1])
H = lambda s, *p: any(s.split('::')[-1].startswith(x) for x in p)
HWY = [  # (trait, matcher on the Highway op short name)
 ('SIMD_FMA',      lambda o: o in ('MulAdd', 'NegMulAdd', 'MulSub', 'Mul', 'Add', 'Sub', 'MulAddLower', 'WidenMulPairwiseAdd', 'ReorderWidenMulAccumulate')),
 ('SIMD_LOADSTORE', lambda o: o in ('Load', 'LoadU', 'Store', 'StoreU', 'LoadN', 'StoreN', 'LoadDup128', 'LoadNOr', 'BlendedStore')),
 ('SIMD_GATHER',   lambda o: 'Gather' in o), ('SIMD_SCATTER', lambda o: 'Scatter' in o),
 ('SIMD_MASKED',   lambda o: o in ('CompressStore', 'CompressBlendedStore', 'IfThenElse', 'IfThenElseZero', 'IfThenZeroElse', 'MaskedLoad', 'MaskedStore', 'FirstN', 'Compress', 'CountTrue', 'AllTrue', 'AllFalse', 'FindFirstTrue', 'LoadMaskBits', 'StoreMaskBits') or o.startswith('Mask')),
 ('SIMD_SHUFFLE_REDUCE', lambda o: o.startswith('Reduce') or o in ('SumOfLanes', 'Reverse', 'ConcatEven', 'ConcatOdd', 'InterleaveLower', 'InterleaveUpper', 'TableLookupBytes', 'TableLookupLanes', 'Shuffle1032', 'OddEven', 'DupEven', 'DupOdd', 'Broadcast', 'GetLane', 'ExtractLane', 'InsertLane', 'ShiftLeftLanes')),
 ('SIMD_DIV_SQRT_TRANSC', lambda o: o in ('Div', 'Sqrt', 'ApproximateReciprocal', 'Exp', 'Log', 'Tanh', 'Erf')),
 ('SIMD_CMP_MINMAX', lambda o: o in ('Min', 'Max', 'Abs', 'Eq', 'Lt', 'Le', 'Gt', 'Ge', 'Ne')),
 ('SIMD_INT_BIT',  lambda o: o in ('And', 'Or', 'Xor', 'ShiftRight', 'ShiftLeft', 'PopulationCount', 'Not', 'AndNot', 'BitCast', 'PromoteTo', 'DemoteTo', 'ConvertTo')),
 ('PREFETCH_NT',   lambda o: o in ('Prefetch', 'Stream', 'FlushCacheline', 'FlushStream')),
]
CALLS = [  # (trait, regex on the callee text)
 ('SCALAR_TRANSCENDENTAL', r'^(std::)?(exp|expf|log|logf|log1p|expm1|tanh|tanhf|pow|powf|sin|cos|erf|erff|lgamma)$'),
 ('SCALAR_SQRT_DIV',       r'^(std::)?(sqrt|sqrtf|rsqrt|cbrt|hypot|fma|fmaf)$'),
 ('SORT',                  r'(std::)?(sort|stable_sort|nth_element|partial_sort)$|radix|american_flag|lsd_|sort_pairs'),
 ('BINARY_SEARCH',         r'(lower_bound|upper_bound|binary_search|equal_range)$'),
 ('SCAN',                  r'(partial_sum|inclusive_scan|exclusive_scan|adjacent_difference)$'),
 ('BULK_COPY',             r'^(std::)?(memcpy|memmove|copy|copy_n|copy_backward|move)$'),
 ('BULK_FILL',             r'^(std::)?(memset|fill|fill_n)$|\.assign$'),
 ('DYN_GROW',              r'\.(push_back|emplace_back|insert|emplace|reserve|resize|shrink_to_fit|erase|clear)$|std::(make_unique|make_shared)'),
 ('ALLOC_UNINIT',          r'FloatBuf::uninitialised|NdVec::uninitialised|zeros_like_uninit|Coo::blank|aligned_alloc|\.allocate$|posix_memalign|operator new|^malloc$'),
 ('ALLOC_ZEROED',          r'FloatBuf::zeroed|NdVec::zeros$|calloc|FloatBuf::filled'),
 ('HASH_CONTAINER_OP',     r'\.(find|count|contains|try_emplace|at|lower_bound)$'),   # filtered by receiver type below
 ('HASH_COMPUTE',          r'hash|fnv|splitmix|mix64|xxh|combine'),
 ('BIT_INTRINSIC',         r'popcount|countr_zero|countl_zero|__builtin_(ctz|clz|popcount)|TrailingZeroCount|PopCount|has_single_bit|bit_width'),
 ('PREFETCH_NT',           r'prefetch|_mm_stream|_mm_clflush'),
 ('OPAQUE_LIB',            r'cblas_|^mkl_|sgemm|MKL_'),
 ('MINMAX_SCALAR',         r'^(std::)?(min|max|abs|fabs|fabsf|clamp|min_element|max_element|minmax)$'),
 ('CONVERSION',            r'from_dense|to_dense|densify|scatter_into_zeroed|to_coo|from_keys|from_triplets|finish_ingest|as_coo|build_csf|build_bitmaps|csr_of|csc_of|derived_view|\.csf$|csf_view|permuted|permute_fast|move_last|transposed|matricise|reshaped|rows_compact|drain'),
 ('FLOAT_BUF_OR_STRING',   r'std::to_string|std::format|snprintf|sprintf|std::string'),
]
TYPE_INT = re.compile(r'\b(u?int(8|16|32|64)_t|size_t|ptrdiff_t|int|long|unsigned|MKL_INT|Key|RouteKey)\b')
def fn_name(n):
    d = n.child_by_field_name('declarator')
    while d is not None and d.type in ('pointer_declarator', 'reference_declarator', 'parenthesized_declarator'): d = d.child_by_field_name('declarator') or (d.named_children[0] if d.named_children else None)
    if d is None: return None
    d = d.child_by_field_name('declarator') if d.type == 'function_declarator' else d
    return X.txt(d).split('::')[-1] if d is not None else None
def inloop(n, top):
    while n is not None and n != top:
        if n.type in LOOP: return True
        n = n.parent
    return False
def subs(n): return [c for c in X.walk(n) if c.type == 'subscript_expression']
def census(fn):
    body = fn.child_by_field_name('body'); T = collections.defaultdict(lambda: [0, 0]); callees_in_loop = collections.Counter(); matched_callees = set()
    if body is None: return T, callees_in_loop
    def add(t, n): T[t][0] += 1; T[t][1] += inloop(n, body)
    maptypes = set(m.group(1) for m in re.finditer(r'(?:unordered_map|unordered_set|std::map|std::set|std::multimap|std::list|std::deque)<[^;{}()]*?>\s*&?\s*(\w+)', X.txt(body)))
    loops = [c for c in X.walk(body) if c.type in LOOP]
    for n in X.walk(body):
        t = n.type
        if t == 'call_expression':
            c = X.callee(n); sc = X.short(c); hit = False
            if c.startswith(X.HWY_PREFIXES) or sc in X.LOAD_PTR or sc in X.STORE_PTR:
                for tr, f in HWY:
                    if f(sc): add(tr, n); hit = True
                if not hit: add('SIMD_OTHER', n); T['SIMD_OTHER'].append(sc) if False else None
                hit = True
            for tr, rx in CALLS:
                if re.search(rx, c, re.I if tr == 'HASH_COMPUTE' else 0):
                    if tr == 'HASH_CONTAINER_OP' and not any(re.match(r'\b' + re.escape(m) + r'\b', c) for m in maptypes): continue
                    add(tr, n); hit = True
            if re.search(r'\bstd::function\b', c): add('INDIRECT_CALL', n); hit = True
            if inloop(n, body) and not hit: callees_in_loop[c] += 1
            if hit: matched_callees.add(c)
        elif t == 'switch_statement': add('SWITCH_DISPATCH', n)
        elif t == 'if_statement' and inloop(n, body):
            # data-dependent branch inside a loop (innermost-loop branch = misprediction risk)
            l = n
            while l is not None and l.type not in LOOP: l = l.parent
            if l is not None and not any(c.type in LOOP for c in X.walk(l) if c is not l): add('LOOP_BRANCH', n)
        elif t == 'binary_expression':
            o = X.op_of(n)
            if o == '%': add('INT_MOD', n)
            elif o == '/' and (any(a.type == 'subscript_expression' for a in X.walk(n.parent)) and n.parent.type in ('subscript_expression', 'subscript_argument_list') or (n.parent.type in ('init_declarator',) and TYPE_INT.search(X.txt(n.parent.parent)[:40]))): add('INT_DIV', n)
            elif o in ('>>', '<<') and inloop(n, body): add('SHIFT_KEYDECODE', n)
        elif t == 'subscript_expression':
            ix = X.subscript_index(n)
            if ix is not None:
                inner = [s for s in subs(ix)]
                if inner:
                    dep = X.txt(n.parent.parent) if n.parent else ''
                    p = n.parent; lhs = p.type == 'assignment_expression' and p.child_by_field_name('left') == n
                    comp = lhs and X.op_of(p) not in ('=', '')
                    deeper = any(subs(s) and X.subscript_index(s) is not None and subs(X.subscript_index(s)) for s in inner)
                    if deeper: add('CHASE_DEPENDENT', n)
                    if comp: add('INDIRECT_RMW', n)
                    elif lhs: add('INDIRECT_SCATTER_WRITE', n)
                    else: add('INDIRECT_GATHER_READ', n)
                elif re.search(r'\*', X.txt(ix)) and re.search(r'[A-Za-z_]\w*\s*\*\s*[A-Za-z_]', X.txt(ix)): add('STRIDED_INDEX', n)
        elif t == 'update_expression' or (t == 'assignment_expression' and X.op_of(n) in ('+=', '-=')):
            pass
        elif t == 'declaration' and 'thread_local' in X.txt(n)[:40]: add('TLS_WORKSPACE', n)
    for l in loops:
        s = X.txt(l)
        if l.type in ('while_statement', 'do_statement'):
            if re.search(r'&=\s*\w+\s*-\s*1|countr_zero|TrailingZero|__builtin_ctz', s): add('BITMAP_SCAN', l)
            if re.search(r'&&', X.txt(l.child_by_field_name('condition') or l)) and len(re.findall(r'\+\+', s)) >= 2 and re.search(r'<|>', X.txt(l.child_by_field_name('condition') or l)): add('MERGE_TWO_POINTER', l)
            if re.search(r'\[\s*\w+\s*\]\s*(\+\+|\+= *1)|\+\+\s*\w+\[', s) and re.search(r'==|>=', s) and re.search(r'= *0\b', s): add('ODOMETER', l)
        else:
            if re.search(r'\[\s*\w+\s*\]\s*(\+\+|\+= *1)|\+\+\s*\w+\[', s) and re.search(r'==|>=', s) and re.search(r'\]\s*= *0\b', s): add('ODOMETER', l)
            b = l.child_by_field_name('condition')
            if b is not None and re.search(r'<=?\s*(\d+|k[A-Z]\w*)\s*;?$', X.txt(b).strip()) and not any(c.type in LOOP for c in X.walk(l) if c is not l): add('SHORT_FIXED_LOOP', l)
        if re.search(r'(\w+)\s*\[\s*\w+\s*\+\s*1\s*\]\s*=\s*\1\s*\[\s*\w+\s*\]\s*\+|\w+\s*\+=\s*\w+\[|\b(run|acc|cum|off|offset|pos)\w*\s*\+=\s*\w+', s) and X.txt(l).count('\n') < 12: add('SCAN_RUNNING_SUM', l)
    # unmatched: no trait of the body at all -> plain scalar loop code
    if loops and not T: T['SCALAR_ONLY_LOOPS'][0] = len(loops); T['SCALAR_ONLY_LOOPS'][1] = len(loops)
    return T, callees_in_loop
out = []; unk = collections.Counter(); unk_fn = collections.defaultdict(set)
for r in ROOTS:
    for dp, _, fs in os.walk(os.path.join(ROOT, r)):
        for f in sorted(fs):
            if not f.endswith(('.cpp', '.hpp')): continue
            p = os.path.join(dp, f); src = X.preprocess(open(p, errors='ignore').read()); tree = X.PARSER.parse(src.encode())
            for n in X.walk(tree.root_node):
                if n.type != 'function_definition': continue
                name = fn_name(n)
                if not name: continue
                T, cil = census(n)
                key = f + '::' + name; rel = os.path.relpath(p, ROOT)
                out.append(dict(key=key, file=rel, group='kernels' if '/kernels/' in rel else 'outside', line=n.start_point[0] + 1, loops=sum(1 for c in X.walk(n) if c.type in LOOP),
                                calls=sorted(set(X.short(X.callee(c)).split('.')[-1].split('->')[-1] for c in X.walk(n) if c.type == 'call_expression')), traits={k: v for k, v in T.items()}, routes=sorted(fn_routes.get(key, [])), priced=key in priced))
                for c, k in cil.items(): unk[c] += k; unk_fn[c].add(key)
json.dump(out, open(os.path.join(HERE, 'results/census_v1.json'), 'w'), indent=1)
# ---- report
traits = collections.OrderedDict()
for o in out:
    for t, (n, h) in o['traits'].items():
        d = traits.setdefault(t, dict(fns=[], hot=[], sites=0, hotsites=0)); d['fns'].append(o); d['sites'] += n; d['hotsites'] += h
        if h: d['hot'].append(o)
md = ['# Trait census (tree-sitter, %d functions parsed; kernels = %d, outside = %d)\n' % (len(out), sum(o['group'] == 'kernels' for o in out), sum(o['group'] == 'outside' for o in out)),
      '`hot` = site inside a loop of the function. `routes` = registered algorithm routes whose table entry lists a function with the trait (kernels / host / internal helpers); planner routes reach the same kernels through `planner_strategies` and are not counted here.\n',
      '| trait | fns (kernels / outside) | hot fns (kernels / outside) | sites (hot) | routes reaching | kernels the table prices | example hot functions |', '|---|---|---|---|---|---|---|']
for t, d in sorted(traits.items(), key=lambda kv: -len(kv[1]['hot'])):
    k = lambda L, g: sum(o['group'] == g for o in L)
    rts = set(r for o in d['hot'] for r in o['routes'])
    md.append('| %s | %d / %d | %d / %d | %d (%d) | %d | %d | %s |' % (t, k(d['fns'], 'kernels'), k(d['fns'], 'outside'), k(d['hot'], 'kernels'), k(d['hot'], 'outside'), d['sites'], d['hotsites'], len(rts), sum(o['priced'] for o in d['hot']), ', '.join(o['key'] for o in d['hot'][:3])))
md.append('\n## Callees inside loops that match no trait (candidates for missing traits)\n\n| callee | sites in loops | functions | example |\n|---|---|---|---|')
for c, k in unk.most_common(45): md.append('| `%s` | %d | %d | %s |' % (c[:60], k, len(unk_fn[c]), sorted(unk_fn[c])[0]))
open(os.path.join(HERE, 'results/census_v1.md'), 'w').write('\n'.join(md) + '\n')
print('\n'.join(md[:60]))
