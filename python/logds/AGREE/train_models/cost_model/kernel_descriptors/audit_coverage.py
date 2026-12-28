"""Static coverage audit of the cost model: for every function of the extracted sources (kernels/ root + the planner / dense-einsum / operand-conversion files outside it), classify
  (1) its ALLOCATION sites by allocator class, (2) its calls into REPRESENTATION CONVERSIONS, (3) its OPAQUE library calls (MKL sparse / cblas_sgemm), and attribute them to the registered routes through route_kernels.json.
usage: audit_coverage.py <d_kernels.json> <d_outside.json> <repo root> <out.md>      (descriptors give each function's start line; a site belongs to the last function that starts before it)"""
import sys as _sys
_sys.path.insert(0, __file__.rsplit("/", 1)[0])
import route_table
import bisect, collections, json, os, re, sys
kd, od, root, out = json.load(open(sys.argv[1])), json.load(open(sys.argv[2])), sys.argv[3], sys.argv[4]
HERE = os.path.dirname(os.path.abspath(__file__)); table = route_table.load()
ALLOC = collections.OrderedDict([
    ('uninit_heap',  r'FloatBuf::uninitialised|NdVec::uninitialised|NdVec::zeros_like_uninit|Coo::blank|\.allocate\(|aligned_alloc|AlignedVec<[^>]*>\s+\w+\s*[\(\{]'),
    ('zeroed_lazy',  r'FloatBuf::zeroed|NdVec::zeros|calloc|FloatBuf::filled'),
    ('vector_init',  r'std::vector<[^;(){}]*>\s+\w+\s*[\(\{][^;]*[,\)]|std::vector<[^;(){}]*>\s*\([^)]+\)|\.assign\(|\.resize\('),
    ('vector_grow',  r'\.push_back\(|\.emplace_back\(|\.reserve\('),
    ('thread_local', r'thread_local'),
    ('mmap_huge',    r'mmap\(|madvise|posix_memalign|MADV_HUGEPAGE'),
])
CONV = collections.OrderedDict([
    ('dense<->coo',   r'from_dense|to_dense|densify|scatter_into_zeroed|to_coo|from_keys|from_triplets|finish_ingest|as_coo'),
    ('coo->csf/csr/csc', r'\.csf\(|csf_view|build_csf|build_bitmaps|csr_of|csc_of|derived_view|reorder\(|lsd_radix|american_flag|sort_pairs|std::sort|stable_sort'),
    ('axis permute',   r'permuted\(|permute_fast|move_last|transposed\(|matricise|\.reshaped\('),
    ('rowsparse',      r'rows_compact|RowSparse|chain_rows_sparse'),
    ('stream drain',   r'drain\(|JoinStream'),
])
OPAQUE = re.compile(r'cblas_sgemm|mkl_sparse_\w+|\bsgemm\(|\bmkl_\w+_kernel|MKL_INT')
files = {}
def src(path):
    if path not in files:
        for base in (root, os.path.join(root, 'src'), '/tmp/outx'):
            p = os.path.join(base, path)
            if os.path.exists(p): files[path] = open(p, errors='ignore').read().split('\n'); break
        else: files[path] = []
    return files[path]
def full(f):
    p = f['file']; return p if os.path.isabs(p) else p
rows = []
for tag, ds in (('kernels', kd), ('outside', od)):
    byfile = collections.defaultdict(list)
    for f in ds: byfile[f['file']].append(f)
    for fl, fs in byfile.items():
        lines = None
        for cand in (fl, os.path.join(root, fl), os.path.join(root, 'kernels', fl), os.path.join(root, 'src', fl)):
            if os.path.exists(cand): lines = open(cand, errors='ignore').read().split('\n'); break
        if lines is None:
            m = [p for p in (os.path.join('/tmp/outx', os.path.basename(fl)),) if os.path.exists(p)]
            if m: lines = open(m[0], errors='ignore').read().split('\n')
        if lines is None: continue
        fs.sort(key=lambda f: f['line']); starts = [f['line'] for f in fs]; acc = {id(f): dict(alloc=collections.Counter(), conv=collections.Counter(), opaque=0) for f in fs}
        for i, l in enumerate(lines, 1):
            s = l.split('//')[0]
            if not s.strip(): continue
            k = bisect.bisect_right(starts, i) - 1
            if k < 0: continue
            a = acc[id(fs[k])]
            for c, rx in ALLOC.items():
                if re.search(rx, s): a['alloc'][c] += 1
            for c, rx in CONV.items():
                if re.search(rx, s): a['conv'][c] += 1
            if OPAQUE.search(s): a['opaque'] += 1
        for f in fs: rows.append(dict(tag=tag, key=os.path.basename(f['file']) + '::' + f['function'], file=f['file'], **acc[id(f)], loops=len(f['loops'])))
byk = {r['key']: r for r in rows}
def kfull(k): return k.split('/')[-1]
md = ['# Coverage audit (static)\n']
tot = collections.Counter(r['tag'] for r in rows); md.append('Functions analysed: ' + ', '.join('%s %d' % kv for kv in tot.items()) + '\n')
md.append('\n## Allocation sites by class (all analysed functions)\n')
ac = collections.Counter(); cc = collections.Counter()
for r in rows: ac.update(r['alloc']); cc.update(r['conv'])
md.append('| class | sites |\n|---|---|\n' + ''.join('| %s | %d |\n' % kv for kv in ac.most_common()))
md.append('\n## Representation-conversion call sites\n| kind | sites |\n|---|---|\n' + ''.join('| %s | %d |\n' % kv for kv in cc.most_common()))
md.append('\n## Per route: functions it executes (route table), their allocation classes, conversions, opaque calls\n| route | kernels | host | alloc classes (sites) | conversions | opaque |\n|---|---|---|---|---|---|\n')
def lookup(k):
    b = kfull(k); return byk.get(b)
for rt, v in table['routes'].items():
    al = collections.Counter(); cv = collections.Counter(); op = 0
    for k in v.get('kernels', []) + v.get('host', []):
        r = lookup(k)
        if r: al.update(r['alloc']); cv.update(r['conv']); op += r['opaque']
    md.append('| %s | %s | %s | %s | %s | %s |\n' % (rt, ', '.join(kfull(k) for k in v.get('kernels', [])) or '-', ', '.join(kfull(k) for k in v.get('host', [])) or '-', ', '.join('%s %d' % kv for kv in al.items()) or '-', ', '.join('%s %d' % kv for kv in cv.items()) or '-', ', '.join(v.get('opaque', [])) or ('calls %d' % op if op else '-')))

# ---------------------------------------------------------------- reachability: route entry point -> transitive callees (names resolved against the analysed functions; same-file match preferred, ambiguous cross-file names are skipped)
ENTRY = {'tspmm': ['run_tspmm'], 'batched.own.stream': ['run_batched_stream'], 'batched.mkl.stream': ['run_batched_stream'], 'batched': ['run_batched'], 'star': ['run_star'], 'outer.emit': ['einsum_outer'], 'outer.dense': ['einsum_outer_dense'],
         'spgemm': ['einsum_spgemm'], 'rows.chain': ['einsum_rows'], 'chainsp': ['run_chainsp'], 'dfused': ['run_dfstar'], 'tape': ['run_tape'], 'ndvec': ['run_ndvec'], 'stream.auto': ['run_stream'], 'sddmm': ['einsum_at_pattern_impl'], 'plan.': ['run_auto'], 'legacy.': ['run_auto']}
allf = [f for f in kd + od]; byname = collections.defaultdict(list)
for f in allf: byname[f['function']].append(f); byname[f['function'].split('::')[-1]].append(f)
rowof = {(r['file'], r['key']): r for r in rows}; keyrow = {}
for r in rows: keyrow.setdefault((r['file'], r['key'].split('::', 1)[1]), r)
def resolve(name, cur):
    c = byname.get(name) or byname.get(name.split('::')[-1]) or []
    same = [g for g in c if g['file'] == cur['file']]
    return same or (c if len({g['file'] for g in c}) == 1 else [])
def closure(entries, depth=5):
    seen = {}; front = [(f, 0) for e in entries for f in byname.get(e, [])]
    while front:
        f, d = front.pop()
        k = (f['file'], f['function'], f['line'])
        if k in seen or d > depth: continue
        seen[k] = f
        for n in f['calls']:
            for g in resolve(n, f): front.append((g, d + 1))
    return list(seen.values())
priced = set()
for v in table['routes'].values(): priced.update(kfull(k) for k in v.get('kernels', []))
for k in ('internal_helpers', 'integer_kernels', 'loop_priced'): priced.update(kfull(x) for x in table.get(k, []))
priced.update(kfull(x['callee']) if isinstance(x, dict) and 'callee' in x else '' for x in table.get('inline', {}).values() if isinstance(x, dict))
def stats(entries):
    cl = closure(entries); al = collections.Counter(); cv = collections.Counter(); op = 0; loopy = []; unp = []
    for f in cl:
        r = keyrow.get((f['file'], f['function']))
        if r: al.update(r['alloc']); cv.update(r['conv']); op += r['opaque']
        if f['loops']:
            loopy.append(f); key = os.path.basename(f['file']) + '::' + f['function']
            if key not in priced and not any(x.endswith(key.split('::')[-1]) and os.path.basename(x).startswith(os.path.basename(f['file']).split('.')[0]) for x in priced): unp.append(key)
    return dict(n=len(cl), loopy=len(loopy), unpriced=sorted(set(unp)), alloc=al, conv=cv, opaque=op)
md.append('\n## Reachability (transitive callees from each route family entry; over-approximate: name-resolved)\n| route family | entry | reachable fns | with loops | loop-bearing NOT priced/declared | alloc classes | conversions | opaque sites |\n|---|---|---|---|---|---|---|---|\n')
fam = {}
for r in list(table['routes']) + ['plan.x', 'legacy.x']:
    k = next((e for e in sorted(ENTRY, key=len, reverse=True) if r.startswith(e)), None)
    if k: fam.setdefault(k, []).append(r)
for k, rs in fam.items():
    st = stats(ENTRY[k]); md.append('| %s (%d routes) | %s | %d | %d | %d: %s | %s | %s | %d |\n' % (k, len(rs), ', '.join(ENTRY[k]), st['n'], st['loopy'], len(st['unpriced']), ', '.join(st['unpriced'][:8]) + (' ...' if len(st['unpriced']) > 8 else ''), ', '.join('%s %d' % kv for kv in st['alloc'].items()) or '-', ', '.join('%s %d' % kv for kv in st['conv'].items()) or '-', st['opaque']))
md.append('\n## Functions OUTSIDE the descriptor root, with loops, allocation sites or conversions (planner, dense einsum, operand builders)\n| function | loops | alloc | conv | opaque |\n|---|---|---|---|---|\n')
for r in sorted((r for r in rows if r['tag'] == 'outside' and (r['loops'] or r['alloc'] or r['conv'])), key=lambda r: -(r['loops'] + sum(r['alloc'].values()))):
    md.append('| %s | %d | %s | %s | %s |\n' % (r['key'], r['loops'], ', '.join('%s %d' % kv for kv in r['alloc'].items()) or '-', ', '.join('%s %d' % kv for kv in r['conv'].items()) or '-', r['opaque'] or '-'))
open(out, 'w').write(''.join(md)); print(''.join(md[:4])); print('written', out, len(rows), 'functions')
