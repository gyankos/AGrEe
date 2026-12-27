#!/usr/bin/env python3
"""Call recorder: which kernels every registered algorithm runs, and with what sizes - read off the running C++ program, not written by hand.
  1. tree-sitter: the free functions declared in the kernel headers (signature), their definitions (extract.py: parameters, local aliases, loops), struct fields (gen_field_types.py)
  2. this file writes BUILD/kernel_calls.cpp (a wrapper per kernel that records its arguments) and BUILD/kernel_calls.cmake (links them with -Wl,--wrap into a second copy of tune_routes: tune_routes_calls)
  3. build, then `tune_routes_calls calls`: every algorithm of algorithm_entries() runs on its witness scaled to each operand size
  4. OUT/kernel_calls.json: route -> kernels (descriptor keys), and per (route, case) the recorded calls
  5. with --time: the SAME cases timed by the ordinary tune_routes (no wrappers) on the timing core -> OUT/timed.csv
No kernel or algorithm source is modified. Not seen: calls inside one source file (the linker cannot wrap them), templates, and library calls.
Sizes recorded per call: scalar parameters, integer fields of struct parameters, and for a row-pointer array P read as P[i], P[i+1] over i < M the total P[M] - P[0].
usage: record.py --build BUILD --out DIR [--bytes 32768,524288,8388608,67108864] [--routes a,b] [--time] [--core N] [--reps 5] [--quick]"""
import argparse, collections, json, os, re, subprocess, sys
HERE = os.path.dirname(os.path.abspath(__file__)); KD = os.path.dirname(HERE); sys.path.insert(0, KD)
import extract as X
import gen_field_types as G

ROOT = KD
while ROOT != os.path.dirname(ROOT) and not os.path.isdir(os.path.join(ROOT, 'src', 'computation_graph')): ROOT = os.path.dirname(ROOT)
KERNELS = 'computation_graph/components/nodes/ForeSum/kernels'
HDR = os.path.join(ROOT, 'include', 'logds', 'AGREE', KERNELS); SRC = os.path.join(ROOT, 'src', KERNELS)
SCALAR = re.compile(r'^(std::)?(size_t|u?int(8|16|32|64)_t|int|unsigned|long|bool|float|double)$')


def declarations(path):
    """free, non-template functions declared (not defined) in a header: dict(ns, name, ret, params=[(type text, name)])"""
    tree = X.PARSER.parse(X.preprocess(open(path, encoding='utf-8').read()).encode()); out = []

    def visit(n, ns):
        if n.type in ('struct_specifier', 'class_specifier', 'template_declaration', 'function_definition'): return
        if n.type == 'namespace_definition':
            name = X.txt(n.child_by_field_name('name'))
            for c in n.children: visit(c, ns + [name] if name else ns)
            return
        if n.type == 'declaration':
            d = n.child_by_field_name('declarator'); ref = ''
            while d is not None and d.type in ('pointer_declarator', 'reference_declarator'): ref += '*' if d.type == 'pointer_declarator' else '&'; d = d.named_children[-1]
            if d is not None and d.type == 'function_declarator':
                params = []
                for p in d.child_by_field_name('parameters').named_children:
                    text = X.txt(p).split('=')[0].strip(); m = re.match(r'^(.*?)([A-Za-z_]\w*)$', text, re.S)
                    if not m or not m.group(1).strip(): params.append((text, f'a{len(params)}'))
                    else: params.append((m.group(1).strip(), m.group(2)))
                head = X.txt(n)[:d.start_byte - n.start_byte].strip()
                out.append(dict(ns=ns, name=X.txt(d.child_by_field_name('declarator')), ret=head, params=params))
            return
        for c in n.children: visit(c, ns)
    visit(tree.root_node, []); return out


def descriptors():
    out = {}
    for sub, _, files in os.walk(SRC):
        for f in sorted(files):
            if f.endswith(('.cpp', '.hpp')):
                rel = os.path.relpath(os.path.join(sub, f), SRC)
                for d in X.extract_file(os.path.join(sub, f), rel): out.setdefault((rel[:-4], d['function'].split('::')[-1].lower().replace('_', '')), []).append(d)
    return out


def row_totals(desc):
    """(pointer parameter index, count expression) for row-pointer arrays: two locals P[i] and P[i+1] where i is a loop variable bounded by the parameter M"""
    names = [p['name'] for p in desc['params']]; out = []
    for ptr, p in enumerate(desc['params']):
        if not p['pointer']: continue
        found = [m.group(1) for v in desc.get('locals', {}).values() if (m := re.fullmatch(rf"{p['name']}\[(\w+)\]", v))]
        for i in found:
            bound = next((l['bound'] for l in desc['loops'] if l['var'] == i), None)
            if bound in names and f"{p['name']}[{i}+1]" in desc['locals'].values(): out.append((ptr, names.index(bound))); break
    return out


def symbols(build):
    """demangled 'ns::name(types)' -> mangled, of the global functions in the built library"""
    lib = os.path.join(build, 'liblogds_agree.a')
    run = lambda *a: subprocess.run(['nm', '-p', '--defined-only', *a, lib], capture_output=True, text=True, check=True).stdout.splitlines()
    raw, dem = run(), run('-C')
    return {d.split(' T ', 1)[1]: r.split(' T ', 1)[1] for r, d in zip(raw, dem) if ' T ' in r}


def kernels(build):
    structs = G.scan(os.path.join(ROOT, 'include'))[0]; desc = descriptors(); sym = symbols(build); out = []; skipped = []
    for sub, _, files in os.walk(HDR):
        for f in sorted(files):
            if not f.endswith('.hpp'): continue
            path = os.path.join(sub, f); stem = os.path.relpath(path, HDR)[:-4]
            for d in declarations(path):
                if not any('*' in t for t, _ in d['params']): continue                      # computational kernels work on raw arrays
                q = '::'.join(d['ns'] + [d['name']]); hits = [m for s, m in sym.items() if s.startswith(q + '(') and s[len(q) + 1:-1].count(',') == len(d['params']) - 1]
                if len(hits) != 1: skipped.append(f'{q}: {len(hits)} symbols'); continue
                defs = desc.get((stem, d['name'].lower().replace('_', '')), [])
                inner = next((x for x in sorted(defs, key=lambda x: -x['n_loops']) if len(x['params']) == len(d['params'])), None)
                key = f"{stem}.cpp::{inner['function'] if inner else d['name']}"
                fields = []
                for i, (t, n) in enumerate(d['params']):
                    bare = re.sub(r'\bconst\b|&', '', t).strip()
                    if SCALAR.match(bare): fields.append((n, n))
                    elif '*' not in t and '<' not in bare:
                        s = structs.get('::'.join(bare.split('::')[-2:])) or structs.get(bare.split('::')[-1])
                        if s: fields += [(f'{n}.{k}', f'field:{n}:{k}') for k, (c, depth) in s['fields'].items() if c == 'int' and depth == 0 and not k.endswith('_')]   # name_ = private member
                for ptr, bound in row_totals(inner) if inner else []:
                    n, m = d['params'][ptr][1], d['params'][bound][1]; fields.append((f'total({n})', f'({m} ? {n}[{m}] - {n}[0] : 0)'))
                out.append(dict(d, symbol=hits[0], header=os.path.relpath(path, os.path.join(ROOT, 'include')), key=key, fields=fields))
    return out, skipped


def value(expr):
    if not expr.startswith('field:'): return f'static_cast<double>({expr})'
    _, obj, field = expr.split(':')                       # a generic lambda: a private field fails the requirement instead of the compilation
    return f'[](const auto& o) -> double {{ if constexpr (requires {{ o.{field}; }}) return static_cast<double>(o.{field}); else return NAN; }}({obj})'


def emit(ks, build):
    cpp = ['// written by probegen/record.py - do not edit', '#include <cmath>', '#include <cstddef>', '#include <cstdint>', '#include <cstdio>', '#include <cstdlib>', '#include <mutex>']
    cpp += [f'#include "{h}"' for h in sorted({k['header'] for k in ks})]
    cpp += ['static void logds_record(const char* kernel, const char* const* names, const double* values, int n) {',
            '    const char* ctx = std::getenv("LOGDS_CALL_CONTEXT"); const char* path = std::getenv("LOGDS_KERNEL_CALLS"); if (!ctx || !path) return;',
            '    static std::mutex mu; std::lock_guard<std::mutex> lock(mu); static FILE* f = std::fopen(path, "a"); if (!f) return;',
            '    std::fprintf(f, "%s\\t%s", ctx, kernel); for (int i = 0; i < n; ++i) if (!std::isnan(values[i])) std::fprintf(f, "\\t%s=%.17g", names[i], values[i]); std::fputc(\'\\n\', f); std::fflush(f);   // the case process leaves with _exit', '}']
    for i, k in enumerate(ks):
        sig = ', '.join(f'{t} {n}' for t, n in k['params']); args = ', '.join(n for _, n in k['params']); names = ', '.join(f'"{n}"' for n, _ in k['fields']) or '""'; vals = ', '.join(value(e) for _, e in k['fields']) or '0.0'
        cpp += [f"namespace {'::'.join(k['ns'])} {{", f'{k["ret"]} logds_real_{i}({sig}) __asm__("__real_{k["symbol"]}");', f'{k["ret"]} logds_wrap_{i}({sig}) __asm__("__wrap_{k["symbol"]}");',
                f'{k["ret"]} logds_wrap_{i}({sig}) {{ const char* const names[] = {{{names}}}; const double values[] = {{{vals}}}; logds_record("{k["key"]}", names, values, {len(k["fields"])}); return logds_real_{i}({args}); }}', '}']
    src = os.path.join(build, 'kernel_calls.cpp'); open(src, 'w').write('\n'.join(cpp) + '\n')
    cm = ['# written by probegen/record.py', 'if(LOGDS_BUILD_EXAMPLES)', f'  add_executable(tune_routes_calls EXCLUDE_FROM_ALL src/examples/tune_routes.cpp "{src}")', '  target_link_libraries(tune_routes_calls PRIVATE logds_agree)',
          '  logds_apply_cxx_standard(tune_routes_calls)', '  target_link_options(tune_routes_calls PRIVATE'] + [f'    "-Wl,--wrap={k["symbol"]}"' for k in ks] + ['  )', 'endif()']
    open(os.path.join(build, 'kernel_calls.cmake'), 'w').write('\n'.join(cm) + '\n')


def cmake(build, *target):
    tool = [sys.executable, os.path.join(ROOT, 'scripts', 'toolchain.py'), 'run', '--']
    subprocess.run([*tool, 'cmake', '--build', build, '--target', *target], cwd=ROOT, check=True)


def collect(out, raw, cases):
    """route -> kernels, and the calls of every (route, case)"""
    counts = collections.defaultdict(collections.Counter)                       # identical calls are kept once, with their number
    for line in open(raw) if os.path.exists(raw) else []:
        route, case, call = line.rstrip('\n').split('\t', 2)
        counts[(route, case)][call] += 1
    calls = {key: [dict(kernel=k, count=n, sizes={a: float(v) for a, v in (x.split('=', 1) for x in kv if x)}) for (k, *kv), n in ((c.split('\t'), n) for c, n in cs.items())] for key, cs in counts.items()}
    rows = [json.loads(l) for l in open(cases)]
    routes = {r['route']: dict(kernels=[]) for r in rows}
    for (route, _), cs in calls.items(): routes[route]['kernels'] = sorted(set(routes[route]['kernels']) | {c['kernel'] for c in cs})
    for r in rows: r['calls'] = calls.get((r['route'], r['case']), [])
    json.dump(dict(schema='agree.kernel_calls/1', routes=routes, cases=rows), open(out, 'w'), indent=1)
    return routes, rows


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--build', required=True); ap.add_argument('--out', required=True)
    ap.add_argument('--bytes', default=''); ap.add_argument('--routes', default='')
    ap.add_argument('--time', action='store_true'); ap.add_argument('--core'); ap.add_argument('--reps', type=int, default=0); ap.add_argument('--quick', action='store_true'); a = ap.parse_args()
    a.bytes = a.bytes or ('32768,524288' if a.quick else '32768,524288,8388608,67108864'); a.reps = a.reps or (1 if a.quick else 5)
    build = os.path.abspath(a.build); out = os.path.abspath(a.out); os.makedirs(out, exist_ok=True)
    cmake(build, 'logds_agree')                                                    # the symbols to wrap are read off the library as it is built now
    ks, skipped = kernels(build); emit(ks, build)
    print(f'{len(ks)} kernels wrapped' + (f'; not wrapped: {"; ".join(skipped)}' if skipped else ''), flush=True)
    subprocess.run([sys.executable, os.path.join(ROOT, 'scripts', 'toolchain.py'), 'run', '--', 'cmake', '-S', str(ROOT), '-B', build], cwd=ROOT, check=True, stdout=subprocess.DEVNULL)
    cmake(build, 'tune_routes_calls', 'tune_routes')
    raw = os.path.join(out, 'kernel_calls.tsv'); cases = os.path.join(out, 'kernel_cases.jsonl')
    if os.path.exists(raw): os.remove(raw)
    subprocess.run([os.path.join(build, 'tune_routes_calls'), 'calls', cases, '--bytes', a.bytes, *(['--routes', a.routes] if a.routes else [])], check=True, env={**os.environ, 'LOGDS_KERNEL_CALLS': raw, 'OMP_NUM_THREADS': '1', 'MKL_NUM_THREADS': '1'}, timeout=1800)
    routes, rows = collect(os.path.join(out, 'kernel_calls.json'), raw, cases)
    seen = sum(bool(v['kernels']) for v in routes.values())
    print(f'{len(routes)} algorithms, {seen} with recorded kernels, {len({k for v in routes.values() for k in v["kernels"]})} distinct kernels, {len(rows)} cases -> {out}/kernel_calls.json')
    for name, v in sorted(routes.items()): print(f'  {name:34s} {", ".join(k.split("/")[-1] for k in v["kernels"]) or "-"}')
    if a.time:
        import timing_core as tc
        table = os.path.join(out, 'timed.csv')
        if os.path.exists(table): os.remove(table)
        print(f'timing the same cases on cpu {tc.cpu(a.core)} -> {table}', flush=True)
        subprocess.run([*tc.prefix(a.core), os.path.join(build, 'tune_routes'), 'sized', table, '--bytes', a.bytes, '--reps', str(a.reps), *(['--routes', a.routes] if a.routes else [])], check=True,
                       env={**os.environ, 'OMP_NUM_THREADS': '1', 'MKL_NUM_THREADS': '1'})


if __name__ == '__main__': main()
