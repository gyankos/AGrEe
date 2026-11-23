"""Call sites with their loop context, from tree-sitter (reuses the descriptor extractor's parser and loop reader).
site = dict(callee, short, args [normalised text], loops [(var, init, bound, step)] outermost first, line)"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import extract as X


def sites_of(fn):
    out = []; F = X.Func(fn)

    sib = {}                                                           # (parent loop path, variable) -> step of the previous sibling loop driving it (`for (; e + 4 <= n; e += 4)` then `for (; e < n; ++e)`)

    def visit(n, loops):
        if n.type in X.LOOPS:
            kind, var, init, bound, step, _ = X.loop_info(n)
            path = tuple(l[:4] for l in loops); carry = sib.get((path, var), '') if (kind == 'for' and var and not init) else ''
            if var and step: sib[(path, var)] = step
            loops = loops + [(var, init, bound, step or '1', carry)]
            for c in n.children:
                visit(c, loops)
            return
        if n.type == 'call_expression':
            args = n.child_by_field_name('arguments')
            a = [X.norm(X.txt(c)) for c in (args.named_children if args is not None else [])]
            nm = X.callee(n); bases = [F.base_and_offset(c) for c in (args.named_children if args is not None else [])]      # the array behind each argument, through local pointer aliases (o = out + i*nB)
            out.append(dict(callee=nm, short=X.short(nm), args=a, bases=bases, loops=list(loops), line=n.start_point[0] + 1))
        for c in n.children:
            visit(c, loops)
    visit(fn.child_by_field_name('body'), [])
    return out


def extract_dir(root):
    res = {}
    for sub, _, files in os.walk(root):
        for f in sorted(files):
            if not f.endswith(('.cpp', '.hpp', '.cc', '.h')): continue
            p = os.path.join(sub, f); rel = os.path.relpath(p, root)
            tree = X.PARSER.parse(X.preprocess(open(p, encoding='utf-8', errors='replace').read()).encode()); seen = {}
            for fn in X.functions_in(tree.root_node):
                d = X.analyse_function(fn, rel); k = seen.get(d['function'], 0); seen[d['function']] = k + 1
                res[(rel, d['function'], k)] = sites_of(fn)
    return res
