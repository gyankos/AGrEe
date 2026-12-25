"""export_decision.py - the whole decision model (gate -> gateway | student -> experts) as JSON for the GUI "Decision model" tab, in the vocabulary of the TikZ example: tensors (icon by rank, shape label),
operators (boxes), edges (kind = arrow style, annotation = text above the arrow), with the hyperparameters on the operators.

  /tmp/pt_env/bin/python -I python/logds/AGREE/gui/export_decision.py --student student.txt [--gateway gateway.txt] [--experts f.bin|f.txt] [--bwd-student ..] --out decision_graph.json

Everything shown is read from the model files (layer sizes, tau, route counts, the heads and router constants of a distilled student, the classes of the gateway, the trees of the experts) or from the defaults of the
fitting scripts (the training hyperparameters: parsed from their argparse declarations with `ast`, never typed in here). The gate's cost model constants are not in a file of its own (embedded text): not shown.
"""
import argparse, ast, json, os, sys
PKG = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', '..')); sys.path.insert(0, PKG)
TRAIN = os.path.join(PKG, 'logds/AGREE/train_models')

def fit_defaults(path):
    """{option: default} of the add_argument calls of a fitting script (literal defaults only)"""
    out = {}
    try: tree = ast.parse(open(path).read())
    except OSError: return out
    for n in ast.walk(tree):
        if isinstance(n, ast.Call) and getattr(n.func, 'attr', '') == 'add_argument' and n.args and isinstance(n.args[0], ast.Constant) and str(n.args[0].value).startswith('--'):
            for k in n.keywords:
                if k.arg == 'default':
                    try: out[n.args[0].value[2:]] = ast.literal_eval(k.value)
                    except ValueError: pass
    return out

def read_student(path):
    L = open(path).read().splitlines(); d = {'features': [], 'layers': [], 'routes': 0, 'tau': None, 'heads': {}, 'router': None}; i = 0
    while i < len(L):
        t = L[i].split()
        if not t: i += 1; continue
        if t[0] == 'features': d['features'] = t[1:]
        elif t[0] == 'tau': d['tau'] = float(t[1])
        elif t[0] == 'routes': d['routes'] = int(t[1]); i += int(t[1])
        elif t[0] == 'layer': a, b = int(t[1]), int(t[2]); d['layers'].append((a, b)); i += b + 1
        elif t[0] == 'head': nm = t[1]; a, b = int(t[2]), int(t[3]); d['heads'][nm] = (a, b); i += b + 1
        elif t[0] == 'router': d['router'] = {t[j]: float(t[j + 1]) for j in range(1, len(t) - 1, 2)}
        i += 1
    return d

def read_gateway(path):
    cls = []
    for l in open(path):
        t = l.split()
        if t and t[0] == 'class': cls.append({'class': t[1], 'routes': int(t[2])})
    return cls

def rank_of(shape): return len(shape)

def graph(student=None, gateway=None, experts=None, bwd_student=None):
    N, E = [], []
    def tensor(i, label, shape, note=''): N.append({'id': i, 'kind': 'tensor', 'label': label, 'shape': shape, 'rank': rank_of(shape), 'note': note})
    def op(i, label, params=None, doc=''): N.append({'id': i, 'kind': 'operator', 'label': label, 'params': params or {}, 'doc': doc})
    def edge(a, b, kind='arrow', note=''): E.append({'from': a, 'to': b, 'kind': kind, 'note': note})
    sf = fit_defaults(os.path.join(TRAIN, 'student/fit_student_stack.py')); ef = fit_defaults(os.path.join(TRAIN, 'expert_stack/trees/cart/fit_expert_stack.py')); gf = fit_defaults(os.path.join(TRAIN, 'gateway/fit_gateway.py'))
    S = read_student(student) if student else None; nf = len(S['features']) if S else None
    tensor('Query', 'Query', ['F'] if not nf else [nf], 'case features of the einsum (sizes, nnz, density, ranks)')
    op('Gate', 'Gate (meta)', {'outputs': 'Legacy | Dense | Routes', 'model': 'cost model + regret CART'}, 'which of three ways is cheapest, before any conversion')
    edge('Query', 'Gate')
    tensor('GateOut', 'Way', ['3'], 'Legacy / Dense / Routes'); edge('Gate', 'GateOut', 'transform')
    gw = read_gateway(gateway) if gateway else None
    op('Gateway', 'Gateway (small queries)', {'classes': len(gw) if gw is not None else None, 'segments': 9, 'terms': 'slope, intercept per segment; density, out cells, #sparse, #dense'} | ({'train options': gf} if gf else {}),
       'piecewise-linear score per route in log10(dflops); ~150 ns')
    edge('GateOut', 'Gateway', 'branch', 'Routes, size below tier')
    op('Standardise', 'Standardise', {'transform': 'sign(x)·log1p|x|, then (x-mu)/sd'}, 'inputs of the student')
    edge('GateOut', 'Standardise', 'branch', 'Routes, large')
    if S:
        tensor('Z', 'z', [nf], 'standardised features'); edge('Standardise', 'Z', 'transform')
        prev = 'Z'
        for k, (a, b) in enumerate(S['layers']):
            last = k == len(S['layers']) - 1
            op(f'Layer{k}', f'Linear {a}→{b}' + ('' if last else ' + SiLU'), {'in': a, 'out': b, 'activation': None if last else 'SiLU'}, 'trunk' if not last else 'utility head')
            edge(prev, f'Layer{k}')
            tensor(f'H{k}', 'utility' if last else f'h{k + 1}', [b], 'one score per route' if last else ''); edge(f'Layer{k}', f'H{k}', 'transform'); prev = f'H{k}'
        N[[n['id'] for n in N].index('Layer' + str(len(S['layers']) - 1))]['params'].update({'tau': S['tau'], 'routes': S['routes']} | ({'train options': sf} if sf else {}))
        for nm, (a, b) in S['heads'].items():
            op(f'Head_{nm}', f'Head {nm} {a}→{b}', {'in': a, 'out': b}, 'distilled head: P(valid) = sigmoid; surrogate = ln ms of the candidate'); edge(f'H{len(S["layers"]) - 2}', f'Head_{nm}', 'bifurcation')
        if S['router']: op('Router', 'Router (escalation)', S['router'], 'delta: margin, p_min: validity floor, ood_tau: bound of max|z|'); edge(prev, 'Router', 'arrow', 'shortlist')
    else:
        op('Student', 'Student (MLP)', {}, 'no student file given'); edge('Standardise', 'Student'); prev = 'Student'
    op('Shortlist', 'Shortlist', {}, 'the best-scored routes go to the experts'); edge('Router' if S and S['router'] else prev, 'Shortlist')
    nexp = experts.get('experts', experts.get('error')) if experts else None      # the binary format needs numpy: without it the figure says so
    op('Experts', 'Experts (CART forests)', {'experts': nexp, 'trees per forest (fit default)': ef.get('trees'), 'min leaf': ef.get('leaf'), 'max leaf nodes': ef.get('max-leaf-nodes'), 'lambda': ef.get('lambda')} | ({'train options': ef} if ef else {}),
       'one per (algorithm, forward / backward): time forest (ms) and ok forest (valid)')
    edge('Shortlist', 'Experts', 'transform', 'verify')
    tensor('Times', 'time, ok', ['k', '2'], 'predicted ms and validity of each shortlisted route'); edge('Experts', 'Times', 'transform')
    op('Pick', 'Pick', {'rule': 'fastest valid; escalate to the next candidate when OOD / margin says so'}, ''); edge('Times', 'Pick')
    edge('Gateway', 'Pick', 'branch', 'small query')
    tensor('Route', 'Route', ['1'], 'RouteKey: algorithm id | threads | view'); edge('Pick', 'Route', 'transform')
    edge('GateOut', 'Route', 'branch', 'Legacy / Dense: no route')
    return {'schema': 'agree.decision/1', 'direction': 'forward', 'nodes': N, 'edges': [e for e in E if e], 'files': {'student': student, 'gateway': gateway, 'experts': experts and experts.get('path')},
            'gateway_classes': gw, 'student_backward': read_student(bwd_student) | {'features': None} if bwd_student else None}

def experts_summary(path):
    sys.path.insert(0, os.path.join(PKG, 'logds/AGREE/models/expert_stack/trees/cart'))
    try:
        import experts_io; m = experts_io.read_any(path)
        return {'path': path, 'experts': len(m.experts), 'features': len(m.features), 'trees': sum(e.time.ntrees + e.ok.ntrees for e in m.experts), 'nodes': sum(e.time.nnodes + e.ok.nnodes for e in m.experts)}
    except Exception as ex: return {'path': path, 'error': repr(ex)}

if __name__ == '__main__':
    a = argparse.ArgumentParser()
    for k in ('student', 'gateway', 'experts', 'bwd-student', 'out'): a.add_argument('--' + k)
    a = a.parse_args(); j = graph(a.student, a.gateway, experts_summary(a.experts) if a.experts else None, a.bwd_student); s = json.dumps(j, indent=1)
    open(a.out, 'w').write(s) if a.out else print(s)
