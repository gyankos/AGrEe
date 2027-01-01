"""The order of alternative algorithms on the same inputs, from repeated times, and the comparison of the measured order with the simulated one.
Each pair is judged by the rule of the learning experiments (experiments/commons/bench_common.verdict, 2 us + 5 %):
    consistent and big      -> an edge, the faster one first
    consistent, not big     -> the same equivalence class
    not consistent          -> no edge of its own; a chain of edges may still order the pair, else it asks for more evidence
"""
import itertools, os, sys

_dir = os.path.dirname(os.path.abspath(__file__))
while os.path.basename(_dir) != 'AGREE': _dir = os.path.dirname(_dir)
sys.path.append(os.path.join(_dir, 'experiments', 'commons'))
from bench_common import verdict


def _mid(v):
    v = sorted(v); n = len(v)
    return v[n // 2] if n % 2 else (v[n // 2 - 1] + v[n // 2]) / 2


def stats(v):
    """(median, MAD) of a list of times in ms; a pair is already that (a simulated time whose noise is not a list of repetitions)"""
    if isinstance(v, tuple): return v
    m = _mid(v)
    return m, _mid([abs(x - m) for x in v])


def judge(a, b):
    """'<' (a clearly faster), '>', '=' (consistently apart, too little to matter) or '?' (not consistent) for two lists of times in ms"""
    v = verdict(*stats(a), *stats(b))
    return {'A': '<', 'B': '>', 'comparable-negligible': '='}.get(v, '?')


def _closure(nodes, edges):
    after = {n: {b for a, b in edges if a == n} for n in nodes}
    for k in nodes:
        for i in nodes:
            if k in after[i]: after[i] |= after[k]
    return after


def order(times):
    """{algorithm: times in ms} -> dict(algorithms, direct: {(a, b): judge}, classes, rel: {(a, b): '<' '>' '=' '?'}, refused: equivalences a chain of edges contradicts)"""
    algs = sorted(times, key=lambda x: (stats(times[x])[0], x))
    direct = {(a, b): judge(times[a], times[b]) for a, b in itertools.combinations(algs, 2)}
    edges = [(a, b) if r == '<' else (b, a) for (a, b), r in direct.items() if r in '<>']
    cls = {a: a for a in algs}; refused = []

    def lifted(c):
        return set(c.values()), {(c[a], c[b]) for a, b in edges}

    # the closest equivalences first; one that would put a class before itself (A = B while A < ... < B) is not taken
    for a, b in sorted((p for p, r in direct.items() if r == '='), key=lambda p: (abs(stats(times[p[0]])[0] - stats(times[p[1]])[0]), p)):
        if cls[a] == cls[b]: continue
        trial = {x: cls[a] if c == cls[b] else c for x, c in cls.items()}
        nodes, lift = lifted(trial); after = _closure(nodes, lift)
        if any(n in after[n] for n in nodes): refused.append((a, b))
        else: cls = trial
    nodes, lift = lifted(cls); after = _closure(nodes, lift)
    rel = {(a, b): '=' if cls[a] == cls[b] else '<' if cls[b] in after[cls[a]] else '>' if cls[a] in after[cls[b]] else '?' for a, b in direct}
    classes = [sorted((x for x in algs if cls[x] == c), key=algs.index) for c in sorted(nodes, key=algs.index)]
    return dict(algorithms=algs, direct=direct, classes=classes, rel=rel, refused=refused)


def levels(o):
    """the classes in layers: a class comes one layer after the last class that is clearly faster than it"""
    before = {tuple(c): [tuple(d) for d in o['classes'] if d != c and _rel(o, d[0], c[0]) == '<'] for c in o['classes']}
    depth = {}

    def at(c):
        if c not in depth: depth[c] = 1 + max((at(d) for d in before[c]), default=-1)
        return depth[c]
    out = {}
    for c in before: out.setdefault(at(c), []).append(list(c))
    return [out[k] for k in sorted(out)]


def _rel(o, a, b):
    if (a, b) in o['rel']: return o['rel'][(a, b)]
    return {'<': '>', '>': '<'}.get(o['rel'][(b, a)], o['rel'][(b, a)])


def show(o):
    return '  then  '.join(' | '.join('{' + ', '.join(c) + '}' if len(c) > 1 else c[0] for c in layer) for layer in levels(o))


def final(o):
    """the CPO of one configuration, once a preference has to be expressed: a pair the rule orders is an edge, and so is a pair consistently apart by too little
    to matter, from the lower median and marked weak; an inconsistent pair gets none. -> transitive reduction [(faster, slower, 'strong' | 'weak')]"""
    edges = {p: 'strong' if r in '<>' else 'weak' for p, r in o['direct'].items() if r in '<>='}
    edges = {((b, a) if o['direct'][(a, b)] == '>' else (a, b)): w for (a, b), w in edges.items()}
    after = _closure(o['algorithms'], set(edges))
    return [(a, b, w) for (a, b), w in edges.items() if not any(b in after[c] for c in after[a])]


def show_final(o):
    """'a < b' strong, 'a <~ b' weak; the algorithms nothing precedes are the preferred ones"""
    edges = final(o); slower = {b for _, b, _ in edges}
    best = [a for a in o['algorithms'] if a not in slower]
    return f"preferred {' | '.join(best)}: " + ', '.join(f"{a} {'<' if w == 'strong' else '<~'} {b}" for a, b, w in edges)


# (measured, simulated) -> what it says about the model, and what to do
VALIDATES, TIE, EXPLORE, REVERSED, CLAIMS, WEAK, OPEN = ('agree', 'tie confirmed', 'only measured orders them: explore new configurations', 'reversed: revise the model',
                                                         'only simulated orders them: revise the model', 'weak: refine with more evidence or configurations', 'undecided on both: more repetitions')
CATEGORIES = (VALIDATES, TIE, EXPLORE, REVERSED, CLAIMS, WEAK, OPEN)


def category(m, s):
    if m in '<>': return VALIDATES if s == m else REVERSED if s in '<>' else EXPLORE if s == '?' else WEAK
    if m == '=': return TIE if s == '=' else CLAIMS if s in '<>' else WEAK
    return CLAIMS if s in '<>' else WEAK if s == '=' else OPEN


def compare(measured, simulated):
    """two order() results over the same algorithms -> {category: [(a, b, measured, simulated)]}"""
    out = {c: [] for c in CATEGORIES}
    for (a, b), m in measured['rel'].items():
        s = _rel(simulated, a, b)
        out[category(m, s)].append((a, b, m, s))
    return out
