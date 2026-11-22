"""Forward pass: from the shapes a root kernel is run with, derive the shapes every callee is called with (argument values, calls per root invocation, which pointer arguments start at a random row, the caller's array sizes carried into the callee's parameters).
A value is a float or a Sketch (sorted quantile points + sample count): the data distribution a caller feeds a callee. Contexts of one call site merge across scenarios (the store is updated with novel data, not rebuilt)."""
import bisect, os, re, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import extract as X
from features import canonical

QN = 33                                                          # quantile points kept per sketch


class Sketch:
    def __init__(self, pts, n=1): self.pts = sorted(pts); self.n = n
    @staticmethod
    def of(samples):
        s = sorted(samples); k = len(s)
        return Sketch([s[min(k - 1, round(i * (k - 1) / (QN - 1)))] for i in range(QN)] if k > QN else s, k)
    def mean(self): return sum(self.pts) / len(self.pts)
    def merge(self, o):                                          # weighted quantile union: each side contributes pts proportional to its count
        a, b = self.n, o.n; ka = max(1, round(QN * a / (a + b))); kb = max(1, QN - ka)
        pick = lambda p, k: [p[min(len(p) - 1, round(i * (len(p) - 1) / max(1, k - 1)))] for i in range(k)] if len(p) > k else p
        return Sketch(pick(self.pts, ka) + pick(o.pts, kb), a + b)
    def json(self): return dict(n=self.n, q=self.pts)


def values(v):
    return v.pts if isinstance(v, Sketch) else [float(v)]


def evaluate(expr, env):
    """expr over canonical names; any Sketch in env makes the result a Sketch (evaluated pointwise on the quantile grid: the distribution of the expression, not the expression of the mean)."""
    sk = [k for k, v in env.items() if isinstance(v, Sketch) and re.search(rf'(?<![\w.]){re.escape(k)}(?!\w)', expr)]
    if not sk:
        return eval(expr, {'__builtins__': {}, 'min': min, 'max': max}, {k: float(v) for k, v in env.items() if not isinstance(v, Sketch)})
    m = max(len(env[k].pts) for k in sk)
    out = []
    for i in range(m):
        e = {k: (env[k].pts[min(i, len(env[k].pts) - 1)] if isinstance(env[k], Sketch) else float(env[k])) for k in env}
        out.append(float(eval(expr, {'__builtins__': {}, 'min': min, 'max': max}, e)))
    return Sketch(out, max(env[k].n for k in sk))


class Ctx:
    def __init__(self, callee, caller, line, env, scale, gathers, array_bytes, array_frac=None):
        self.callee, self.caller, self.line, self.env, self.scale, self.gathers, self.array_bytes, self.array_frac = callee, caller, line, env, scale, gathers, array_bytes, array_frac or {}
    def key(self): return (self.caller, self.line, self.callee)


def role_map(roles, key):
    fr = roles['functions'].get(key, {}); return {**roles['defaults_by_name'], **{k: v for k, v in fr.items() if not k.startswith('expr:') and k != '_host'}}


def is_indirect(arg): return bool(re.search(r'\[[^\]]*\]', arg))        # `base + idx[i]*N`: the start comes from a subscripted index array


def base_name(arg):
    m = re.match(r'\(?([A-Za-z_]\w*)', arg.replace('static_cast<std::size_t>', '')); return m.group(1) if m else None


def forward(g, roles, sites_of_id, root, env, array_bytes=None, scale=1.0, store=None, array_frac=None):
    """root: node id; env: canonical-name -> float | Sketch; array_bytes: {array param name of root: bytes}. Returns {callee id: [Ctx]} (all call sites reachable from root, callers before callees)."""
    store = {} if store is None else store; seen = set()

    def go(node, env, scale, ab, depth, af):
        if depth > 8: return
        d = g.node[node]; key = g.name[node]; rm = role_map(roles, key)
        for callee, s in g.edges[node]:
            cd = g.node[callee]; ckey = g.name[callee]; crm = role_map(roles, ckey)
            trips = 1.0
            for (var, init, bound, step, carry) in s['loops']:
                tr = canonical(d, roles, X.trip_expr(dict(bound=bound, init=init, step=step, carry=carry)))['flops']; t = evaluate(tr, env); trips *= t.mean() if isinstance(t, Sketch) else t
            mult = trips
            cenv = {}; gath = {}; cab = {}; caf = {}
            for ai, (p, a) in enumerate(zip(cd['params'], s['args'])):
                role = crm.get(p['name'])
                if role and not p['pointer']:
                    try: cenv[role] = evaluate(canonical(d, roles, a)['flops'], env)
                    except Exception: pass
                if p['pointer']:
                    if is_indirect(a): gath[p['name']] = scale * mult
                    b = s['bases'][ai] if s.get('bases') and s['bases'][ai] in ab else base_name(a)
                    if b in ab: cab[p['name']] = ab[b]
                    if b in af: caf[p['name']] = af[b]
            c = Ctx(callee, node, s['line'], cenv, scale * mult, gath, cab, caf)
            store.setdefault(callee, {})
            k = c.key()
            if k in store[callee]:                                # same call site seen before: merge the distributions (update, not retrain)
                o = store[callee][k]; o.scale += c.scale
                for r, v in c.env.items(): o.env[r] = o.env[r].merge(v) if isinstance(v, Sketch) and isinstance(o.env.get(r), Sketch) else v
            else: store[callee][k] = c
            for kk in ('fused_rows', 'arity', 'cw', 'ldx'): cenv.setdefault(kk, env[kk]) if kk in env and kk not in cenv else None      # constants / template parameters of the kernel (tile rows, vector count) that no call argument carries
            go(callee, {**cenv, 'lanes': env.get('lanes', 1)}, scale * mult, cab, depth + 1, caf)
    go(root, env, scale, array_bytes or {}, 0, array_frac or {})
    return {k: list(v.values()) for k, v in store.items()}
