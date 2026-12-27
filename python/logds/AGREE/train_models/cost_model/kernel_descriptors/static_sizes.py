"""Static analysis of one extracted function at CONCRETE sizes: how often each loop really runs for the arguments of a case.
  - exact trip counts (extract.py's trips_exact: floor divisions, remainder loops) instead of the expectation over unknown sizes
  - branches the sizes rule out: an `if` whose condition only names bound symbols is decided, and the loops of the arm never taken run 0 times
  - chunked loops: `x = std::min(K, N - v)` inside `for (v = ..; v < N; v += K)` is K in every full chunk and N % K in the ragged one (at most one), so `x == K` holds in N // K chunks
A condition on the DATA (x != 0, offsets that differ) is decided only when the case says how often it holds (`when`: condition text -> fraction of the time it is true); otherwise it is left as it was."""
import re

from features import evaluate


def _python(c):
    """a C condition as a Python expression (the operators the kernels use)"""
    c = c.replace('&&', ' and ').replace('||', ' or ')
    return re.sub(r'!(?!=)', ' not ', c).strip()


def _value(expr, env):
    try: return evaluate(expr, env)
    except (NameError, SyntaxError, TypeError, ZeroDivisionError, ValueError): return None


def chunk_variables(d, loop, env):
    """{x: [(value, fraction of the chunks), ...]} for the chunk sizes that vary over an enclosing loop of `loop`"""
    by_id = {l['id']: l for l in d.get('loops', [])}; out = {}; k = loop.get('parent')
    while k is not None:
        p = by_id[k]; k = p.get('parent')
        for name, text in (d.get('locals') or {}).items():
            m = re.match(r'std::min(?:<[^>]*>)?\((.+),(.+)-(\w+)\)$', str(text).replace(' ', ''))
            if not m or m[3] != p.get('var'): continue
            size, total, step = _value(m[1], env), _value(m[2], env), _value(p.get('step') or '?', env)
            if size is None or total is None or step != size or size <= 0 or total <= 0: continue
            full, rest = int(total // size), int(total % size); n = full + (1 if rest else 0)
            out[name] = ([(size, full / n)] if full else []) + ([(float(rest), 1 / n)] if rest else [])
    return out


def trips(d, loop, env, when=None):
    """-> (times the loop body runs in one call at `env`, or None when its count is not decidable; fraction of its branch arm that is taken)"""
    cases = [(dict(env), 1.0)]
    for name, values in chunk_variables(d, loop, env).items():
        cases = [(dict(e, **{name: v}), w * f) for e, w in cases for v, f in values]
    total, taken, exact = 0.0, 0.0, True
    for e, w in cases:
        p = 1.0
        for cond, arm in loop.get('cond', []):
            if when and cond in when: t = float(when[cond])
            else:
                v = _value(_python(cond), e)
                if v is None: continue
                t = 1.0 if v else 0.0
            p *= t if arm == 'then' else 1.0 - t
        taken += w * p
        if p:
            n = _value(loop.get('trips_exact') or '?', e)
            if n is None or n < 0: exact = False
            else: total += w * p * n
    return (total if exact else None), taken
