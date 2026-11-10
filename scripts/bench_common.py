"""Shared helpers of the analysis scripts (analyze_1a..1d.py).  Conventions:
  * every time column is in MILLISECONDS (suffix _ms);
  * one output row = one instance of the experiment (a case x phase), so that another script can aggregate;
  * for every experiment the operand dimensions are ranked by |Spearman correlation| with log(time); the three strongest are reported as
    dim1 (the major one: the natural x axis of a scalability plot), dim2, dim3 (minor), each with its value and its correlation.
Naming: the predictive-based Einstein-sum query optimizer (the former `auto` engine) is called ForeSum from now on; engine labels are mapped here."""
import csv, math, collections, statistics as st

ENGINE_LABEL = {'auto': 'ForeSum', 'auto-cold': 'ForeSum-cold', 'auto-prev': 'ForeSum-prev', 'legacy': 'baseline', 'auto+bound+bound': 'ForeSum+bound',
                'auto+bound': 'ForeSum+bound', '-': ''}

def read_rows(*paths):
    out = []
    for p in paths: out += list(csv.DictReader(open(p)))
    return out

def parse_attrs(s):
    d = {}
    for kv in s.split(';'):
        if '=' in kv:
            k, v = kv.split('=', 1)
            try: d[k] = float(v)
            except ValueError: pass   # non-numeric attributes (workload names, sweep labels) are not dimensions
    return d

def system_of(impl, variant, engine):
    """(system, backend_or_variant): logds::agree rows carry the C++ backend and engine, PyTorch rows the tuning/implementation variant."""
    if impl.startswith('logds'):
        be = impl.split('-', 1)[1] if '-' in impl else impl
        return 'logds::agree', f'{be}/{ENGINE_LABEL.get(engine, engine)}'
    return 'PyTorch', variant

def gm(v):
    v = [x for x in v if x and x > 0]
    return math.exp(sum(map(math.log, v)) / len(v)) if v else float('nan')

def spearman(x, y):
    def rank(a):
        o = sorted(range(len(a)), key=lambda i: a[i]); r = [0.0] * len(a); i = 0
        while i < len(o):
            j = i
            while j + 1 < len(o) and a[o[j + 1]] == a[o[i]]: j += 1
            for k in range(i, j + 1): r[o[k]] = (i + j) / 2
            i = j + 1
        return r
    if len(x) < 3: return 0.0
    rx, ry = rank(x), rank(y); mx, my = st.mean(rx), st.mean(ry)
    sx = math.sqrt(sum((a - mx) ** 2 for a in rx)); sy = math.sqrt(sum((b - my) ** 2 for b in ry))
    return sum((a - mx) * (b - my) for a, b in zip(rx, ry)) / (sx * sy) if sx > 0 and sy > 0 else 0.0

def top_dims(instances, time_key, k=3):
    """instances: list of dicts with 'dims' (name -> float) and time_key (ms). Returns [(name, rho)] of the k dimensions with the largest |rho| against log time."""
    names = sorted({n for i in instances for n in i['dims']})
    res = []
    for n in names:
        pts = [(i['dims'][n], i[time_key]) for i in instances if n in i['dims'] and i.get(time_key, 0) and i[time_key] > 0]
        if len({p[0] for p in pts}) < 2: continue
        res.append((n, spearman([p[0] for p in pts], [math.log(p[1]) for p in pts])))
    res.sort(key=lambda t: -abs(t[1])); return res[:k]

def write_csv(path, rows, cols):
    with open(path, 'w', newline='') as f:
        w = csv.writer(f); w.writerow(cols)
        for r in rows: w.writerow([('%.6g' % r[c]) if isinstance(r.get(c), float) else r.get(c, '') for c in cols])

def md_table(header, rows):
    return '\n'.join(['| ' + ' | '.join(header) + ' |', '|' + '---|' * len(header)] + ['| ' + ' | '.join(str(c) for c in r) + ' |' for r in rows])


# ---- two-step equivalence gate (is a difference real, and does it matter?) ------------------------------------------------------------------------------------------------------
SCALE_MAD = 1.4826   # MAD -> standard-deviation scale for a normal distribution

def verdict(med_a, mad_a, med_b, mad_b, at_ms=0.002, rt=0.05, es_thr=2.0):
    """Compare two algorithms A and B (smaller time = better); mad_* are RAW MADs of the repetitions (median |x - median|).
    1. consistency: effect size = |med_a - med_b| / sigma_pooled, sigma = 1.4826 * MAD, sigma_pooled = sqrt((sigma_a^2 + sigma_b^2) / 2); consistent iff >= es_thr (2.0).
    2. practical significance: |med_a - med_b| > T_prac = AT + RT * min(med_a, med_b)  (AT absolute tolerance in ms, RT relative tolerance).
    Returns 'A' / 'B' (winner: consistently AND meaningfully faster), 'comparable-noise', 'comparable-negligible' (consistent but too small to matter), 'inconclusive' (large gap, too noisy)."""
    sa, sb = SCALE_MAD * mad_a, SCALE_MAD * mad_b
    sp = math.sqrt((sa * sa + sb * sb) / 2)
    d = abs(med_a - med_b)
    consistent = (d > 0) if sp == 0 else d / sp >= es_thr
    big = d > at_ms + rt * min(med_a, med_b)
    if consistent and big: return 'A' if med_a < med_b else 'B'
    if consistent: return 'comparable-negligible'
    return 'inconclusive' if big else 'comparable-noise'
