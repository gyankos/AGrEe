"""Layered cost model: the base model (cost_terms.terms) wrapped by independent LAYERS (decorator pattern), each adding ONE measured effect from the machine profile.
    model = ExposureLayer(VGatherLayer(Base()))          # any order, any subset; a layer needs only the profile parameters of its own stage
    T = model.terms(desc, roles, m, env, ws_bytes, ...)  # same signature and result as cost_terms.terms (plus T['layers'] listing what each layer changed)
A layer works on the PARTS of a call (core time l1, sequential memory, random-row memory, start stalls) and recombines them with the same rule as the base: pred = (l1^PO + (seq + row)^PO)^(1/PO) + start.
Build from a spec string: build('base+vgather+exposure') (LOGDS_MODEL env in the scorers). New effect = subclass Layer, `LAYERS['name'] = Class`; no existing layer or the base changes."""
import math, os
import cost_terms as ct
from cost_terms import interp

def combine(l1, seq, row, st, po=2.0): return (l1 ** po + (seq + row) ** po) ** (1.0 / po) + st


class Component:
    def terms(self, *a, **k): raise NotImplementedError


class Base(Component):
    def terms(self, *a, **k): return ct._terms_impl(*a, **k)


class Layer(Component):
    name = ''
    def __init__(self, inner): self.inner = inner
    def terms(self, desc, roles, m, env, ws_bytes, *a, **k):
        T = self.inner.terms(desc, roles, m, env, ws_bytes, *a, **k); T.setdefault('layers', [])
        parts = dict(l1=T['l1_ns'], seq=T['t_seq_ns'], row=T['t_row_ns'], st=T.get('t_start_ns', 0.0)); po = ct.tun(m, 'p_overlap', ct.P_OVERLAP); T.setdefault('base_parts', dict(parts)); before = combine(po=po, **parts); delta = self.adjust(T, parts, m, env)
        if delta is None: return T
        extra = T['pred_ns'] - before                                         # whatever the base added outside the combine rule (extra gathers) stays
        T['t_row_ns'], T['t_seq_ns'], T['t_start_ns'] = parts['row'], parts['seq'], parts['st']; T['t_mem_ns'] = parts['seq'] + parts['row']
        T['pred_ns'] = combine(po=po, **parts) + extra + delta; T['layers'].append((self.name, T['pred_ns'] - (before + extra))); return T
    def adjust(self, T, parts, m, env):
        """change `parts` in place and/or return an extra additive time (ns); return None when this layer does not apply"""
        raise NotImplementedError


def grid(m, prefix):
    """profile parameters <prefix>_<a>_<b>... as {(a, b, ...): value}"""
    g = {}
    for k, v in m.items():
        if isinstance(k, str) and k.startswith(prefix + '_'):
            try: g[tuple(int(x) for x in k[len(prefix) + 1:].split('_'))] = float(v)
            except ValueError: pass
    return g


def interp2(g, x, y):
    """log-log bilinear interpolation on a (log2 span, log2 window) grid with clamping; the grid is whatever this machine's stage measured"""
    xs = sorted({k[0] for k in g}); lx = max(xs[0], min(xs[-1], math.log2(max(x, 2.0))))
    i = max(0, min(len(xs) - 2, sum(s <= lx for s in xs) - 1)) if len(xs) > 1 else 0
    def at(s):
        ys = sorted(k[1] for k in g if k[0] == s); ly = max(ys[0], min(ys[-1], math.log2(max(y, 2.0)))); j = max(0, min(len(ys) - 2, sum(w <= ly for w in ys) - 1)) if len(ys) > 1 else 0
        if len(ys) == 1: return g[(s, ys[0])]
        u = (ly - ys[j]) / (ys[j + 1] - ys[j]); return math.exp((1 - u) * math.log(g[(s, ys[j])]) + u * math.log(g[(s, ys[j + 1])]))
    if len(xs) == 1: return at(xs[0])
    t = (lx - xs[i]) / (xs[i + 1] - xs[i]); return math.exp((1 - t) * math.log(at(xs[i])) + t * math.log(at(xs[i + 1])))


class VGatherLayer(Layer):
    """price lane gathers with the measured vector-gather cost over (span, window) instead of independent element starts; applies when the kernel has a row stride and a contraction length (cell-vectorised gathers)"""
    name = 'vgather'
    def adjust(self, T, parts, m, env):
        g = grid(m, 'vg'); st, n = env.get('stride'), env.get('contract')
        if not g or not st or not n: return None
        L = m['lanes']; win = 4.0 * st; span = win * n; new = 0.0; old = 0.0
        if span > m.get('l3_bytes', 1e30): return None      # beyond the last cache the base term already carries the overlapped DRAM time; the probe's serial gather over-prices it
        vg = max(0.0, interp2(g, span, win) - min(g.values()))      # the probe's gather loop also contains the index load + FMA that the core term (op_VGatherL1) already carries: only the excess over its L1-resident value is memory
        for a, d in T['arrays'].items():
            if d.get('lg') and d.get('starts'): old += d.get('t_row', 0.0); new += d['starts'] / L * vg
        if not old and not new: return None
        parts['row'] += new - old; return 0.0


class ExposureLayer(Layer):
    """memory time that stays exposed when each run also carries compute: from the run-walk grid, the measured excess of (ns per run with f FMAs) over (compute alone), per span and run length; added to the start stalls of random row accesses"""
    name = 'exposure'
    def adjust(self, T, parts, m, env):
        g = grid(m, 'rw_mlpc'); 
        if not g: return None
        fma_lat = m.get('op_VFmaLat', 1.1); L = m['lanes']; extra = 0.0
        for a, d in T['arrays'].items():
            if d.get('lg') or not d.get('starts') or not d.get('row_bytes'): continue
            span = d.get('w_eff') or d.get('bytes'); run = d['row_bytes']; nv = max(1.0, run / (4.0 * L))
            ks = sorted({k for k in g if True}); base = [(k, v) for k, v in g.items()]
            # grid keys (log2 span, run, fma): exposure per run = measured(f=1) - nv * fma_lat at the nearest measured span / run; the dependence on f is flat once compute is present, so f=1 is the lower bound used here
            cand = [(abs(k[0] - math.log2(max(span, 2.0))) + abs(math.log2(k[1] / run)), k, v) for k, v in base if k[2] == 2]
            if not cand: continue
            _, k, v = min(cand); extra += d['starts'] * max(0.0, v - nv * 2 * fma_lat)
        return extra if extra > 0 else None


def _near(g, key, pos):
    """value of a grid at the nearest entry whose key agrees on every position except `pos`, interpolated log-linearly along `pos`"""
    pts = sorted((k[pos], v) for k, v in g.items() if all(a == b for i, (a, b) in enumerate(zip(k, key)) if i != pos)); return pts


def _interp1(pts, x):
    if not pts: return None
    if x <= pts[0][0]: return pts[0][1]
    if x >= pts[-1][0]: return pts[-1][1]
    for (x0, y0), (x1, y1) in zip(pts, pts[1:]):
        if x0 <= x <= x1:
            u = (math.log(max(x, 1)) - math.log(max(x0, 1))) / max(math.log(max(x1, 1)) - math.log(max(x0, 1)), 1e-9); return y0 + u * (y1 - y0)


class StrideLayer(Layer):
    """constant-stride access pattern of the gathered / strided arrays (dot_cells: one step moves every lane by `stride` floats). Prefetch benefit, 4 KiB-stride page penalty and cache-set conflicts are ONE family measured by the run-walk (`rw_pf`: ns per run at stride s vs random; `rw_conf`: ns per access of K lines at stride s): the stride pays the LARGER of the two ratios, not their product (a conflict miss is also a prefetch miss: the pf grid already contains it)."""
    name = 'stride'
    def adjust(self, T, parts, m, env):
        st = env.get('stride'); gp = grid(m, 'rw_pf'); gc = grid(m, 'rw_conf')
        if not st or not (gp or gc): return None
        sb = 4.0 * st; n = float(env.get('contract') or 1); ratio = 1.0
        if gp:
            runs = sorted({k[0] for k in gp}); run = min(runs, key=lambda r: abs(r - 64)); rnd = gp.get((run, 0)); pts = _near(gp, (run, 0), 1); v = _interp1([q for q in pts if q[0] > 0], sb)
            if rnd and v: ratio = max(ratio, v / rnd)
        if gc:
            ks = sorted({k[0] for k in gc}); K = min(ks, key=lambda k: abs(math.log(k / max(n, 1.0)))); pts = _near(gc, (K, 0), 1); v = _interp1(pts, sb); lo = min(x[1] for x in pts) if pts else None
            if v and lo: ratio = max(ratio, v / lo)
        if ratio <= 1.0 + 1e-9: return None
        ratio = min(ratio, 3.0); extra = sum(d.get('t_row', 0.0) for a, d in T['arrays'].items() if d.get('lg')) * (ratio - 1.0)
        parts['row'] += extra; return 0.0


class PageWalkLayer(Layer):
    """TLB misses / page walks of the random starts, measured as the difference between the same run-walk on 4 KiB pages and on huge pages (`thp_0_*` - `thp_1_*`, random runs): extra ns per random start at the array's span. env thp=1 (buffers advised MADV_HUGEPAGE) switches the term OFF: THP and the page walk are ONE effect seen from two sides, never both."""
    name = 'pagewalk'
    def adjust(self, T, parts, m, env):
        if env.get('thp'): return None
        g = grid(m, 'thp')
        if not g: return None
        run = 256; spans = sorted({k[1] for k in g if k[0] == 0 and k[2] == run and k[3] == 0}); extra = 0.0
        if not spans: return None
        wk = {s: g[(0, s, run, 0)] - g.get((1, s, run, 0), g[(0, s, run, 0)]) for s in spans}
        for a, d in T['arrays'].items():
            if not d.get('starts'): continue
            sp = math.log2(max(d.get('w_eff') or d.get('bytes') or 2.0, 2.0)); pts = [(s, max(wk[s], 0.0)) for s in spans]
            if sp <= pts[0][0]: continue            # inside the first measured tier: no page-walk cost to add
            if sp >= pts[-1][0]: w = pts[-1][1]
            else: w = next(y0 + (sp - x0) / (x1 - x0) * (y1 - y0) for (x0, y0), (x1, y1) in zip(pts, pts[1:]) if x0 <= sp <= x1)
            extra += d['starts'] * w
        return extra if extra > 0 else None


class CoherenceLayer(Layer):
    """cross-core line traffic for kernels that run on several threads and write shared lines: env threads>1 and env shared_writes (lines written by more than one thread); one cache-line hand-off costs `xcore_pingpong_ns`, a falsely shared increment `xcore_shared_ns` instead of `xcore_private_ns`. Single-thread kernels (all those timed so far) are not affected."""
    name = 'coherence'
    def adjust(self, T, parts, m, env):
        th = env.get('threads', 1); sw = env.get('shared_writes', 0)
        if th <= 1 or not sw or not m.get('xcore_pingpong_ns'): return None
        return sw * (m['xcore_pingpong_ns'] if not env.get('false_sharing') else max(m.get('xcore_shared_ns', 0) - m.get('xcore_private_ns', 0), 0.0))


LAYERS = {'vgather': VGatherLayer, 'exposure': ExposureLayer, 'stride': StrideLayer, 'pagewalk': PageWalkLayer, 'coherence': CoherenceLayer}


def build(spec='base'):
    """'base+vgather+exposure' -> ExposureLayer(VGatherLayer(Base()))"""
    parts = [p for p in spec.split('+') if p]; model = Base() if parts and parts[0] == 'base' else Base()
    for p in parts[1:] if parts and parts[0] == 'base' else parts: model = LAYERS[p](model)
    return model


def default_model(): return build('base+vgather+exposure+stride+pagewalk+coherence' if os.environ.get('LOGDS_ALL') == '1' else os.environ.get('LOGDS_MODEL', 'base'))
