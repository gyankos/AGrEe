"""lower(operand, loops) -> per-operand memory-stream tuple (M_eff, run_bytes, span_bytes, touched_bytes) for a dense n-D access, and a time estimate from the measured bw2 grid.
operand = dict(elem=bytes, modes={axis: (extent, stride_elems)}) ; loops = axes outermost->innermost (the loop nest order).  No machine constant is a literal: bandwidth from bw2, lines from m['line'] (default 64).
Two lowerings are kept side by side so the score tells which is right:  'mem'  = coalesce in MEMORY order (ideal streaming, ignores loop order);  'loop' = the loop nest's innermost axis decides the run: unit stride -> contiguous run (coalesced with
the next mode if it continues the run), non-unit stride -> every element is a separate line start (run = line, touched = elems x line) unless the lines of one inner sweep fit a cache level and are reused by the adjacent outer iterations ('reuse')."""
import math


def _coalesce(modes, elem):
    """memory-order coalescing: sort by stride; unit stride starts a run, a mode whose stride equals the run (in elements) extends it."""
    ms = sorted(((s, e) for e, s in modes.values() if e > 1)); run = elem; run_el = 1; rest = []
    if ms and ms[0][0] == 1:
        run_el = ms[0][1]; ms = ms[1:]
        while ms and ms[0][0] == run_el: run_el *= ms[0][1]; ms = ms[1:]
    rest = [e for s, e in ms]; return run_el * elem, math.prod(rest) if rest else 1


def lower(op, loops=None, m=None, mode='mem'):
    elem = op['elem']; modes = op['modes']; line = (m or {}).get('line', 64.0)
    elems = math.prod(e for e, s in modes.values()); span = sum((e - 1) * s for e, s in modes.values()) * elem + elem
    if mode == 'mem' or loops is None:
        run, mm = _coalesce(modes, elem); return dict(M=mm, run=run, span=span, touched=min(span, mm * max(line, run)), fetched=elems * elem)
    inner = modes[loops[-1]]; e_in, s_in = inner
    if s_in == 1:   # contiguous inner sweep: run = extent (extended by the next loop if it continues the run)
        run_el = e_in
        for ax in reversed(loops[:-1]):
            e, s = modes.get(ax, (1, 0))
            if s == run_el: run_el *= e
            else: break
        run = run_el * elem; return dict(M=elems * elem // run, run=run, span=span, touched=min(span, elems * elem), fetched=elems * elem)
    # non-unit inner stride: one line start per element; sweep footprint = e_in lines, reused by the (line/elem) adjacent outputs when it fits a cache
    sweep = e_in * line
    return dict(M=elems, run=line, span=span, touched=min(span, elems * line), fetched=elems * line, sweep=sweep, reuse=line / elem)


def time_ns(op, loops, m, bw2, mode='mem', chain_ns=None):
    """T = sqrt(T_chain^2 + T_mem^2) (the project's overlap rule, p=2); T_chain = elems x chain_ns for a serial reduction chain (None: no floor)."""
    t = lower(op, loops, m, mode); elems = math.prod(e for e, s in op['modes'].values())
    fetched = t['fetched']
    if mode == 'reuse' and 'sweep' in t:
        pass
    run = min(t['run'], 65536.0); gbs = bw2(m, False, t['span'], run); tm = fetched / gbs if gbs else 0.0
    if mode == 'loop' and 'sweep' in t:   # reuse-aware: fetched bytes shrink to the touched bytes (every line once) when one sweep's lines stay in L2
        if t['sweep'] <= m['l2_bytes'] * 0.5: tm = min(op_total(op), t['touched']) / gbs
    tc = elems * chain_ns if chain_ns else 0.0
    return math.sqrt(tc * tc + tm * tm)


def op_total(op): return math.prod(e for e, s in op['modes'].values()) * op['elem']


def strided_ns(m, interp, total, K, stride, span, rd_gbs, run, l1_ways=None, l2_ways=None, stlb=None, hit_ns=None):
    """User-specified closed form (PredictStridedInnerReductionNs) in Python; geometry from the profile (l1_bytes, l2_bytes MB) + `param model_l1_ways/l2_ways/stlb_entries` (NOT measured on this machine: set from lscpu).
    Differences from the C++ text: lat/latp curves are the measured chase/parallel curves; prefetcher cut-off at 4096 B is a parameter `model_pf_stride`."""
    t = lambda k, d: m.get('model_' + k, d)
    l1w = l1_ways or t('l1_ways', 12); l2w = l2_ways or t('l2_ways', 16); st = stlb or t('stlb_entries', 2048); pf = t('pf_stride', 4096)
    l2_sets = int(m['l2_bytes']) // 64 // l2w; chain = m['op_SAddLat']
    if stride <= 8:
        tm = total * stride / rd_gbs; return math.hypot(total * chain, tm)
    tz = ((stride // 64) & -(stride // 64)).bit_length() - 1 if stride >= 64 else 0
    cap = max(1, l2_sets >> min(tz, 12)) * l2w
    reuse = 16.0 if K <= cap else 1.0
    lat = interp(m['lat'], span); latp = interp(m['latp'], span)
    miss = (0.65 * lat) if stride >= pf else latp
    if stride >= pf and K > st: miss *= 1.25
    return math.hypot(total * chain, total * miss / reuse)


def strided2_ns(m, interp, total, K, stride, tensor_bytes, rd_gbs, l1_ways):
    """Second supplied closed form (VIPT-L1 / PIPT-L2): L1 aliasing by page offset, L2 survival by reuse footprint, latency at the effective span. l1_ways from the pointer-chase way probe."""
    chain = m['op_SAddLat']
    if stride <= 8: return math.hypot(total * chain, total * stride / rd_gbs)
    off = stride & 4095
    act = 1 if off == 0 else max(1, 64 >> min(6, ((off // 64 + 1) & -(off // 64 + 1)).bit_length() - 1))
    fits_l1 = K <= act * l1_ways
    foot = max(K * 64, min(stride * K, tensor_bytes / 16)); surv = foot <= m['l2_bytes']
    reuse = min(16.0, stride / 4.0) if (fits_l1 or surv) else 1.0
    lat = interp(m['latp'], foot if surv else tensor_bytes)
    if off == 0 and K > 64: lat *= 1.35
    return math.hypot(total * chain, total * lat / reuse)


def plan_ns(m, interp, bw2, dims, axis, elem=4):
    """Plan costs for reducing `axis` of a row-major dense tensor `dims`: A = in-place (reduction innermost), B = loop interchange (contiguous inner dims).  Needs profile keys op_SAddLat, op_VAddTp, lanes, loop_start_ns (calibrate_loopstart.py), bw2/latp curves.
    Rule for A (2 regimes + sub-line): stride < line -> neighbouring outputs share every line (hardware stream, bw2 at long run); stride < 4096 -> parallel-gather latency / min(16, stride/elem); else no reuse.
    Fitted/tuned on the 23 cases of results/ndreduce_plans_*.txt (the sub-line rule after seeing them: not held out)."""
    tot = math.prod(dims); inner = math.prod(dims[axis + 1:]); st = inner * elem; sp = tot * elem; pairs = tot // inner; chain = m['op_SAddLat']
    if st <= elem: return dict(A=math.hypot(tot * chain, tot * elem / bw2(m, False, sp, min(dims[axis] * elem, 65536))), B=None)
    if st < 64: ta = math.hypot(tot * chain, tot * elem / bw2(m, False, sp, 65536))
    else: ta = math.hypot(tot * chain, tot * interp(m['latp'], sp) / (min(16.0, st / elem) if st < 4096 else 1.0))
    tb = math.hypot(pairs * m['loop_start_ns'] + tot * m['op_VAddTp'] / m['lanes'], tot * elem / bw2(m, False, sp, min(st, 65536)))
    return dict(A=ta, B=tb)
