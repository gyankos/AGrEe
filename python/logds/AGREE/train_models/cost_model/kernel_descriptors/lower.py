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
        if t['sweep'] <= m['l2_bytes'] * 1e6 * 0.5: tm = min(op_total(op), t['touched']) / gbs
    tc = elems * chain_ns if chain_ns else 0.0
    return math.sqrt(tc * tc + tm * tm)


def op_total(op): return math.prod(e for e, s in op['modes'].values()) * op['elem']
