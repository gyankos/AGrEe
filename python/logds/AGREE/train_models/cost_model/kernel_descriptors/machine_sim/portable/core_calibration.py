"""Calibration of the core side, the store path and software prefetch (probes.cpp: op, iop, ports, branch, stream, sbuf, swpf, fault). Called by calibrate_machine.py.
 measure(M, C, T, put, quick): direct parameters, each from an isolating probe (medians of 3 processes)
    op_tp_ns_<class> / op_lat_ns_<class>  vector (div, sqrt, shuffle, valu, masked) and scalar (idiv, bit, exp) operations: throughput = 8 independent chains, latency = one chain
    load_ports_per_cycle / store_ports_per_cycle   independent L1-resident scalar loads / stores
    mispredict_penalty_ns                          (random-bit branch loop - sorted-bit loop) / 0.5 mispredictions per element
    minor_fault_ns                                 first touch of fresh 4 KiB pages
  and the tables the selection below scores: T['stream'] (GB/s per kind), T['sbuf'], T['swpf'].
 select(path, C, T, put, quick): rule flags chosen by model selection on those tables, the plain model (everything off) as the fallback:
    store_buffer_entries   0 (stores are waited for like loads) vs a capacity, kept only if it lowers the error by more than 10%
    prefetch_stores            on the store and read-modify-write streams; the simpler variant wins ties (write-back itself is architectural: always on)
    nt_stores_bypass_cache  on the non-temporal store stream
    sw_prefetch_level      None (ignored) / 0 / 1, on the software-prefetch rows
 Nothing here changes how the simulated hardware works: each result is a parameter of a hw.py component, set by the machine wiring."""
import random, statistics, sys, os
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)

VEC = (('add', 'FP_ADD'), ('div', 'FP_DIV'), ('sqrt', 'FP_SQRT'), ('shuffle', 'SHUFFLE'), ('valu', 'VEC_ALU'), ('masked', 'MASKED'))
SCALAR = (('idiv', 'INT_DIV'), ('bit', 'BIT'), ('exp', 'TRANSCENDENTAL'))
SBUF_N = (0, 1, 2, 4, 8, 12, 16, 24, 32, 40, 48, 56, 64, 80, 96, 128)
SWPF_DIST = (0, 4, 8, 16, 32)


def med(M, *args, n=3):
    v = [M.run(*args) for _ in range(n)]; v = [x for x in v if x]
    return statistics.median(v) if v else None


def measure(M, C, T, put, quick):
    clk = C['clock_ghz']['value'] if 'clock_ghz' in C else None
    if 'fma_tp_ns' in C: put('op_tp_ns_FMA', C['fma_tp_ns']['value'], 'derived', 'vector FMA throughput (8 independent chains), measured above')
    if 'fma_lat_ns' in C: put('op_lat_ns_FMA', C['fma_lat_ns']['value'], 'derived', 'vector FMA latency, measured above')
    for probe, items in (('op', VEC), ('iop', SCALAR)):
        for name, cls in items:
            tp = med(M, probe, name, 'tp', n=1 if quick else 3); lat = med(M, probe, name, 'lat', n=1 if quick else 3)
            if tp: put(f'op_tp_ns_{cls}', round(tp, 4), 'measured', f'`{probe} {name} tp`: ns per operation, 8 independent chains (' + ('native-width vector)' if probe == 'op' else 'scalar)'))
            if lat: put(f'op_lat_ns_{cls}', round(lat, 4), 'measured', f'`{probe} {name} lat`: ns per operation in one dependent chain')
    for kind in ('load', 'store'):
        v = med(M, 'ports', kind)
        if v and clk: put(f'{kind}_ports_per_cycle', round(v / clk, 2), 'measured', f'`ports {kind}`: independent L1-resident scalar {kind}s per cycle')
    v = med(M, 'issue')
    if v and clk: put('issue_per_cycle', round(v / clk, 2), 'measured', '`issue`: NOPs per cycle in a hot loop (allocation / front-end width)')
    r, s = med(M, 'branch', 'random'), med(M, 'branch', 'sorted')
    if r and s: put('mispredict_penalty_ns', round(max(0.0, (r - s) / 0.5), 3), 'measured', f'branch loop on random bits (50% mispredicted, {r:.2f} ns/element) minus sorted bits ({s:.2f}), per misprediction')
    for lvl, key in ((2, 'l2_size_bytes'), (3, 'llc_size_bytes')):                                                   # per-level delivery bandwidth: sequential read at a span the level holds
        sz = C[key]['value'] if key in C and C[key]['value'] else None
        if sz and clk:
            bwv = med(M, 'bw', int(sz // 2), 1)
            if bwv: put(('l2' if lvl == 2 else 'llc') + '_serve_bytes_per_cycle', round(bwv / clk, 2), 'measured', f'`bw` at half of the {key[:-11].upper()} size: sequential read, bytes per cycle that level delivers')
    l2 = C['l2_size_bytes']['value'] if 'l2_size_bytes' in C and C['l2_size_bytes'] else None                          # effective LLC: a VM's host cache can be larger than the one it reports; the knee of the sequential-read bandwidth shows it
    if l2 and clk:
        spans = [int(l2) * 2 << k for k in range(0, 12) if int(l2) * 2 << k <= 1 << 29]; bws = {sp: med(M, 'bw', sp, 1, n=1 if quick else 3) for sp in spans}
        far = bws.get(spans[-1]) if spans else None
        if far: put('llc_effective_bytes', max((sp for sp in spans if bws[sp] and bws[sp] >= 1.3 * far), default=int(l2)), 'measured', f'largest span whose sequential-read bandwidth is >= 1.3 x the {spans[-1] >> 20} MiB one ({far:.1f} GB/s): the capacity that really serves reads (a VM host may have a larger cache than it reports)')
    f = med(M, 'fault', 64)
    if f: put('minor_fault_ns', round(f, 1), 'measured', 'first touch of fresh 4 KiB anonymous pages (THP off): minor fault + page zeroing')
    llc = C['llc_size_bytes']['value'] if 'llc_size_bytes' in C and C['llc_size_bytes']['value'] else 32 << 20; span = max(1 << 28, 8 * int(llc))
    T['stream'] = {k: med(M, 'stream', k, span, 1, n=2 if quick else 3) for k in (0, 1, 2, 3)}
    T['stream_span'] = span
    T['sbuf'] = [(n, med(M, 'sbuf', n, 1 << 28, n=2 if quick else 3)) for n in SBUF_N if not quick or n in (0, 4, 16, 32, 48, 64, 96)]
    rows = [(d, 3, nops, med(M, 'swpf', d, 3, nops, 1 << 28, n=2 if quick else 3)) for nops in (128, 256) for d in SWPF_DIST if not quick or d in (0, 8, 16)]
    rows += [(16, h, 128, med(M, 'swpf', 16, h, 128, 1 << 28, n=2)) for h in (2, 1, 0)]
    T['swpf'] = rows


def _err(pairs): return sum(abs(a / b - 1) for a, b in pairs) / len(pairs) if pairs else float('inf')
def _ns(res): hp, c = res; return hp.cycles_to_ns(c)
def _gbs(res): return 64.0 / _ns(res)                                     # one line per iteration


def select(path, C, T, put, quick):
    import core_sim as cs
    out = {}
    pts = [(n, v) for n, v in T.get('sbuf', []) if v]
    if len(pts) >= 4:
        sc = {(0, False): round(100 * _err([(_ns(cs.sim_sbuf(path, {'store_buffer_entries': 0}, n, 1 << 28, random.Random(5))), v) for n, v in pts]), 1)}
        for cand in (24, 32, 48, 56, 64, 72, 96, 114, 128):
            for order in (False, True): sc[(cand, order)] = round(100 * _err([(_ns(cs.sim_sbuf(path, {'store_buffer_entries': cand, 'store_drain_in_order': order}, n, 1 << 28, random.Random(5))), v) for n, v in pts]), 1)
        best = min((c for c in sc if c[0]), key=lambda c: sc[c]); keep = best if sc[best] < 0.9 * sc[(0, False)] else (0, False)
        put('store_buffer_entries', keep[0], 'fitted', f'rule flag: store-buffer capacity (0 = stores are waited for like loads); one cold store + n hot stores per iteration, mean |err| % by (capacity, in-order drain) {sc}; kept only when it beats 0 by 10%')
        put('store_drain_in_order', keep[1], 'fitted', 'rule flag: the buffer drains in program order (total store order); same selection'); out['store_buffer_entries'] = keep
    st = T.get('stream') or {}
    if all(st.get(k) for k in (0, 1, 2, 3)):
        best = None; sc = {}
        for wb, pf in ((True, False), (True, True)):               # write-back is how the caches work (THEORY.md, 2), not a choice; the simpler variant first: it wins ties
            e = _err([(_gbs(cs.sim_stream(path, {'dram_writeback': wb, 'prefetch_stores': pf}, k)), st[k]) for k in (1, 3)]); sc[(wb, pf)] = round(100 * e, 1)
            if best is None or e < best[1] - 0.01: best = ((wb, pf), e)
        (wb, pf), _ = best
        put('dram_writeback', True, 'architecture', 'write-back, write-allocate caches: an evicted dirty line is written one level down, at every boundary (THEORY.md, 2)')
        put('prefetch_stores', pf, 'fitted', f'rule flag: the prefetch engines also train on store streams; store and read-modify-write streams, mean |err| % by (writeback, prefetch_stores) {sc}')
        sn = {nt: round(100 * _err([(_gbs(cs.sim_stream(path, {'dram_writeback': wb, 'prefetch_stores': pf, 'nt_stores_bypass_cache': nt}, 2)), st[2])]), 1) for nt in (False, True)}
        put('nt_stores_bypass_cache', sn[True] < sn[False] - 1.0, 'fitted', f'rule flag: a non-temporal store is write-combined (no read, no fill); non-temporal store stream, |err| % {sn}')
    rows = [(d, nops, v) for d, h, nops, v in T.get('swpf', []) if h == 3 and v]
    if len(rows) >= 4:
        sc = {lvl: round(100 * _err([(_ns(cs.sim_swpf(path, {'sw_prefetch_level': lvl}, d, nops, 1 << 28, random.Random(5))), v) for d, nops, v in rows]), 1) for lvl in (None, 0, 1)}
        best = min(sc, key=lambda l: (sc[l], 0 if l is None else 1 + l)); keep = best if sc[best] < 0.9 * sc[None] else None
        put('sw_prefetch_level', keep, 'fitted', f'rule flag: first cache level a software prefetch fills (None = ignored); random load + NOPs per iteration, prefetch distance 0..32, mean |err| % {sc}; kept only when it beats None by 10%'); out['sw_prefetch_level'] = keep
    return out
