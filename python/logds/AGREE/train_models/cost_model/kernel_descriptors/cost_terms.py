#!/usr/bin/env python3
"""Physics baseline of a kernel from its extracted descriptor and the measured hardware (config/machine.conf): four terms,
   T = max(T_arith, T_load, T_store) + T_other      L1 / port floor per loop iteration (the bottleneck port; divides, sqrt, reductions, L1 gathers on top)
     + w_stream * StreamBytes / B_stream(W)         streaming roof: vector load/store bytes over the measured bandwidth curve at working-set size W
     + w_gather * Gathers * L_chase(W)              latency-bound random row / element starts (the loop's own indirect arrays x trips) over the measured pointer-chase curve
 Arithmetic honours the dependency structure: a loop with k independent carried accumulators costs max(throughput, latency / k) per op (k = 0: no carried dependence -> throughput).
 w_stream, w_gather are fitted (validate_costs.py), not assumed. Names are the canonical roles of param_roles.json (N, nnz, rows, row_nnz, lanes ...).
 read_machine(path) / terms(desc, roles, machine, env, ws_bytes) -> dict(l1_ns, stream_bytes, t_stream_ns (w=1), gathers, t_gather_ns (w=1), parts)
usage: python cost_terms.py descriptors.json machine.conf file::function ws_bytes=.. key=value ...   e.g.  ... sddmm/sddmm_simd.cpp::DotRows ws_bytes=1e6 nnz=20000 contract=128"""
import json, math, os, re, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from features import canonical, evaluate


def tun(m, name, default):
    """Model-shape / heuristic constants (not hardware): override per machine with `param model_<name> <value>` in machine.conf (calibration or hand tuning); the default is the value fitted on the development machine."""
    return m.get('model_' + name, default)


def read_machine(path):
    m = {'lat': {}, 'latp': {}, 'latp4k': {}, 'bw_rd': {}, 'bw_rw': {}, 'bw_wr': {}, 'bw2_rd': {}, 'bw2_rw': {}, 'bw3': {}, 'gust_sort': {}}
    for line in open(path):
        p = line.split('#')[0].split()
        if len(p) == 3 and p[0] == 'param':
            try: v = float(p[2])
            except ValueError: continue
            k = p[1]; m3 = re.fullmatch(r'bw3_(\d+)_(\d+)_(\d+)', k)
            if m3: m['bw3'][(int(m3.group(1)), int(m3.group(2)), int(m3.group(3)))] = v; continue
            m2 = re.fullmatch(r'bw2_(rd|rw)_(\d+)_(\d+)', k)
            if m2: m['bw2_' + m2.group(1)][(int(m2.group(2)), int(m2.group(3)))] = v; continue
            mo = re.fullmatch(r'gust_(rowword|acc2|acc)_(\d+)', k)
            if mo: m.setdefault('gust_orth', {}).setdefault(mo.group(1), {})[int(mo.group(2))] = v; continue
            ms = re.fullmatch(r'gust_sort_(\d+)_(\d+)', k)
            if ms: m['gust_sort'][(int(ms.group(1)), int(ms.group(2)))] = v; continue
            mm = re.fullmatch(r'(lat_ns|latp_ns|latp4k_ns|bw_rd|bw_rw|bw_wr)_(\d+)', k)
            if mm: m[{'lat_ns': 'lat', 'latp_ns': 'latp', 'latp4k_ns': 'latp4k'}.get(mm.group(1), mm.group(1))][int(mm.group(2))] = v
            else: m[k] = v
    m['lanes'] = m.get('simd_f32_lanes', 8.0)
    try:       # OS page size of the profiled machine (config/machine.fingerprint next to the profile): 4 KiB on x86, 16/64 KiB on some ARM64
        for l in open(os.path.join(os.path.dirname(os.path.abspath(path)), 'machine.fingerprint')):
            if l.startswith('page '): m['page_bytes'] = float(l.split()[1])
    except (OSError, ValueError): pass
    for key in ('bw_rd', 'bw_rw', 'bw_wr'):                               # bandwidth cannot rise with the working set: a rise inside one plateau is measurement noise -> running minimum from the small sizes up
        lo = float('inf')
        for k in sorted(m[key]): lo = min(lo, m[key][k]); m[key][k] = lo
    return m


def bw2(m, rw, span, run):
    """chunked bandwidth (GB/s of logical bytes) of random contiguous `run`-byte chunks over a `span`-byte buffer: bilinear in (log2 span, log2 run), flat outside the measured grid (same rule as Machine::chunk_gbs)."""
    g = m['bw2_rw' if rw else 'bw2_rd']
    if not g: return 0.0
    sp = sorted({k[0] for k in g}); rn = sorted({k[1] for k in g})
    ls = min(max(math.log2(max(span, 1.0)), sp[0]), sp[-1]); lr = min(max(math.log2(max(run, 1.0)), rn[0]), rn[-1])
    s0 = max(i for i in range(len(sp) - 1) if sp[i] <= ls) if len(sp) > 1 else 0; r0 = max(i for i in range(len(rn) - 1) if rn[i] <= lr)
    ts = (ls - sp[s0]) / (sp[s0 + 1] - sp[s0]); tr = (lr - rn[r0]) / (rn[r0 + 1] - rn[r0])
    a = g[(sp[s0], rn[r0])] * (1 - tr) + g[(sp[s0], rn[r0 + 1])] * tr; b = g[(sp[s0 + 1], rn[r0])] * (1 - tr) + g[(sp[s0 + 1], rn[r0 + 1])] * tr
    return a * (1 - ts) + b * ts


def bw3(m, touched, span, run):
    """footprint-vs-span bandwidth (GB/s, read): `touched` bytes of distinct random `run`-byte chunks scattered over `span` bytes; trilinear in (log2 touched, log2 span/touched, log2 run), flat outside the grid (same rule as Machine::span_gbs)."""
    g = m['bw3']
    if not g: return 0.0
    ax = [sorted({k[i] for k in g}) for i in range(3)]; x = [math.log2(max(touched, 1.0)), math.log2(max(span, touched, 1.0) / max(touched, 1.0)), math.log2(max(run, 1.0))]
    idx = []
    for i in range(3):
        v = min(max(x[i], ax[i][0]), ax[i][-1]); j = 0
        while j < len(ax[i]) - 2 and v > ax[i][j + 1]: j += 1
        idx.append((j, (v - ax[i][j]) / (ax[i][j + 1] - ax[i][j])))
    tot = 0.0
    for a in (0, 1):
        for b in (0, 1):
            for c in (0, 1):
                w = (idx[0][1] if a else 1 - idx[0][1]) * (idx[1][1] if b else 1 - idx[1][1]) * (idx[2][1] if c else 1 - idx[2][1])
                tot += w * g[(ax[0][idx[0][0] + a], ax[1][idx[1][0] + b], ax[2][idx[2][0] + c])]
    return tot


def cache_edge(m):
    """touched size (bytes) from which random chunks no longer stay cache-resident: the smallest grid size where the 4 KB-run read bandwidth (no span spread) falls below 75% of its smallest-size value. Machine-derived (bw3 axis)."""
    g = m['bw3']
    if not g: return float('inf')
    ts = sorted({k[0] for k in g}); r4 = sorted({k[2] for k in g}); run = min(r4, key=lambda r: abs(r - 12)); r0 = min({k[1] for k in g}); top = g[(ts[0], r0, run)]
    for t in ts:
        if g[(t, r0, run)] < tun(m, 'edge_frac', 0.75) * top: return 2.0 ** t
    return float('inf')


def interp(curve, nbytes):
    """log-log interpolation of {log2 bytes: value}, flat outside."""
    ks = sorted(k for k, v in curve.items() if v > 0)
    if not ks: return 0.0
    x = min(max(math.log2(max(nbytes, 1.0)), ks[0]), ks[-1]); i = max(k for k in ks if k <= x) if x < ks[-1] else ks[-1]
    if i == ks[-1]: return curve[i]
    j = min(k for k in ks if k > i); t = (x - i) / (j - i)
    return math.exp(math.log(curve[i]) + t * (math.log(curve[j]) - math.log(curve[i])))


P_OVERLAP = 2.0
ROB_UOPS = 224          # FALLBACK only (Skylake-SP class) for machine profiles without rob_uops: how many micro-ops of enclosing-loop iterations can be in flight to overlap a short carried-dependency chain
# P_OVERLAP: fixed: T = sqrt(T_L1^2 + T_mem^2). The fitted exponent bounced between 1.8 and 2.5 across runs; over that range the prediction moves < 4% at the crossover and < 1% elsewhere.


import os as _os
NO_RED = bool(_os.environ.get('LOGDS_NO_REDUCE_PROFILE'))      # A/B switch: price a reduction with the old w_red formula
RED_OVERLAP = os.environ.get('LOGDS_NO_RED_OVERLAP') != '1'      # default ON (measured: gate max 96.9% -> 71.2%, dot_rows_rand 41.5/96.9 -> 26.5/66.2, old single-run gate 18.3 -> 17.7%); LOGDS_NO_RED_OVERLAP=1 restores the additive reduction
LINE_BYTES = float(os.environ.get('LOGDS_LINE', '64'))      # cache-line bytes (the minimum a random row start moves); machine value from the profile / sysconf, 64 on x86
ALL_FEATURES = os.environ.get('LOGDS_ALL') == '1'      # every tested feature on for every case (diagnosis mode): layers vgather+exposure, MEM_EXCESS, dot_cells combined-span latency, dot_blocked share_all
MEM_EXCESS = ALL_FEATURES or os.environ.get('LOGDS_MEM_EXCESS') in ('1', '2'); MEM_EXCESS_L1ONLY = os.environ.get('LOGDS_MEM_EXCESS') == '2'      # option under test: the memory term pays only the EXCESS of each array's traffic over the same bytes at the L1 rate (the L1-rate transfer is already inside the compute floor's load/store ops)
LAST_CLS = {}
def terms(desc, roles, m, env, ws_bytes, w_red=2.0, random_frac=None, array_bytes=None, exact=True, pages='4k', scale=1.0, extra_gathers=None, bw_mode='shared', lat_span=True, add_starts=True, rob=None, mem='v4', aligned=False, shared=True, rmw=True, rows='maxg', share_all=False, array_ws=None, lat_span_override=None, lane_barrier=1.0):
    LAST_CLS.clear()
    """T = sqrt(T_L1^2 + T_mem^2),  T_mem = sum over arrays: sequential  bytes_a / B_stream(W)   |   gathered  jumps_a * max(L_par(W_eff,a), B_row,a / B_stream(W)).
    bytes_a: traffic of array a from the per-loop array_ops x trip counts (exact integer trips for concrete sizes when exact=True). jumps_a: random STARTS of contiguous runs (gather_by_array) x random_frac[a] (a data property:
    1.0 = every start random; sortedness of the index array lowers it); the non-random share streams. B_row,a = bytes_a / starts_a. W_eff,a = min(array_bytes[a], jumps_a * max(64, B_row,a)): the part of the array a run really touches
    (default array_bytes = ws_bytes). B_stream(W): bandwidth at the total touched footprint W = sum_a min(array_bytes[a], bytes_a). L_par: parallel-chase curve, 4 KiB pages (default allocator; pages='2m' for huge-page tensors).
    scale: the kernel is called `scale` times (a function the extractor does not inline); extra_gathers: {array: starts} added on top (the caller's row jumps)."""
    PO = tun(m, 'p_overlap', P_OVERLAP)
    if rob is None: rob = m.get('rob_uops', ROB_UOPS)          # measured reorder-buffer size (profile key rob_uops); the constant is only the fallback for profiles without it
    random_frac = random_frac or {}; array_bytes = array_bytes or {}; extra_gathers = extra_gathers or {}
    L = m['lanes']; e = dict(env); e.setdefault('lanes', L); ev = lambda x: evaluate(canonical(desc, roles, x)['flops'], e) if x else 1.0
    tk, gk = ('trips_exact', 'gather_by_array_exact') if exact else ('trips', 'gather_by_array')
    tp, lat = m['op_VFmaTp'], m['op_VFmaLat']; l1 = 0.0; parts = []; bytes_a = {}; gcount = {}; lane_gather = set(); wbytes = 0.0; has_ld = {}; has_st = {}
    pseudo = [{'id': -1, 'classes': desc['fp_outside'].get('classes') or {}, 'trips': (f"(({desc['outside_guard']['step']})-1)/({desc['outside_guard']['step']})" if desc.get('outside_guard') else ''), 'trips_exact': (f"(({desc['outside_guard']['bound']}) % ({desc['outside_guard']['step']}) != 0)" if desc.get('outside_guard') else ''), 'chains': 0, 'array_ops': desc.get('array_ops_outside') or {}, 'gather_by_array': {}, 'gather_by_array_exact': {}}]     # straight-line code outside every loop: once
    # out-of-order overlap of a loop's carried-dependency chain across iterations of the enclosing loop: in flight = ROB / micro-ops per enclosing iteration (rob=0: no overlap, chains are charged at full latency)
    loops = desc['loops']; byid = {l['id']: l for l in loops}; ent = {}; U = {}
    def per_entry(l):
        t = ev(l[tk]) if l.get(tk) else 1.0; p = byid.get(l.get('parent'))
        return t / max(ev(p[tk]), 1e-9) if p is not None and p.get(tk) and ev(p[tk]) > 0 else t
    fr_roles = (roles.get('functions') or {}).get(f"{desc['file']}::{desc['function']}", {})
    def arm(l):       # frequency of the branch arms the loop sits in (roles: "cond:<text>" = probability of the condition being true, in canonical names); unknown condition: the arm is assumed taken
        f = 1.0
        for cnd, side in l.get('cond') or []:
            pe = fr_roles.get('cond:' + cnd)
            if pe is None: continue
            pr = min(1.0, max(0.0, float(evaluate(pe, e)))); f *= pr if side == 'then' else (1.0 - pr)
        return f
    for l in loops: ent[l['id']] = per_entry(l)
    def uops(l):
        if l['id'] in U: return U[l['id']]
        c = l.get('classes') or {}; u = sum(v for kk, v in c.items() if kk in ('arith', 'div', 'sqrt', 'reduce', 'load', 'store', 'gather', 'scatter', 'sload', 'sstore')) + 1
        for ch in loops:
            if ch.get('parent') == l['id']: u += ent[ch['id']] * uops(ch)
        U[l['id']] = u; return u
    def hide(l):
        if not rob: return 1.0
        p = byid.get(l.get('parent')); return max(1.0, rob / (uops(p) if p is not None else uops(l)))
    for lp in loops + pseudo:
        c = lp.get('classes') or {}; trips = (ev(lp[tk]) if lp.get(tk) else 1.0) * scale * (arm(lp) if lp['id'] >= 0 else 1.0)
        for kk_, vv_ in c.items(): LAST_CLS[kk_] = LAST_CLS.get(kk_, 0.0) + vv_ * trips
        k = lp.get('chains', 0); eff = max(tp, lat / (k * (hide(lp) if lp['id'] >= 0 else 1.0))) if k else tp
        arith = c.get('arith', 0) * eff; load = (c.get('load', 0) + c.get('sload', 0)) * m['op_VLoadTp']; store = (c.get('store', 0) + c.get('sstore', 0)) * m['op_VStoreTp']
        other = c.get('div', 0) * m['op_VDivTp'] + c.get('sqrt', 0) * m['op_VSqrtTp'] + c.get('reduce', 0) * (m['op_VReduceTp'] if m.get('op_VReduceTp') and not NO_RED else w_red * m['op_VAddTp'] * math.log2(max(L, 2))) + (c.get('gather', 0) + c.get('scatter', 0)) * m['op_VGatherL1']
        rmw_n = sum(min(o['vload'], o['vstore']) for o in (lp.get('array_ops') or {}).values()) if rmw else 0
        floor = rmw_n * m.get('op_VRmwAligned' if aligned else 'op_VRmwUnaligned', 0.0)          # measured y += a*x loop (2 loads + FMA + store per vector): above the bare port floor because of split-line / 4K-alias accesses
        if RED_OVERLAP and m.get('op_VReduceTp') and not NO_RED:      # the reduction (shuffle port) overlaps the load/FMA-port work of its own iteration; div / sqrt / gather stay additive
            red = c.get('reduce', 0) * m['op_VReduceTp']; it = max(arith, load, store, floor, red) + (other - red)
        else: it = max(arith, load, store, floor) + other
        l1 += trips * it; parts.append(dict(loop=lp['id'], trips=trips, iter_ns=it, chains=k))
        for arr, o in (lp.get('array_ops') or {}).items():
            has_ld[arr] = has_ld.get(arr, 0) + o['vload']; has_st[arr] = has_st.get(arr, 0) + o['vstore']
            b = (o['vload'] + o['vstore'] + o['vgather']) * L * 4 + (o['sload'] + o['sstore']) * 4; bytes_a[arr] = bytes_a.get(arr, 0.0) + trips * b; wbytes += trips * o['vstore'] * L * 4
        for arr, x in (lp.get(gk) or {}).items():
            lanes_per = L if ((lp.get('array_ops') or {}).get(arr) or {}).get('vgather', 0) > 0 else 1
            if lanes_per > 1: lane_gather.add(arr)        # a vector gather (hn::GatherIndex) is L independent element starts, a row gather one run start
            gcount[arr] = gcount.get(arr, 0.0) + min(ev(x) * scale, trips * (lp.get('row_ptrs') or {}).get(arr, 1)) * lanes_per      # a loop that does not run (empty remainder) starts no row run: starts <= its own trips
    for arr, g in extra_gathers.items(): gcount[arr] = gcount.get(arr, 0.0) + g
    if mem in ('grid', 'grid_excess'):
        # one chunked-bandwidth lookup per array: B(span, run) already holds the start latency, the prefetcher warm-up and the sustained rate (mem='grid_excess' subtracts the same lookup at an L1-resident span, which T_L1 already pays).
        # span: arrays that are RE-READ (traffic well above their footprint) share the cache, so they are looked up at the SUM of their footprints; a single-pass array at its own size.
        foot = {a: min(array_bytes.get(a, ws_bytes), b) for a, b in bytes_a.items()}; reused = {a for a, b in bytes_a.items() if b > tun(m, 'reuse_ratio', 1.25) * foot[a]}
        share = sum(foot[a] for a in reused) if shared else 0.0; t_seq = t_row = 0.0; detail = {}; l1ref = 2.0 ** 14
        for arr, b in bytes_a.items():
            rw_a = has_st.get(arr, 0) > 0; logical = b / 2 if (rw_a and has_ld.get(arr, 0) > 0) else b          # an RMW array moves its bytes twice (read + write-back); the table rate is per logical byte
            span = max(share, foot[arr]) if arr in reused else foot[arr]
            g = gcount.get(arr, 0.0); f = random_frac.get(arr, 1.0) if g > 0 else 0.0; jr = f * g; brow = logical / g if g > 0 else 0.0
            tr = ts = 0.0
            if jr > 0:
                tr = jr * brow / bw2(m, rw_a, span, brow)
                if mem == 'grid_excess': tr = max(0.0, tr - jr * brow / bw2(m, rw_a, l1ref, brow))
            seq = logical - jr * brow
            if seq > 0:
                ts = seq / bw2(m, rw_a, span, tun(m, 'stream_run', 65536.0))
                if mem == 'grid_excess': ts = max(0.0, ts - seq / bw2(m, rw_a, l1ref, tun(m, 'stream_run', 65536.0)))
            t_row += tr; t_seq += ts; detail[arr] = dict(bytes=b, starts=jr, row_bytes=brow, span=span, t_row=tr, t_seq=ts, w_eff=span, lg=arr in lane_gather)
        t_mem = t_seq + t_row
        return dict(l1_ns=l1, t_mem_ns=t_mem, t_seq_ns=t_seq, t_row_ns=t_row, touched_bytes=sum(foot.values()), pred_ns=(l1 ** PO + t_mem ** PO) ** (1.0 / PO), t_start_ns=0.0, arrays=detail, parts=parts)
    tot = sum(bytes_a.values()); wfrac = wbytes / tot if tot else 0.0
    touched = sum(min(array_bytes.get(a, ws_bytes), b) for a, b in bytes_a.items()) or ws_bytes          # unique footprint: an array is never touched beyond its size
    wmix = min(1.0, 3 * wfrac); bw_all = (interp(m['bw_rd'], touched) or 1.0) * (1 - wmix) + (interp(m['bw_rw'], touched) or 1.0) * wmix    # read-only -> read curve; Axpy-like (store share 1/3) -> read+write curve (GB/s = bytes per ns)
    foot_a = {a_: min(array_bytes.get(a_, ws_bytes), b_) for a_, b_ in bytes_a.items()}; reused_set = {a_ for a_, b_ in bytes_a.items() if b_ > tun(m, 'reuse_ratio', 1.25) * foot_a[a_]}; share_w = sum(foot_a[a_] for a_ in reused_set)
    tch = {}
    for a_, b_ in bytes_a.items():
        g_ = gcount.get(a_, 0.0); f_ = random_frac.get(a_, 1.0) if g_ > 0 else 0.0
        tch[a_] = min(array_bytes.get(a_, ws_bytes), f_ * g_ * max(LINE_BYTES, b_ / g_)) if g_ * f_ > 0 else foot_a[a_]       # distinct bytes the array's random rows touch (cache footprint); a sequential array: its footprint
    share_t = sum(tch[a_] for a_ in (bytes_a if share_all else reused_set))          # share_all: every concurrently touched operand (index / value streams, output) competes for the same cache, not only the re-read ones
    def bw_of(w):
        return (interp(m['bw_rd'], w) or 1.0) * (1 - wmix) + (interp(m['bw_rw'], w) or 1.0) * wmix
    latc = m['latp4k'] if pages == '4k' else m['latp']; t_seq = t_row = 0.0; detail = {}; t_start = 0.0
    bwL1 = bw_of(2.0 ** 14); l1b = m.get('l1_bytes', 2.0 ** 15)
    def exc(nb, bw_, span_=0.0):
        return max(0.0, nb / bw_ - nb / bwL1) if (MEM_EXCESS and (not MEM_EXCESS_L1ONLY or span_ <= l1b)) else nb / bw_
    for arr, b in bytes_a.items():
        g = gcount.get(arr, 0.0); f = random_frac.get(arr, 1.0) if g > 0 else 0.0; ab = array_bytes.get(arr, ws_bytes)
        if bw_mode == 'shared': bw = bw_of(max(min(ab, b), share_w) if arr in reused_set else min(ab, b))      # arrays that are re-read compete for the same cache: priced at the SUM of their footprints; a single-pass array at its own size
        else: bw = bw_of(min(ab, b)) if bw_mode == 'per_array' else bw_all      # per_array: each array streams at the bandwidth of ITS OWN footprint (a 32 KB array re-read from L1 while another one streams from DRAM)
        if m['bw_wr'] and has_st.get(arr, 0) > 0 and not has_ld.get(arr, 0) and b >= 0.5 * sum(b2 for a2, b2 in bytes_a.items() if array_bytes.get(a2, ws_bytes) >= 2.0 ** 15): bw = interp(m['bw_wr'], min(ab, b))      # a store-only array that IS the kernel's traffic (a fill; a side output hidden behind compute keeps the rw rate): write-allocate + write-back at the measured store-only stream rate
        if g > 0 and f > 0:
            # lat_span: look the latency up at the array's address span instead of the touched volume (TLB / page-walk reach)
            jr = f * g; brow = b / g; weff = min(ab, jr * max(LINE_BYTES, brow))
            tr = jr * max(interp(latc, ab if lat_span else weff), brow / bw)
            if rows in ('max', 'maxg'):       # the larger of the additive-start cost and the footprint-vs-span grid: the grid's per-visit loop overhead (L1) is already inside T_L1, but out of cache its page-walk / miss cost is not
                tt = max(tch[arr], share_t) if (share_all or arr in reused_set) else tch[arr]; abl = (lat_span_override or {}).get(arr, ab); bar = lane_barrier if (arr in lane_gather and abl > m.get('l1_bytes', 2.0 ** 15)) else 1.0       # option under test: latency looked up at an inner-loop footprint (+ a gather barrier factor)
                g3 = bar * jr * brow / bw3(m, tt, max(abl, tt), brow); v4 = jr * brow / bw + bar * jr * interp(latc, abl)
                if g3 > v4 and (rows == 'max' or tt >= cache_edge(m)): ts = (1 - f) * b / bw; t_row += g3; t_seq += ts; detail[arr] = dict(bytes=b, starts=jr, row_bytes=brow, w_eff=tt, t_row=g3, t_seq=ts, lg=arr in lane_gather); continue
            if rows in ('grid3', 'grid3x'):       # one lookup: cache level from the touched bytes (shared by re-read arrays), page reach from the array span, run = bytes per start; start latency and page walks are inside
                tt = max(tch[arr], share_t) if arr in reused_set else tch[arr]; trr = jr * brow / bw3(m, tt, max(ab, tt), brow)
                if rows == 'grid3x': trr = max(0.0, trr - jr * brow / bw3(m, 2.0 ** 15, 2.0 ** 15, brow))      # minus the same chunks in L1 (the probe's own loop cost, already inside T_L1)
                ts = (1 - f) * b / bw; t_row += trr; t_seq += ts; detail[arr] = dict(bytes=b, starts=jr, row_bytes=brow, w_eff=tt, t_row=trr, t_seq=ts, lg=arr in lane_gather); continue
            if add_starts: t_start += jr * ((max(0.0, interp(latc, (lat_span_override or {}).get(arr, ab)) - interp(latc, 2.0 ** 15)) * (lane_barrier if (lat_span_override or {}).get(arr, 0) > m.get('l1_bytes', 2.0 ** 15) else 1.0)) if arr in lane_gather else interp(latc, ab)); tr = exc(jr * brow, bw, min(ab, b))      # a lane gather's L1-resident latency is already inside T_L1 (op_VGatherL1)      # additive: the jump stall is not hidden behind compute; the run's bytes stream at bandwidth
            ts = exc((1 - f) * b, bw, min(ab, b)); t_row += tr; t_seq += ts; detail[arr] = dict(bytes=b, starts=jr, row_bytes=brow, w_eff=weff, t_row=tr, t_seq=ts, lg=arr in lane_gather)
        else:
            wsa = (array_ws or {}).get(arr)
            if wsa and wsa < foot_a[arr] and b > foot_a[arr]:      # two tiers: the first touch of the array's footprint streams at its own span; the re-reads / updates of the same bytes hit the per-call working set (a 4-row slice of Y inside one ChainRows call), not the array span
                bw_cold = bw_of(min(ab, b)); share_ws = sum((array_ws or {}).get(a2, foot_a[a2]) for a2 in reused_set) or wsa
                ts = foot_a[arr] / bw_cold + (b - foot_a[arr]) / bw_of(max(wsa, share_ws))
            else: ts = exc(b, bw, min(ab, b))
            t_seq += ts; detail[arr] = dict(bytes=b, starts=0.0, t_seq=ts)
    for arr, g in extra_gathers.items():
        if arr not in bytes_a and not add_starts: t_row += g * interp(latc, array_bytes.get(arr, ws_bytes))
    t_mem = t_seq + t_row
    if add_starts: pred = (l1 ** PO + t_mem ** PO) ** (1.0 / PO) + t_start + sum(g * interp(latc, array_bytes.get(a, ws_bytes)) for a, g in extra_gathers.items() if a not in bytes_a)
    else: pred = (l1 ** PO + t_mem ** PO) ** (1.0 / PO)
    return dict(l1_ns=l1, t_mem_ns=t_mem, t_seq_ns=t_seq, t_row_ns=t_row, touched_bytes=touched, pred_ns=pred, t_start_ns=t_start, arrays=detail, parts=parts)


if __name__ == '__main__':
    desc = json.load(open(sys.argv[1])); m = read_machine(sys.argv[2]); key = sys.argv[3]
    roles = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'param_roles.json')))
    env = {k: float(v) for k, v in (a.split('=') for a in sys.argv[4:])}; ws = env.pop('ws_bytes', 1e5)
    f, fn = key.split('::'); d = next(x for x in desc if x['file'] == f and x['function'] == fn)
    t = terms(d, roles, m, env, ws)
    print(f"{key}: L1 floor {t['l1_ns']:.1f} ns | memory {t['t_mem_ns']:.1f} ns (sequential {t['t_seq_ns']:.1f}, random rows {t['t_row_ns']:.1f}) | predicted {t['pred_ns']:.1f} ns")
    for a, d_ in t['arrays'].items(): print('   ', a, {k: round(v, 1) for k, v in d_.items()})


GUST_KEYS = ('gust_row_ns', 'gust_word_ns', 'gust_flop_ns', 'gust_spill1_ns', 'gust_spill2_ns', 'gust_out_ns', 'gust_start_overlap')
def gustavson_bitmap(m, M, K, N, nnz_A, nnz_B, flops, nnz_C):
    """spgemm::multiply, BITMAP rows (N/64 < 8 flops per row). Every constant comes from the machine profile (calibrate_gustavson.py writes gust_*); there is no fallback literal:
    a missing key is an error, so a machine without the calibration cannot silently be priced with another machine's numbers.
    T = c_row M + c_word M W + c_flop flops + (c_s1 s1 + c_s2 s2) flops + c_out nnzC  +  nnz_A * overlap * max(0, serial(span_B) - serial(L2)),  W = ceil(N/64), s1/s2 = fraction of the accumulator beyond L1 / L2."""
    miss = [k for k in GUST_KEYS if k not in m]
    if miss: raise KeyError('machine profile lacks Gustavson calibration: ' + ', '.join(miss) + ' (run calibrate_gustavson.py)')
    W = (N + 63) // 64; acc = 4.0 * N; s1 = max(0.0, 1 - m['l1_bytes'] / acc); s2 = max(0.0, 1 - m['l2_bytes'] / acc)
    core = m['gust_row_ns'] * M + m['gust_word_ns'] * M * W + flops * (m['gust_flop_ns'] + m['gust_spill1_ns'] * s1 + m['gust_spill2_ns'] * s2) + m['gust_out_ns'] * nnz_C
    span_B = nnz_B * 8 + 4 * (K + 1)
    start = nnz_A * m['gust_start_overlap'] * max(0.0, interp(m['lat'], span_B) - interp(m['lat'], m['l2_bytes']))
    return core + start


GUST_LIST_KEYS = ('gust_l_row_ns', 'gust_l_out_ns', 'gust_start_overlap')
def sort_ns(m, rb, ra):
    """ns of one std::sort of a list made of ra ascending runs of length rb (calibrated 2D grid gust_sort_<rb>_<ra>): log-linear in the list length n = rb*ra on the two nearest run lengths, then log-linear in rb."""
    g = m['gust_sort']; n = max(1.0, rb * ra)
    if not g: raise KeyError('machine profile lacks the std::sort calibration gust_sort_* (run calibrate_gustavson.py)')
    rbs = sorted({k[0] for k in g}); lr = math.log2(max(1.0, rb))
    def per_elem(r):
        pts = sorted((math.log2(a * r), g[(r, a)] / (a * r)) for (rr, a) in g if rr == r); x = math.log2(n)
        if x <= pts[0][0]: return pts[0][1]
        if x >= pts[-1][0]: return pts[-1][1]
        for (x0, y0), (x1, y1) in zip(pts, pts[1:]):
            if x0 <= x <= x1: return y0 + (y1 - y0) * (x - x0) / (x1 - x0)
    lo = max([r for r in rbs if r <= rb], default=rbs[0]); hi = min([r for r in rbs if r >= rb], default=rbs[-1])
    if lo == hi: return n * per_elem(lo)
    t = (lr - math.log2(lo)) / (math.log2(hi) - math.log2(lo)); return n * (per_elem(lo) * (1 - t) + per_elem(hi) * t)


def orth_ns(m, kind, x):
    """log-log interpolation of an orthogonal-probe curve (acc2: ns per flop of the first-touch update of acc[N] + mark[N] over N floats), clamped at the ends."""
    pts = sorted(m.get('gust_orth', {}).get(kind, {}).items())
    if not pts: raise KeyError('machine profile lacks the orthogonal curve gust_%s_* (run calibrate_gustavson.py)' % kind)
    xs = [math.log2(max(1, p)) for p, _ in pts]; ys = [math.log2(max(1e-3, v)) for _, v in pts]; lx = math.log2(max(1, x))
    if lx <= xs[0]: return 2 ** ys[0]
    if lx >= xs[-1]: return 2 ** ys[-1]
    for k in range(len(xs) - 1):
        if xs[k] <= lx <= xs[k + 1]: return 2 ** (ys[k] + (ys[k + 1] - ys[k]) * (lx - xs[k]) / (xs[k + 1] - xs[k]))


def gustavson_list(m, M, K, N, nnz_A, nnz_B, flops, nnz_C):
    """spgemm::multiply, LIST rows (N/64 >= 8 flops per row): per-row std::sort of the touched list (calibrated 2D curve sort_ns) + flops * acc2(N) (orthogonal probe of the acc[N]+mark[N] first-touch update)
    + two residual coefficients + the B-start term shared with the bitmap path. No literals: a missing key is an error."""
    miss = [k for k in GUST_LIST_KEYS if k not in m]
    if miss: raise KeyError('machine profile lacks Gustavson list-row calibration: ' + ', '.join(miss) + ' (run calibrate_gustavson.py)')
    start = nnz_A * m['gust_start_overlap'] * max(0.0, interp(m['lat'], nnz_B * 8 + 4 * (K + 1)) - interp(m['lat'], m['l2_bytes']))
    return M * sort_ns(m, max(1.0, flops / max(1, nnz_A)), max(1.0, nnz_A / M)) + flops * orth_ns(m, 'acc2', N) + m['gust_l_row_ns'] * M + m['gust_l_out_ns'] * nnz_C + start


def gustavson(m, M, K, N, nnz_A, nnz_B, flops, nnz_C):
    """spgemm::multiply: the kernel's own row-mode test (use_bitmap: N/64 < 8 * flops_row) picks the calibrated bitmap or list model."""
    return (gustavson_bitmap if N / 64 < 8 * flops / M else gustavson_list)(m, M, K, N, nnz_A, nnz_B, flops, nnz_C)


def fresh_output_ns(m, out_bytes, nnz_written, zero_threshold=None):
    """Cost of creating the zero-initialised dense result of a sparse-pattern kernel (FloatBuf::zeroed): blocks >= `model_mmap_bytes` (default 1 MiB, the size at which alloc_zeroed_floats switches to mmap) are untouched zero pages, so only the pages
    that receive a stored cell fault: expected touched pages = P (1 - exp(-nnz/P)) at the measured per-page first-touch+unmap cost (calibrate_alloc.py: page_ns_<log2 bytes>, log-log interpolated); smaller blocks are cleared in place (memset at the rw bandwidth)."""
    thr = tun(m, 'mmap_bytes', 1 << 20)
    if out_bytes < thr: return out_bytes / interp(m['bw_rw'], out_bytes)
    P = out_bytes / m.get('page_bytes', 4096.0); touched = P * (1.0 - math.exp(-nnz_written / P)); curve = {int(k[8:]): v for k, v in m.items() if k.startswith('page_ns_')}
    return touched * interp(curve, out_bytes)


def copy_ns(m, A, L, Bq, tile=16):
    """sddmm.cpp move_last (16x16-tile transpose, scalar stores dst[q*L + l]): elements x per-element cost, where the cost is the calibrated clean value unless the `tile` destination columns (stride 4 L bytes) land on too few L1 sets: with
    s = 64 sets (4 KiB page / 64 B line; `param model_l1_sets`) the 16 addresses cover distinct = |{(i*4L/64) mod s}| sets and conflict when ceil(tile / distinct) > l1_ways (calibrate_copy.py: l1_ways, copy_ns_el_clean/_conflict)."""
    sets = int(tun(m, 'l1_sets', 64)); distinct = len({(i * 4 * L // 64) % sets for i in range(tile)}); conflict = -(-tile // distinct) > m['l1_ways']
    return A * L * Bq * (m['copy_ns_el_conflict'] if conflict else m['copy_ns_el_clean'])


# ---- optional recording of every terms() call (for the scale-weight experiments): LOGDS_DUMP_TERMS=<file.json>; the scoring scripts set CASE = (phase, kernel, params) before predicting a case
CASE = ['', '', '']; REC = [] if os.environ.get('LOGDS_DUMP_TERMS') else None
_terms_impl = terms
_LAYERED = None
def terms(*a, **k):
    global _LAYERED
    spec = 'base+vgather+exposure+stride+pagewalk+coherence' if ALL_FEATURES else os.environ.get('LOGDS_MODEL', 'base')          # layered model (model_stack.py): LOGDS_MODEL=base+vgather+exposure; LOGDS_ALL=1 = every layer
    if spec == 'base': T = _terms_impl(*a, **k)
    else:
        if _LAYERED is None: import model_stack; _LAYERED = model_stack.build(spec)
        T = _LAYERED.terms(*a, **k)
    if REC is not None: REC.append(dict(case=list(CASE), l1=T['l1_ns'], mem=T['t_mem_ns'], seq=T['t_seq_ns'], row=T['t_row_ns'], st=T.get('t_start_ns', 0.0), pred=T['pred_ns'], ws=T.get('touched_bytes', 0.0), cls=dict(LAST_CLS), layers=T.get('layers', []), base=T.get('base_parts')))
    return T
if REC is not None:
    import atexit
    atexit.register(lambda: json.dump(REC, open(os.environ['LOGDS_DUMP_TERMS'], 'w')))
