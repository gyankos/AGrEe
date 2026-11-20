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


def read_machine(path):
    m = {'lat': {}, 'latp': {}, 'latp4k': {}, 'bw_rd': {}, 'bw_rw': {}}
    for line in open(path):
        p = line.split('#')[0].split()
        if len(p) == 3 and p[0] == 'param':
            try: v = float(p[2])
            except ValueError: continue
            k = p[1]; mm = re.fullmatch(r'(lat_ns|latp_ns|latp4k_ns|bw_rd|bw_rw)_(\d+)', k)
            if mm: m[{'lat_ns': 'lat', 'latp_ns': 'latp', 'latp4k_ns': 'latp4k'}.get(mm.group(1), mm.group(1))][int(mm.group(2))] = v
            else: m[k] = v
    m['lanes'] = m.get('simd_f32_lanes', 8.0)
    for key in ('bw_rd', 'bw_rw'):                               # bandwidth cannot rise with the working set: a rise inside one plateau is measurement noise -> running minimum from the small sizes up
        lo = float('inf')
        for k in sorted(m[key]): lo = min(lo, m[key][k]); m[key][k] = lo
    return m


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


def terms(desc, roles, m, env, ws_bytes, w_red=2.0, random_frac=None, array_bytes=None, exact=True, pages='4k', scale=1.0, extra_gathers=None, bw_mode='per_array', lat_span=True, add_starts=True, rob=None):
    """T = sqrt(T_L1^2 + T_mem^2),  T_mem = sum over arrays: sequential  bytes_a / B_stream(W)   |   gathered  jumps_a * max(L_par(W_eff,a), B_row,a / B_stream(W)).
    bytes_a: traffic of array a from the per-loop array_ops x trip counts (exact integer trips for concrete sizes when exact=True). jumps_a: random STARTS of contiguous runs (gather_by_array) x random_frac[a] (a data property:
    1.0 = every start random; sortedness of the index array lowers it); the non-random share streams. B_row,a = bytes_a / starts_a. W_eff,a = min(array_bytes[a], jumps_a * max(64, B_row,a)): the part of the array a run really touches
    (default array_bytes = ws_bytes). B_stream(W): bandwidth at the total touched footprint W = sum_a min(array_bytes[a], bytes_a). L_par: parallel-chase curve, 4 KiB pages (default allocator; pages='2m' for huge-page tensors).
    scale: the kernel is called `scale` times (a function the extractor does not inline); extra_gathers: {array: starts} added on top (the caller's row jumps)."""
    if rob is None: rob = m.get('rob_uops', ROB_UOPS)          # measured reorder-buffer size (profile key rob_uops); the constant is only the fallback for profiles without it
    random_frac = random_frac or {}; array_bytes = array_bytes or {}; extra_gathers = extra_gathers or {}
    L = m['lanes']; e = dict(env); e.setdefault('lanes', L); ev = lambda x: evaluate(canonical(desc, roles, x)['flops'], e) if x else 1.0
    tk, gk = ('trips_exact', 'gather_by_array_exact') if exact else ('trips', 'gather_by_array')
    tp, lat = m['op_VFmaTp'], m['op_VFmaLat']; l1 = 0.0; parts = []; bytes_a = {}; gcount = {}; wbytes = 0.0
    pseudo = [{'id': -1, 'classes': desc['fp_outside'].get('classes') or {}, 'trips': '', 'trips_exact': '', 'chains': 0, 'array_ops': desc.get('array_ops_outside') or {}, 'gather_by_array': {}, 'gather_by_array_exact': {}}]     # straight-line code outside every loop: once
    # out-of-order overlap of a loop's carried-dependency chain across iterations of the enclosing loop: in flight = ROB / micro-ops per enclosing iteration (rob=0: no overlap, chains are charged at full latency)
    loops = desc['loops']; byid = {l['id']: l for l in loops}; ent = {}; U = {}
    def per_entry(l):
        t = ev(l[tk]) if l.get(tk) else 1.0; p = byid.get(l.get('parent'))
        return t / max(ev(p[tk]), 1e-9) if p is not None and p.get(tk) and ev(p[tk]) > 0 else t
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
        c = lp.get('classes') or {}; trips = (ev(lp[tk]) if lp.get(tk) else 1.0) * scale
        k = lp.get('chains', 0); eff = max(tp, lat / (k * (hide(lp) if lp['id'] >= 0 else 1.0))) if k else tp
        arith = c.get('arith', 0) * eff; load = (c.get('load', 0) + c.get('sload', 0)) * m['op_VLoadTp']; store = (c.get('store', 0) + c.get('sstore', 0)) * m['op_VStoreTp']
        other = c.get('div', 0) * m['op_VDivTp'] + c.get('sqrt', 0) * m['op_VSqrtTp'] + c.get('reduce', 0) * w_red * m['op_VAddTp'] * math.log2(max(L, 2)) + (c.get('gather', 0) + c.get('scatter', 0)) * m['op_VGatherL1']
        it = max(arith, load, store) + other; l1 += trips * it; parts.append(dict(loop=lp['id'], trips=trips, iter_ns=it, chains=k))
        for arr, o in (lp.get('array_ops') or {}).items():
            b = (o['vload'] + o['vstore'] + o['vgather']) * L * 4 + (o['sload'] + o['sstore']) * 4; bytes_a[arr] = bytes_a.get(arr, 0.0) + trips * b; wbytes += trips * o['vstore'] * L * 4
        for arr, x in (lp.get(gk) or {}).items(): gcount[arr] = gcount.get(arr, 0.0) + min(ev(x) * scale, trips)      # a loop that does not run (empty remainder) starts no row run: starts <= its own trips
    for arr, g in extra_gathers.items(): gcount[arr] = gcount.get(arr, 0.0) + g
    tot = sum(bytes_a.values()); wfrac = wbytes / tot if tot else 0.0
    touched = sum(min(array_bytes.get(a, ws_bytes), b) for a, b in bytes_a.items()) or ws_bytes          # unique footprint: an array is never touched beyond its size
    wmix = min(1.0, 3 * wfrac); bw_all = (interp(m['bw_rd'], touched) or 1.0) * (1 - wmix) + (interp(m['bw_rw'], touched) or 1.0) * wmix    # read-only -> read curve; Axpy-like (store share 1/3) -> read+write curve (GB/s = bytes per ns)
    def bw_of(w):
        return (interp(m['bw_rd'], w) or 1.0) * (1 - wmix) + (interp(m['bw_rw'], w) or 1.0) * wmix
    latc = m['latp4k'] if pages == '4k' else m['latp']; t_seq = t_row = 0.0; detail = {}; t_start = 0.0
    for arr, b in bytes_a.items():
        g = gcount.get(arr, 0.0); f = random_frac.get(arr, 1.0) if g > 0 else 0.0; ab = array_bytes.get(arr, ws_bytes)
        bw = bw_of(min(ab, b)) if bw_mode == 'per_array' else bw_all      # per_array: each array streams at the bandwidth of ITS OWN footprint (a 32 KB array re-read from L1 while another one streams from DRAM)
        if g > 0 and f > 0:
            # lat_span: look the latency up at the array's address span instead of the touched volume (TLB / page-walk reach)
            jr = f * g; brow = b / g; weff = min(ab, jr * max(64.0, brow))
            tr = jr * max(interp(latc, ab if lat_span else weff), brow / bw)
            if add_starts: t_start += jr * interp(latc, ab); tr = jr * brow / bw      # additive: the jump stall is not hidden behind compute; the run's bytes stream at bandwidth
            ts = (1 - f) * b / bw; t_row += tr; t_seq += ts; detail[arr] = dict(bytes=b, starts=jr, row_bytes=brow, w_eff=weff, t_row=tr, t_seq=ts)
        else: ts = b / bw; t_seq += ts; detail[arr] = dict(bytes=b, starts=0.0, t_seq=ts)
    for arr, g in extra_gathers.items():
        if arr not in bytes_a and not add_starts: t_row += g * interp(latc, array_bytes.get(arr, ws_bytes))
    t_mem = t_seq + t_row
    if add_starts: pred = (l1 ** P_OVERLAP + t_mem ** P_OVERLAP) ** (1.0 / P_OVERLAP) + t_start + sum(g * interp(latc, array_bytes.get(a, ws_bytes)) for a, g in extra_gathers.items() if a not in bytes_a)
    else: pred = (l1 ** P_OVERLAP + t_mem ** P_OVERLAP) ** (1.0 / P_OVERLAP)
    return dict(l1_ns=l1, t_mem_ns=t_mem, t_seq_ns=t_seq, t_row_ns=t_row, touched_bytes=touched, pred_ns=pred, t_start_ns=t_start, arrays=detail, parts=parts)


if __name__ == '__main__':
    desc = json.load(open(sys.argv[1])); m = read_machine(sys.argv[2]); key = sys.argv[3]
    roles = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'param_roles.json')))
    env = {k: float(v) for k, v in (a.split('=') for a in sys.argv[4:])}; ws = env.pop('ws_bytes', 1e5)
    f, fn = key.split('::'); d = next(x for x in desc if x['file'] == f and x['function'] == fn)
    t = terms(d, roles, m, env, ws)
    print(f"{key}: L1 floor {t['l1_ns']:.1f} ns | memory {t['t_mem_ns']:.1f} ns (sequential {t['t_seq_ns']:.1f}, random rows {t['t_row_ns']:.1f}) | predicted {t['pred_ns']:.1f} ns")
    for a, d_ in t['arrays'].items(): print('   ', a, {k: round(v, 1) for k, v in d_.items()})
