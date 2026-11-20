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
    m = {'lat': {}, 'latp': {}, 'bw_rd': {}, 'bw_rw': {}}
    for line in open(path):
        p = line.split('#')[0].split()
        if len(p) == 3 and p[0] == 'param':
            try: v = float(p[2])
            except ValueError: continue
            k = p[1]; mm = re.fullmatch(r'(lat_ns|latp_ns|bw_rd|bw_rw)_(\d+)', k)
            if mm: m[{'lat_ns': 'lat', 'latp_ns': 'latp'}.get(mm.group(1), mm.group(1))][int(mm.group(2))] = v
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


def terms(desc, roles, m, env, ws_bytes, w_red=2.0, random_frac=None):
    """random_frac: {array name: fraction of its gathers that are really random starts} (default 1.0 = every gather random, the worst case). It is a DATA property (sortedness / locality of the index array), not derivable from the source."""
    random_frac = random_frac or {}
    L = m['lanes']; e = dict(env); e.setdefault('lanes', L); ev = lambda x: evaluate(canonical(desc, roles, x)['flops'], e) if x else 1.0
    tp, lat = m['op_VFmaTp'], m['op_VFmaLat']; l1 = 0.0; sbytes = 0.0; gathers = 0.0; wbytes = 0.0; parts = []
    pseudo = [dict(id=-1, classes=desc['fp_outside'].get('classes') or {}, trips='', chains=0, n_gathers=0)]     # straight-line code outside every loop: once
    for lp in desc['loops'] + pseudo:
        c = lp.get('classes') or {}; trips = ev(lp['trips']) if lp.get('trips') else 1.0
        k = lp.get('chains', 0); eff = max(tp, lat / k) if k else tp
        arith = c.get('arith', 0) * eff; load = (c.get('load', 0) + c.get('sload', 0)) * m['op_VLoadTp']; store = (c.get('store', 0) + c.get('sstore', 0)) * m['op_VStoreTp']
        other = c.get('div', 0) * m['op_VDivTp'] + c.get('sqrt', 0) * m['op_VSqrtTp'] + c.get('reduce', 0) * w_red * m['op_VAddTp'] * math.log2(max(L, 2)) + c.get('gather', 0) * m['op_VGatherL1'] + c.get('scatter', 0) * m['op_VGatherL1']
        it = max(arith, load, store) + other; l1 += trips * it
        sbytes += trips * ((c.get('load', 0) + c.get('store', 0)) * L * 4 + (c.get('sload', 0) + c.get('sstore', 0)) * 4); wbytes += trips * c.get('store', 0) * L * 4
        gathers += sum(random_frac.get(arr, 1.0) * ev(x) for arr, x in (lp.get('gather_by_array') or {}).items()); parts.append(dict(loop=lp['id'], trips=trips, iter_ns=it, chains=k))
    wfrac = wbytes / sbytes if sbytes else 0.0                                              # share of the vector traffic that is stores: a lone scalar store (out[e] = ..) does not make a kernel a read+write stream
    bw_rd, bw_rw = interp(m['bw_rd'], ws_bytes) or 1.0, interp(m['bw_rw'], ws_bytes) or 1.0
    bw = bw_rd * (1 - min(1.0, 3 * wfrac)) + bw_rw * min(1.0, 3 * wfrac)                     # read-only -> read curve; Axpy-like (store share 1/3) -> the measured read+write curve   (GB/s = bytes per ns)
    t_stream = sbytes / bw
    return dict(l1_ns=l1, stream_bytes=sbytes, t_stream_ns=t_stream, gathers=gathers, t_gather_ns=gathers * interp(m['lat'], ws_bytes), t_gather_par_ns=gathers * interp(m['latp'], ws_bytes), parts=parts)


def predict_zero_fit(t, m):
    """No fitted parameter: T = (T_L1^p + T_stream^p)^(1/p) + gathers * L_parallel(W), p = the measured overlap exponent (machine.conf overlap_p)."""
    p = m.get('overlap_p', 3.0)
    return (t['l1_ns'] ** p + t['t_stream_ns'] ** p) ** (1.0 / p) + t['t_gather_par_ns']


if __name__ == '__main__':
    desc = json.load(open(sys.argv[1])); m = read_machine(sys.argv[2]); key = sys.argv[3]
    roles = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'param_roles.json')))
    env = {k: float(v) for k, v in (a.split('=') for a in sys.argv[4:])}; ws = env.pop('ws_bytes', 1e5)
    f, fn = key.split('::'); d = next(x for x in desc if x['file'] == f and x['function'] == fn)
    t = terms(d, roles, m, env, ws)
    print(f"{key}: L1 floor {t['l1_ns']:.1f} ns | stream {t['stream_bytes']:.0f} B -> {t['t_stream_ns']:.1f} ns | gathers {t['gathers']:.0f} -> {t['t_gather_ns']:.1f} ns (all at weight 1)")
