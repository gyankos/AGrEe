#!/usr/bin/env python3
"""Batch 1 of the uncovered kernels: DotRowsBlocked, DotCellsVec, OuterRows. Grids timed one process per case (core 0), contexts/footprints DERIVED from the sources (spans.py) + the C++ sketches/arrays of probe_kernel_cost, scored with cost_terms.terms and the ranking metrics.
usage: batch1.py run <set> <out csv> [--reps K]   time (every case is timed in K=3 processes, median; --near-only: only cases near L2/L3) the grids of set 1 / 2 (nothing may be building meanwhile)
       batch1.py score <set> <timings csv>   derive + score (no timing)   [--cases] [--verbose]"""
import csv, json, os, subprocess, sys
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, HERE)
import numpy as np
PROBE = '/tmp/cfg_new/probe_kernel_cost'; KD = HERE
GRIDS = {'1': [('dot_blocked', [20000, n, rows, sh]) for n in (16, 64, 256) for rows in (256, 8192, 65536) for sh in (1, 4)] + \
       [('dot_cells', [20000, n, W, r]) for n in (16, 64, 256) for W in (1024, 32768, 262144) for r in (0, 1)] + \
       [('outer', [a, b]) for a, b in ((64, 64), (256, 1024), (1024, 1024), (4096, 1024), (1024, 16384), (256, 65536), (2048, 4096), (16384, 256), (8, 262144), (65536, 16))],
         '2': [('star_bwd', [m, S, B, ny]) for m in (1, 3) for S, B in ((64, 64), (256, 256), (1024, 1024)) for ny in (16, 64, 256) if S * B * ny * 4 <= 400 << 20] +
              [('chain_tile', [A, B, C, D, z]) for A, B, C, D in ((64, 128, 128, 64), (256, 256, 256, 64), (1024, 64, 256, 256), (64, 1024, 1024, 128), (4096, 32, 64, 32), (256, 512, 64, 512), (16, 256, 1024, 16)) for z in (0, 50)]}
SET = sys.argv[2]; GRID = GRIDS[SET]; sys.argv = sys.argv[:2] + sys.argv[3:]
if sys.argv[1] == 'run':
    with open(sys.argv[2], 'w', newline='') as f:
        w = csv.writer(f); w.writerow(['kernel', 'params', 'ws_bytes', 'measured_ns', 'arrays', 'raw_ns', 'clock_ref', 'machine'])
        REPS = int(sys.argv[sys.argv.index('--reps') + 1]) if '--reps' in sys.argv else 3      # extra processes for cases whose arrays sit near a cache size (page placement of a fresh process moves the time by +-20%)
        NEAR = (1.49e6, 26.7e6)                                                              # model L2 / L3 bytes: a case is "near" when its working set or largest array is within 0.5x..2x of one
        import reprofile; reprofile.ensure_profile(PROBE); MACH = reprofile.machine_id(PROBE)
        import clockref; from cost_terms import read_machine; MM = read_machine(os.environ.get('MACHINE_CONF', '/home/claude/agree/config/machine.conf'))
        def once(k, a):
            c0 = clockref.clock(PROBE)
            r = subprocess.run(['taskset', '-c', '0', PROBE, k] + [str(x) for x in a] + (['x'] if k == 'outer' else []), capture_output=True, text=True)
            if r.returncode: return None, r
            c1 = clockref.clock(PROBE)
            line = [l for l in r.stdout.splitlines() if l.startswith(k + ',')][-1].split(',')
            c = 0.5 * (c0 + c1); line = line + [c, clockref.stable(c0, c1)]        # [..., ns, flops, ws_bytes, clock, stable]
            return line, r
        for k, a in GRID:
            line, r = once(k, a)
            if line is None: print('FAIL', k, a, r.stderr[-200:]); continue
            arrs = [l.split() for l in r.stderr.splitlines() if l.startswith('array ')]; arrays = ';'.join(f'{x[1]}={x[2]}' for x in arrs)
            sizes = [float(line[-3])] + [float(x[2]) for x in arrs if x[2].replace('.', '', 1).isdigit()]      # the working set and every array: any of them near a cache size makes the case placement-sensitive
            lines = [line]
            if '--near-only' not in sys.argv or any(0.5 <= z / c <= 2.0 for z in sizes for c in NEAR):
                for _ in range(REPS - 1):
                    l2, _r = once(k, a)
                    if l2 is not None: lines.append(l2)
            good = [l for l in lines if l[-1]] or lines       # reps whose clock state did not change while the case ran (all of them if none qualifies)
            norm = sorted((float(l[-5]) * clockref.scale(MM, l[-2], float(l[-3])), float(l[-5]), l[-2]) for l in good); med, raw, clk = norm[len(norm) // 2]; nss = [x[0] for x in norm]
            w.writerow([k, ' '.join(str(x) for x in a), line[-3], med, arrays, raw, clk, MACH]); f.flush()
            print(k, a, 'reps', len(nss), f'of {len(lines)}', 'ns' if len(nss) == 1 else f'ns {[round(x) for x in nss]}', flush=True)
    sys.exit(0)

# ---- score ----
CLI = list(sys.argv); VERB = '--verbose' in sys.argv; sys.argv = ['x', '/tmp/pg_desc.json', '/home/claude/agree/src/computation_graph/components/nodes/ForeSum/kernels', os.environ.get('MACHINE_CONF', '/home/claude/agree/config/machine.conf'), sys.argv[2]]
src = open(os.path.join(KD, 'probegen/compare_derived.py')).read().split("PAT = {")[0]
exec(src)
from probegen.spans import passthrough
full = open(os.path.join(KD, 'probegen/compare_derived.py')).read(); exec(full[full.index('def sketches'):full.index('FRAC = ')])
KEYS = dict(dot_blocked='sddmm/sddmm_simd.cpp::DotRowsBlocked', dot_cells='sddmm/sddmm_simd.cpp::DotCellsVec', outer='outer/outer_simd.cpp::OuterRows', star_bwd='dense/dense_fused_simd.cpp::StarBwdRS', chain_tile='dense/dense_fused_simd.cpp::ChainTile')
ROW = 'outer/outer_simd.cpp::Row'
PAT = {k: patterns(nodes[v], D(v)) for k, v in KEYS.items() if k in {x[0] for x in GRID}}; ROWPAT = patterns(nodes[ROW], D(ROW))
sites = extract_dir(kdir); SITES = {k: sites[next(i for i in sites if f'{i[0]}::{i[1]}' == v)] for k, v in KEYS.items() if k in PAT}
if 'outer' in PAT: PAT['outer'].update(passthrough(D(KEYS['outer']), PAT['outer'], SITES['outer'], ROWPAT, D(ROW)))
SW = SeqW(m); ROWCV = {}; FEAT = {}; BLOCKEQ = {}; BASEK = {'dot_blocked': 'dot_blocked', 'dot_cells': 'dot_cells', 'outer': 'outer'}


def envof(k, a):
    if k == 'dot_blocked': return dict(nnz=a[0], contract=a[1], lanes=m['lanes'])
    if k == 'dot_cells': return dict(nnz=a[0], contract=a[1], stride=a[2], lanes=m['lanes'])
    if k == 'star_bwd': return dict(groups=a[1], blocks=a[2], arity=a[0], N=a[3], lanes=m['lanes'])
    if k == 'chain_tile': return dict(rows=a[0], contract=a[1], N=a[2], len=a[3], fused_rows=4, arity=2, cw=min(2 * m['lanes'], a[2]), lanes=m['lanes'], ldx=a[1])
    return dict(rows=a[0], len=a[1], lanes=m['lanes'])


def DCKW(k, a, m):      # option under test: the dot_cells gather latency looked up at the inner t-loop footprint (L cells x n steps x one line of A and of B) instead of the array span
    if k == 'dot_cells' and '--dcsum' in CLI:       # option under test: the gather latency looked up at the COMBINED random-touched span of A and B (both compete for the same cache levels), not at each array's own span
        tot = 2.0 * a[1] * a[2] * 4; return dict(lat_span_override={'A': tot, 'B': tot})
    if '--shareall' in CLI and k == 'dot_blocked': return dict(share_all=True)
    if k != 'dot_cells' or '--dcws' not in CLI: return {}
    L = int(m['lanes']); n = a[1]; W = a[2]; inner = L * n * (min(64, 4 * W) + min(64, 4 * W)); eff = min(2 * W * 4 * n, max(32768, inner))
    return dict(lat_span_override={'A': eff, 'B': eff}, lane_barrier=1.45 if '--dcbar' in CLI else 1.0)
verbose = VERB; res = {}
import reprofile as _rp; _rp.warn_if_foreign(timf)
for r in csv.DictReader(open(timf)):
    k = r['kernel']; a = [int(x) for x in r['params'].split()]; y = float(r['measured_ns']); real = {p.split('=')[0]: float(p.split('=')[1]) for p in r['arrays'].split(';')}
    import cost_terms as _ct; _ct.CASE[:] = ['derived', k, r['params']]
    st = sketches(k, a) if k in BASEK and k != 'outer' else {}; env = envof(k, a); d = D(KEYS[k])
    ab, fr, pg = footprint(d, roles, PAT[k], env, st, SW)
    P = BLOCKEQ.get((k, tuple(a)), 1.0) if k == 'dot_blocked' else None       # share of aligned blocks whose A offsets are all equal; 1 - P = the frequency of the guard `offA[e+q] != oa` (roles: cond:... = unshared)       # guarded path (offA[e+1..e+3] == offA[e]): its measured frequency on the real offA (C++ blockeq line)
    ctx = forward(g, roles, None, nid[KEYS[k]], {**env, 'lanes': m['lanes']}, array_bytes=ab, array_frac=fr)
    def ws_of(c, x):       # per-call working set of the callee's arrays (its own derived spans at the callee's environment): the reuse tier of terms()
        if '--no-split' in CLI: return None
        key = g.name.get(c)
        if key is None or key not in nodes: return None
        pc = {a: pt for a, pt in patterns(nodes[key], D(key)).items() if pt['kind'] in ('direct', 'affine')}
        try: w, _, _ = footprint(D(key), roles, pc, {**x.env, 'lanes': m['lanes']}, {}, SW)
        except Exception: return None
        return {a: v for a, v in w.items() if v < x.array_bytes.get(a, 1e30)}
    Ts = [terms(g.node[c], roles, m, x.env, float(r['ws_bytes']), array_bytes=x.array_bytes, random_frac=x.array_frac, scale=x.scale, extra_gathers=x.gathers, array_ws=ws_of(c, x), **DCKW(k, a, m)) for c, xs in ctx.items() for x in xs]; pred = sum(T['pred_ns'] * ((1.0 - P) if (P is not None and x.scale > 100) else 1.0) for T, x in zip(Ts, [x for c, xs in ctx.items() for x in xs]))
    if P is None: pred += terms(d, roles, m, env, float(r['ws_bytes']), array_bytes=ab, random_frac=fr, **DCKW(k, a, m))['pred_ns']      # the root's own work (zero for a pure dispatcher like OuterRows)
    else: pred += terms(d, roles, m, {**env, 'nnz': env['nnz'] * P, 'unshared': (1.0 if '--noarm' in CLI else 0.0)}, float(r['ws_bytes']), array_bytes=ab, random_frac=fr)['pred_ns']
    if P is not None and P < 1.0: pred += terms(d, roles, m, {**env, 'nnz': env['nnz'] * (1.0 - P), 'contract': 0, 'unshared': 1.0}, float(r['ws_bytes']), array_bytes=ab, random_frac=fr)['pred_ns']      # the unshared blocks still pay the root's per-block work (prefetch, guard), not its contraction loop          # the blocked path of the root runs for the share P of the cells
    if os.environ.get('LOGDS_DEBUG_CASE') == k + ' ' + r['params']:
        print('ROOT', {a2: (int(v['bytes']), round(v.get('starts', 0)), int(v.get('w_eff', 0)), round(v.get('t_row', 0)), round(v.get('t_seq', 0))) for a2, v in terms(d, roles, m, {**env, 'nnz': env['nnz'] * P, 'unshared': 0.0}, float(r['ws_bytes']), array_bytes=ab, random_frac=fr)['arrays'].items()}, 'fr', fr)       # per-call breakdown of one case
        print('CASE', k, a, 'P', P, 'ws', r['ws_bytes'], 'real', real)
        for T, (c_, x_) in zip(Ts, [(c_, x_) for c_, xs_ in ctx.items() for x_ in xs_]): print('  call', c_, 'scale', x_.scale, 'T l1 %.0f seq %.0f row %.0f st %.0f pred %.0f' % (T['l1_ns'], T['t_seq_ns'], T['t_row_ns'], T['t_start_ns'], T['pred_ns']), {a2: (int(v['bytes']), round(v.get('starts', 0)), int(v.get('w_eff', 0))) for a2, v in T['arrays'].items()})
    res.setdefault(k, []).append((y, pred, ab, real, fr))
    if _ct.REC is not None: _ct.REC.append(dict(final=pred, y=y, case=['final', k, r['params']]))
    if '--cases' in CLI: print(f'{k:12s} {r["params"]:22s} meas {y:11.0f} pred {pred:11.0f} {100*(pred/y-1):+6.0f}%')
    if verbose and len(res[k]) == 1: print(k, a, {p: (int(ab[p]), int(real[p])) for p in ab if p in real}, {p: round(v, 2) for p, v in fr.items()}, 'pred', int(pred), 'meas', int(y))
print(f'{"kernel":12s} {"n":>3s} {"med/max |err|":>16s}  {"span derived/real (med)":>24s}')
for k, v in res.items():
    y = np.array([x[0] for x in v]); p = np.array([x[1] for x in v]); e = abs(p / y - 1)
    sr = [x[2][q] / x[3][q] for x in v for q in x[2] if q in x[3] and x[3][q] > 0]
    print(f'{k:12s} {len(y):3d} {100*np.median(e):7.1f}% /{100*e.max():6.1f}%  {np.median(sr):24.3f}  (min {min(sr):.3f} max {max(sr):.3f})')
