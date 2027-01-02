#!/usr/bin/env python3
"""hw.py's caches and TLBs against DynamoRIO's drcachesim, on the same trace of the same binary. No timing is involved, so a disagreement is a fault of hw.py's (or this script's) handling of
addresses, sets or replacement, not a matter of latency constants.

For each case the misses of ONE warm call are counted:
  drcachesim   cache_simulator and TLB_simulator on the whole process with 2 calls minus the same with 1 call (LOGDS_PROBE_CALLS)
  hw.py        the kernel's accesses of one call, replayed twice; the second pass is counted
Both use the probed sizes and ways, demand accesses only (no prefetcher on either side), LRU (TLBs: drcachesim of DynamoRIO 11.3 only has LFU; the DTLB columns then compare unlike policies and are marked so). Set counts are rounded to powers of two (drcachesim needs that) for both.
Known differences that remain: drcachesim indexes by virtual address (hw.py: L2 and LLC by a physical one, so that it shows conflict misses drcachesim cannot), counts the few instructions around the call, and does not model page walks.

    python cache_check.py --probe BUILD-hw/probe_kernel_cost --constants machine_constants_*.json --out DIR      (mise run hw cachecheck)"""
import argparse, json, math, os, re, subprocess, sys, tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
for p in (HERE, os.path.join(HERE, 'machine_sim', 'portable'), os.path.dirname(HERE)): sys.path.insert(0, p)
import converge as C
import export_names as xn
import pair_hw as P
import build_machine as bm
from machine_sim.hw import AccessKind, GatherDescriptor

LEVELS = ('L1D', 'L2', 'LLC', 'DTLB1', 'DTLB2')
TLB_POLICIES = ('LRU', 'LFU')     # hw.py's own first; the TLB_simulator of DynamoRIO 11.3 accepts only the second


def power_of_two_sets(size, ways, line):
    return ways * line * 2 ** max(0, round(math.log2(max(1.0, size / (ways * line)))))


def misses_of(text, heading):
    """the 'Misses:' count of the first block whose heading starts with `heading`"""
    m = re.search(rf'^\s*{heading}\b[^\n]*stats:\n(?:\s+[^\n]*\n)*?\s+Misses:\s+([\d,]+)', text, re.M)
    if not m: raise RuntimeError(f'no "{heading}" block in the simulator output')
    return int(m[1].replace(',', ''))


def drcachesim(drrun, probe, argv, calls, geom, folder):
    """misses of a whole process that makes `calls` calls"""
    out = os.path.join(folder, str(calls)); os.makedirs(out)
    trace_dir = C.dynamorio_record(probe, argv, drrun, out, calls)
    cfg = os.path.join(folder, 'caches.cfg'); line = geom['line']
    with open(cfg, 'w') as f:
        f.write(f"num_cores 1\nline_size {line}\nL1I {{ type instruction core 0 size 32K assoc 8 parent P2 }}\nL1D {{ type data core 0 size {geom['l1'][0]} assoc {geom['l1'][1]} prefetcher none parent P2 }}\n"
                f"P2 {{ size {geom['l2'][0]} assoc {geom['l2'][1]} prefetcher none parent LLC }}\nLLC {{ size {geom['llc'][0]} assoc {geom['llc'][1]} prefetcher none parent memory }}\n")
    def tool(*args):
        r = subprocess.run([drrun, '-t', 'drmemtrace', '-indir', trace_dir, *args], capture_output=True, text=True)
        if r.returncode: raise RuntimeError(f'{args[1]}: exit {r.returncode}: {r.stderr[-300:]}')
        return r.stdout + r.stderr
    c = tool('-tool', 'cache_simulator', '-config_file', cfg, '-data_prefetcher', 'none')
    for policy in TLB_POLICIES:
        try:
            t = tool('-tool', 'TLB_simulator', '-cores', '1', '-page_size', str(geom['page']), '-TLB_replace_policy', policy, '-TLB_L1D_entries', str(geom['tlb1'][0]), '-TLB_L1D_assoc', str(geom['tlb1'][1]),
                     '-TLB_L2_entries', str(geom['tlb2'][0]), '-TLB_L2_assoc', str(geom['tlb2'][1]))
            break
        except RuntimeError as e:
            if policy == TLB_POLICIES[-1] or 'replacement policy' not in str(e): raise
    return dict(L1D=misses_of(c, 'L1D'), L2=misses_of(c, 'P2'), LLC=misses_of(c, 'LLC'), DTLB1=misses_of(t, 'L1D'), DTLB2=misses_of(t, 'LL')), policy


def kernel_accesses(probe, argv, code, width, drrun):
    """the accesses of one kernel call as gathers, lanes of one instruction merged as converge.py does"""
    starts, ends, _ = code; out = []; cur = None
    def flush():
        for k, a, s in cur or (): out.append(GatherDescriptor(a, [1], [0], s, 0, k != 'L', AccessKind.STORE if k != 'L' else AccessKind.LOAD))
    with C.trace_events(probe, argv, drrun) as (events, loaded_at):
        for kind, a, sz in events:
            if kind == 'I':
                flush(); off = a - loaded_at; k = C.bisect.bisect_right(starts, off) - 1
                cur = [] if k >= 0 and off < ends[k] else None
            elif cur is not None: C.add_access(cur, kind, a, sz, width)
        flush()
    return out


def hw_misses(hp, gathers):
    hp.mem.prefetcher.observe_and_prefetch = lambda *a, **k: []
    for g in gathers: hp.mem.access_gather(g)                      # the previous call
    n = dict.fromkeys(LEVELS, 0)
    for g in gathers:
        for r in hp.mem.access_gather(g):
            n['L1D'] += r.level >= 1; n['L2'] += r.level >= 2; n['LLC'] += r.level >= 3
            n['DTLB1'] += r.tlb_cycles > 0 or r.walk_cycles > 0; n['DTLB2'] += r.walk_cycles > 0
    return n


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--probe', required=True); ap.add_argument('--constants', required=True); ap.add_argument('--out', required=True); ap.add_argument('--drrun')
    ap.add_argument('--per-kernel', type=int, default=2); ap.add_argument('--kernels'); ap.add_argument('--quick', action='store_true')
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True); a.probe = os.path.realpath(a.probe)
    drrun = C.find_drrun(a.drrun)
    if not drrun: raise SystemExit('no drrun: mise run build:dynamorio, or --drrun / $DRRUN')
    vb = C.vector_bytes(a.constants); when = xn.stamp(); model = xn.cpu_model()
    out = lambda ext: os.path.join(a.out, xn.name('cache_check', model, vb, when, ext))
    log = open(out('log'), 'w')
    def say(m): print(m, flush=True); log.write(m + '\n'); log.flush()
    hp, params, _ = bm.platform_from_constants(a.constants); line = params.get('line', 64)
    geom = dict(line=line, page=params.get('page_size', 4096), tlb1=(params.get('dtlb_l1_entries', 64), 4), tlb2=(params.get('dtlb_l2_entries', 1024), params.get('dtlb_l2_assoc', 8)))
    for key, d in (('l1', (32768, 8)), ('l2', (524288, 8)), ('llc', (16777216, 16))):
        ways = params.get(f'{key}_assoc', d[1]); geom[key] = (power_of_two_sets(params.get(f'{key}_size_bytes', d[0]), ways, line), ways)
    say(f"machine: {model}; {vb}-byte vectors; L1D {geom['l1']}, L2 {geom['l2']}, LLC {geom['llc']}, DTLB {geom['tlb1']} + {geom['tlb2']} (bytes or entries, ways); misses of one warm call")
    dpath = os.path.join(a.out, 'descriptors.json')
    subprocess.run([sys.executable, os.path.join(HERE, 'extract.py'), '--root', P.KERNELS, '--out', dpath], check=True, capture_output=True)
    desc = {f"{d['file']}::{d['function']}": d for d in json.load(open(dpath))}
    code = C.kernel_code(a.probe, r'AVX3\w*' if vb == 64 else 'AVX2')
    rows = []
    say(f"{'kernel':14s} {'arguments':22s} " + ' '.join(f'{l + " hw/dr":>17s}' for l in LEVELS))
    cases = C.select_cases(desc, vb // 4, 1 if a.quick else a.per_kernel, a.kernels, large=False)
    if not a.quick:
        big, none = C.beyond_llc(desc, vb // 4, vb, geom['llc'][0], a.kernels)
        cases += big
        say(f"{len(big)} more cases that touch more than the last-level cache" + (f"; none small enough to replay for: {', '.join(none)}" if none else ''))
    failed = []; tlb_policy = None
    for c in cases:
        argv = [c['base']] + [str(x) for x in c['args']] + (['x'] if c['base'] == 'outer' else [])
        hp, _, _ = bm.platform_from_constants(a.constants)
        for level, key in ((hp.mem.l1_data, 'l1'), (hp.mem.l2_unified, 'l2'), (hp.mem.llc, 'llc')): level.size_bytes = geom[key][0]; level.__post_init__()
        try:
            with tempfile.TemporaryDirectory() as d:
                (one, _), (two, policy) = (drcachesim(drrun, a.probe, argv, n, geom, d) for n in (1, 2))
            dr = {l: two[l] - one[l] for l in LEVELS}
            if policy != tlb_policy:
                tlb_policy = policy
                if policy != TLB_POLICIES[0]: say(f"note: this drcachesim has no {TLB_POLICIES[0]} TLB: its DTLB misses use {policy}, hw.py's use {TLB_POLICIES[0]}")
            mine = hw_misses(hp, kernel_accesses(a.probe, argv, code, vb, drrun))
        except (RuntimeError, OSError, MemoryError) as e:      # a large trace that the disk or the memory does not hold must not lose the cases already checked
            failed.append(c); say(f"{c['kernel']:14s} {' '.join(map(str, c['args'])):22s} FAILED: {type(e).__name__}: {str(e)[:300]}"); continue
        rows.append(dict(kernel=c['kernel'], args=c['args'], beyond_llc=c.get('beyond_llc', False), hw=mine, drcachesim=dr))
        say(f"{c['kernel']:14s} {' '.join(map(str, c['args'])):22s} " + ' '.join(f'{f"{mine[l]}/{dr[l]}":>17s}' for l in LEVELS))
    json.dump(dict(machine=model, vector_bytes=vb, geometry=geom, tlb_policy=dict(hw=TLB_POLICIES[0], drcachesim=tlb_policy), rows=rows, failed=[dict(kernel=c['kernel'], args=c['args']) for c in failed]), open(out('json'), 'w'), indent=1)
    say('\nagreement over the cases (misses summed; cases where both count under 64 are noise and left out):')
    for l in LEVELS:
        v = [r for r in rows if max(r['hw'][l], r['drcachesim'][l]) >= 64]
        h = sum(r['hw'][l] for r in v); d = sum(r['drcachesim'][l] for r in v)
        err = sorted(abs(r['hw'][l] - r['drcachesim'][l]) / max(r['hw'][l], r['drcachesim'][l]) for r in v)
        unlike = f'   ({tlb_policy} against {TLB_POLICIES[0]}: not like for like)' if l.startswith('DTLB') and tlb_policy not in (None, TLB_POLICIES[0]) else ''
        say((f"  {l:6s} {len(v):3d} cases  hw.py {h:10d}  drcachesim {d:10d}  median |difference| {100 * err[len(err) // 2]:.0f}%, largest {100 * err[-1]:.0f}%" if v else f'  {l:6s} no case with misses') + unlike)


if __name__ == '__main__':
    main()
