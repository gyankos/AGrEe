#!/usr/bin/env python3
"""Measure the constants of THIS machine for the generic machine simulator (machine_sim/hw.py). Needs Python 3 and the project's CMake build (target probe_machine, built with the compiler of that build, SIMD through Highway); Linux.
usage: calibrate_machine.py [--out machine_constants.json] [--core N] [--quick] [--build DIR]
Every constant is written with its provenance (os = sysfs / sysconf, measured = a probe, derived = computed from measured values) and the method. No constant is taken from a table of CPUs. The one
table used is the port WIRING: which execution ports a class may use, from llvm-mca's scheduling model when it is installed, stored apart under "layout" with the OS's view of the hierarchy (layout.py).
What is measured: latency ladder (cache sizes by knee, plateau latencies, DRAM latency), memory-level parallelism (fill buffers), DRAM bandwidth, TLB reach and latencies, L1 associativity
(only if sysfs lacks it), FMA latency / throughput, core clock, reorder window and scheduler (waiting-uop) window. What is NOT measured (generic defaults in the simulator, reported as such): L2 / LLC associativity when sysfs
lacks them, prefetcher geometry, page-walk cache size, number of page walkers, nested-walk factor."""
import argparse, contextlib, glob, json, math, os, platform, shutil, statistics, subprocess, sys, tempfile, time

HERE = os.path.dirname(os.path.abspath(__file__))


def build_dir(arg=None):
    """the CMake build directory whose compiler measures: --build DIR or $LOGDS_BUILD. No default: a silent fallback to some other build would time the probes with another compiler."""
    d = arg or os.environ.get('LOGDS_BUILD')
    if not d: raise SystemExit('no build directory: pass --build <CMake build dir> or set LOGDS_BUILD (the compiler of that build compiles the probes, e.g. a build configured with -DCMAKE_CXX_COMPILER=icpx)')
    return os.path.abspath(d)


def probe_binary(build):
    """probe_machine of the project's CMake build: the target is (re)built through CMake when missing or older than its source; the compiler, flags and SIMD target are whatever that build was configured with
    (configure once, e.g.  cmake -S <repo> -B <build> -DCMAKE_BUILD_TYPE=Release -DCMAKE_CXX_COMPILER=icpx ...) and the binary reports them itself (`probe_machine buildinfo`). Python knows nothing about compilers."""
    print(f'probe_machine of {build}: checking', flush=True)
    exe = os.path.join(build, 'probe_machine'); src = os.path.join(HERE, 'probes.cpp')
    if not os.path.exists(os.path.join(build, 'CMakeCache.txt')): raise SystemExit(f'{build} is not a configured CMake build directory of the project')
    if not os.path.exists(exe) or os.path.getmtime(exe) < os.path.getmtime(src):
        if subprocess.run(['cmake', '--build', build, '--target', 'probe_machine']).returncode: raise SystemExit('building target probe_machine failed (is the project configured with LOGDS_BUILD_EXAMPLES=ON?)')
    if not os.path.exists(exe): raise SystemExit(f'{exe} not found after the build')
    info = {'build': build, 'binary': exe}
    for l in subprocess.run([exe, 'buildinfo'], capture_output=True, text=True, timeout=60, stdin=subprocess.DEVNULL, env={k: v for k, v in os.environ.items() if k != 'LOGDS_PROBE_CPU'}).stdout.splitlines():
        k, _, v = l.partition(','); info[k] = v
    if info.get('optimized') != '1': print('WARNING: probe_machine was built without NDEBUG (not a Release build): timings are unoptimised')
    return exe, info


class Machine:
    def __init__(self, exe, compiler, core, prefix=None):
        self.core = core; self.prefix = prefix; self.exe = exe; self.compiler = compiler

    def run(self, *args, timeout=600):
        # job prefix = the project's (bench_cores.exec_prefix: taskset, inside the shield when there is one); the probe verifies affinity and the cpu it ran on (LOGDS_PROBE_CPU)
        core = self.core; env = dict(os.environ, LOGDS_PROBE_CPU=str(core))
        cmd = (self.prefix or ['taskset', '-c', str(core)]) + [self.exe, *map(str, args)]
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, env=env)
        if r.returncode == 3: raise SystemExit('PINNING FAILED: ' + r.stderr.strip())
        if r.returncode: return None
        return float(r.stdout.strip().splitlines()[-1].split(',')[1])

    def run_lines(self, *args, root=False, timeout=900):
        """all output lines of a multi-line probe; root: inside the pinned prefix through `sudo -n` (physical addresses from pagemap), affinity is inherited"""
        core = self.core; env = dict(os.environ, LOGDS_PROBE_CPU=str(core))
        cmd = (root_prefix(self.prefix, core) if root else (self.prefix or ['taskset', '-c', str(core)])) + [self.exe, *map(str, args)]
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, env=env)
        if r.returncode == 3: raise SystemExit('PINNING FAILED: ' + r.stderr.strip())
        return r.stdout.splitlines(), r.returncode, r.stderr.strip()[-300:]


def root_prefix(prefix, core):
    """the pinned prefix of bench_cores, run as root: the shielded forms already start with sudo but drop back to the invoking user (`sudo -n -u USER env ...`) inside
    a scope without a terminal, where a nested `sudo -n` cannot reuse the cached credentials. Remove that drop instead of nesting; unshielded: one sudo in front."""
    p = list(prefix or ['taskset', '-c', str(core)]); env = ['env', f'LOGDS_PROBE_CPU={core}']
    if p and p[0] == 'sudo':
        if '-u' in p:                                                                      # systemd backend: ... -- sudo -n -u USER env -C DIR VAR=... taskset -c N
            i = p.index('-u'); j = i - 1
            while j > 0 and p[j] != 'sudo': j -= 1
            k = p.index('taskset', i); p = p[:j] + p[k:]
        t = p.index('taskset'); return p[:t] + env + p[t:]
    return ['sudo', '-n'] + env + p


def environment(core):
    """What could disturb timing on the pinned core: SMT sibling, governor, other load. Recorded in the report; warnings are printed, nothing is changed."""
    def rd(path):
        try: return open(path).read().strip()
        except OSError: return None
    base = f'/sys/devices/system/cpu/cpu{core}'
    sib = rd(base + '/topology/thread_siblings_list'); gov = rd(base + '/cpufreq/scaling_governor'); load = os.getloadavg()[0] if hasattr(os, 'getloadavg') else None
    w = []
    if sib and (',' in sib or '-' in sib): w.append(f'CPU {core} has SMT sibling(s) [{sib}]: keep them idle, or timings include sibling interference')
    if gov and gov != 'performance': w.append(f'frequency governor is {gov} (not performance): the clock may change during a run')
    if load is not None and load > 0.5: w.append(f'load average {load:.2f}: the machine is not idle')
    return dict(core=core, smt_siblings=sib, governor=gov, load1=load, warnings=w)


def sysfs_caches():
    out = {}
    for d in sorted(glob.glob('/sys/devices/system/cpu/cpu0/cache/index*')):
        def rd(f):
            try: return open(os.path.join(d, f)).read().strip()
            except OSError: return None
        lvl, typ, size, ways, line = rd('level'), rd('type'), rd('size'), rd('ways_of_associativity'), rd('coherency_line_size')
        if not size or typ == 'Instruction': continue
        mult = {'K': 1 << 10, 'M': 1 << 20, 'G': 1 << 30}.get(size[-1], 1); b = int(size[:-1] if size[-1] in 'KMG' else size) * mult
        out[int(lvl)] = dict(bytes=b, ways=int(ways) if ways else None, line=int(line) if line else None)
    return out


def plateaus(ladder, jump=1.35, min_points=2):
    """[(first span, last span, median ns)] of the latency ladder: a new level starts when the latency exceeds `jump` x the running plateau median; segments shorter than `min_points` are transitions"""
    segs = []; cur = []
    for span, ns in ladder:
        if cur and ns > jump * statistics.median(v for _, v in cur[-3:]): segs.append(cur); cur = []
        cur.append((span, ns))
    if cur: segs.append(cur)
    return [(sg[0][0], sg[-1][0], statistics.median(v for _, v in sg)) for sg in segs if len(sg) >= min_points]


def line_bytes():
    try: return int(open('/sys/devices/system/cpu/cpu0/cache/index0/coherency_line_size').read())
    except (OSError, ValueError): return 64


def main():
    sys.path.insert(0, HERE); from pinning import pinned
    ap = argparse.ArgumentParser(); ap.add_argument('--out', default='machine_constants.json'); ap.add_argument('--events', default=None, help='append one JSON line per stored constant (name, value, prov, method) while the probes run: the GUI follows it'); ap.add_argument('--core', default='auto', help="'auto' (bench_cores: fastest physical core, cpu 0 avoided) or a logical cpu number"); ap.add_argument('--quick', action='store_true')
    ap.add_argument('--governor', action='store_true', default=None, help='performance governor on the core and its SMT siblings for the run (sudo; or GOVERNOR=1)')
    ap.add_argument('--shield', action='store_true', default=None, help='isolate the core and its SMT siblings for the run (bench_cores.shield, needs sudo)'); 
    ap.add_argument('--build', default=None, help='CMake build directory of the project (default $LOGDS_BUILD or /tmp/cfg_new); its compiler builds and defines the probes'); a = ap.parse_args()
    if not hasattr(os, 'sched_setaffinity'): raise SystemExit('this platform cannot pin processes (os.sched_setaffinity missing); results would not be trustworthy')
    print('choosing the core to time on (a few seconds per physical core)', flush=True)
    with pinned(a.core, a.shield, a.governor) as pin: run(a, pin)


def run(a, pin):
    core = pin.core
    exe, compiler = probe_binary(build_dir(a.build)); M = Machine(exe, compiler, core, pin.prefix); C = {}; T = {}; ENV = environment(core); ENV.update(selected_by=pin.how, shielded=pin.shielded, governor_set=pin.governor, siblings_idle=[s for s in pin.siblings if s != core])
    for w in ENV['warnings']: print('WARNING:', w)
    ev = open(a.events, 'a') if getattr(a, 'events', None) else None; seq = [0]
    def put(name, value, prov, method):
        C[name] = dict(value=value, prov=prov, method=method)
        if ev: seq[0] += 1; ev.write(json.dumps(dict(seq=seq[0], t=time.time(), name=name, value=value, prov=prov, method=method)) + '\n'); ev.flush()   # GUI: the Machine tab follows this file
        print(f'  {name:22s} {value!s:>14s}  [{prov}] {method}', flush=True)
    print(f"calibrating on core {core}; probe_machine: {M.compiler.get('buildinfo')} ({M.compiler.get('target')}), build {M.compiler['build']}")
    vb = M.run('vbytes'); put('vector_bytes', int(vb), 'measured', 'bytes of one Highway vector (the widest the CPU supports, run-time dispatch)') if vb else None
    put('line', line_bytes(), 'os', 'sysfs coherency_line_size (64 if absent)'); put('page_size', os.sysconf('SC_PAGESIZE'), 'os', 'sysconf')
    try: huge = int(open('/sys/kernel/mm/transparent_hugepage/hpage_pmd_size').read()); put('huge_page_size', huge, 'os', 'sysfs transparent_hugepage')
    except OSError: huge = 2 << 20
    try: thp_mode = open('/sys/kernel/mm/transparent_hugepage/enabled').read(); thp_ok = '[never]' not in thp_mode
    except OSError: thp_mode, thp_ok = 'unknown', False
    thp = 1 if thp_ok else 0; T['thp_mode'] = thp_mode.strip(); caches = sysfs_caches(); T['sysfs_caches'] = caches
    # ---- clock, FMA ------------------------------------------------------------------------------------------------------------------------------------------------
    clk = M.run('clock'); fl, ft = M.run('fma', 'lat'), M.run('fma', 'tp')
    if clk: put('clock_ghz', round(clk, 4), 'measured', 'dependent register-add chain (1 cycle each)')
    if fl and ft: put('fma_lat_ns', fl, 'measured', 'dependent vector FMA chain'); put('fma_tp_ns', ft, 'measured', '8 independent vector FMA chains')
    # ---- latency ladder ---------------------------------------------------------------------------------------------------------------------------------------------
    lo, hi = 12, 28; steps = [x / (1 if a.quick else 2) for x in range(lo * (1 if a.quick else 2), hi * (1 if a.quick else 2) + 1)]
    ladder = []
    for lg in steps:
        span = int(2 ** lg); v = M.run('chase', 0, span, 0, 1, thp)
        if v: ladder.append((span, v))
    T['latency_ladder'] = ladder; pl = plateaus(ladder); T['plateaus'] = pl
    l1b = caches.get(1, {}).get('bytes') or (pl[0][1] if pl else None)
    l2b = caches.get(2, {}).get('bytes') or (pl[1][1] if len(pl) > 1 else None)
    if len(pl) >= 3: llc_knee = pl[-2][1]                                                    # the last cache plateau ends where DRAM starts
    else: llc_knee = None
    put('l1_size_bytes', l1b, 'os' if 1 in caches else 'measured', 'sysfs' if 1 in caches else 'knee of the latency ladder')
    put('l2_size_bytes', l2b, 'os' if 2 in caches else 'measured', 'sysfs' if 2 in caches else 'knee of the latency ladder')
    sys_llc = max([v['bytes'] for k, v in caches.items() if k >= 3], default=None); T['sysfs_llc_bytes'] = sys_llc
    llc = llc_knee or sys_llc
    if llc and sys_llc and sys_llc < llc: llc = sys_llc
    # the ladder is a grid (about 1.4x steps): the plateau end lands on 16.8 or 23.7 MiB from run to run for a 24 MiB LLC (sessions 2-7). When the measured end is
    # consistent with sysfs (within one grid step below it) the exact sysfs size is used; a clearly smaller effective LLC (a VM, a partitioned cache) stays measured.
    if llc and sys_llc and llc >= sys_llc / 1.6: put('llc_size_bytes', int(sys_llc), 'os', f'sysfs; the latency ladder agrees within its grid (plateau end {int(llc)})')
    else: put('llc_size_bytes', int(llc) if llc else None, 'measured', 'end of the last cache plateau of the latency ladder (effective for this process / VM; sysfs may report the whole socket: %s)' % sys_llc)
    def med(lo_b, hi_b):
        v = [ns for s, ns in ladder if lo_b <= s <= hi_b]; return statistics.median(v) if v else None
    if l1b: put('l1_ns', med(0, l1b / 2), 'measured', 'ladder below half of L1')
    if l1b and l2b: put('l2_ns', med(2 * l1b, l2b / 2), 'measured', 'ladder between 2 x L1 and L2 / 2')
    if l2b and llc: put('llc_ns', med(2 * l2b, llc / 2) or med(l2b, llc), 'measured', 'ladder between 2 x L2 and LLC / 2')
    if llc: put('dram_ns', med(8 * llc, 1 << 40) or ladder[-1][1], 'measured', 'ladder beyond 8 x LLC (huge pages: no TLB cost)')
    for k, name in ((1, 'l1_assoc'), (2, 'l2_assoc'), (3, 'llc_assoc')):
        if k in caches and caches[k]['ways']: put(name, caches[k]['ways'], 'os', 'sysfs')
    if 1 in caches and 'l1_assoc' not in C and l1b:
        base = M.run('chase', 1, 1, 1 << 18, 1, 0); ways = 1
        for K in range(2, 33):
            v = M.run('chase', 1, K, 1 << 18, 1, 0)
            if v and base and v > 1.6 * base: break
            ways = K
        put('l1_assoc', ways, 'measured', 'K lines at a 256 KiB stride stay in L1 up to K = ways')
    # ---- gather throughput per level: a gather is not `lanes` ordinary loads on every core, so it gets its own constant, measured where the data sits ------------------
    for level, span in (('l1', (l1b or 32768) // 2), ('l2', (l2b or (1 << 20)) // 2), ('llc', (llc or (16 << 20)) // 2), ('dram', min(8 * (llc or (16 << 20)), 1 << 29))):
        v = M.run('gather', int(span), thp)
        if v: put(f'gather_{level}_ns', v, 'measured', f'ns per element, 4 independent full-width gathers over a {int(span)} byte span')
    # ---- parallelism, bandwidth ------------------------------------------------------------------------------------------------------------------------------------
    far = int(min(max(8 * (llc or (16 << 20)), 1 << 27), 1 << 29)); sweep = []
    for k in (1, 2, 3, 4, 6, 8, 10, 12, 14, 16, 20, 24, 32, 48):
        v = M.run('chase', 0, far, 0, k, thp)
        if v: sweep.append((k, v))
    T['chain_sweep'] = sweep
    if sweep: best = min(v for _, v in sweep); put('mshr_entries', next(k for k, v in sweep if v <= 1.12 * best), 'measured', 'fewest independent chains within 12% of the best ns/access (DRAM span, huge pages)')
    med3 = lambda *args: (lambda xs: xs[len(xs) // 2] if xs else None)(sorted(x for x in (M.run(*args) for _ in range(3)) if x))    # fit inputs: median of 3 processes
    T['chain_sweep_4k'] = [(k, v) for k, v in ((k, med3('chase', 0, far, 0, k, 0)) for k in (16, 32, 48)) if v]      # 4 KiB pages: the walks, not the fill buffers, set the floor
    mid = int((llc or (16 << 20)) // 2); T['chain_sweep_4k_llc'] = [mid, [(k, v) for k, v in ((k, med3('chase', 0, mid, 0, k, 0)) for k in (8, 16, 32)) if v]]   # and LLC-resident (cheap walks):
                                                                                                                                                           # a span the validation does not use
    T['far_span'] = far
    # fills in flight per cache set: 24 chains at the DRAM span (huge pages: the set bits are physical = virtual up to 2 MiB), lines confined to k sets of L1 (2^6 sets
    # of 64-byte lines per 4 KiB) and of L2. If a set can only take as many fills as it has ways, few sets cap the misses in flight (strided rows: 15-18 ns vs 9 random).
    # Recorded only (no model fitted yet). Caveat: confining lines to k sets also shrinks the distinct lines to span * k / sets; for L2 at small k they fit in the LLC,
    # so those rows measure crowded LLC hits, not DRAM misses.
    l2sets = max(1, int((l2b or (1 << 20)) // 64 // (caches.get(2, {}).get('ways') or 16))).bit_length() - 1
    # spacing curve (for DramSpacingModel.CURVE): random lines at the DRAM span whose address bits [6, j) are fixed, i.e. spaced 2^j bytes, 24 chains, j = 6..16
    # (beyond 64 KiB too few distinct lines remain to miss). Built from the k = 1 rows only; the selection below is scored on other rows.
    T['spacing_curve'] = [(64 << s, v) for s, v in ((s, med3('chase', 4, far, (s << 16) | 1, 24, thp)) for s in range(0, 11)) if v]
    # the same on 4 KiB pages: walks plus crowding (run 9: 4096-byte stride 17-19 ns on 4 KiB pages, 10 on huge pages); selects mshr_alloc_before_walk below
    T['spacing_curve_4k'] = [(64 << s, v) for s, v in ((s, med3('chase', 4, far, (s << 16) | 1, 24, 0)) for s in (0, 2, 4, 6, 8, 10)) if v]
    T['set_crowding'] = {lvl: [(k, M.run('chase', 4, far, (s << 16) | k, 24, thp)) for k in (1, 2, 4, 8, 16, 64) if k <= (1 << s)] for lvl, s in (('L1', 6), ('L2', l2sets))}
    T['set_crowding_L2_bits'] = l2sets
    # ---- DRAM addressing (DRAMA, Pessl et al. 2016) and first-touch frames: needs root for physical addresses; skipped with a note otherwise ------------------------
    sys.path.insert(0, HERE); import dram_map
    lines, rc, err = M.run_lines('dram', 1024, 8, 1500, root=True)
    if lines:                                                                              # raw pairs next to the constants: re-analysable offline (python -I dram_map.py FILE)
        raw = os.path.splitext(a.out)[0] + '_dram_probe.txt'; open(raw, 'w').write('\n'.join(lines) + '\n'); T['dram_probe_raw'] = os.path.basename(raw)
    res = dram_map.analyse(lines) if lines and rc == 0 else dict(accepted=False, reason=f"probe failed (exit {rc}): {err or (lines[-1] if lines else 'no output')}")
    T['dram_probe'] = res; print('  dram probe:', {k: res[k] for k in res if k not in ('bank_masks',)})
    if res.get('frame_contiguity') is not None: put('frame_contiguity', res['frame_contiguity'], 'measured', 'fraction of consecutive 4 KiB pages that get consecutive physical frames at first touch (/proc/self/pagemap)')
    if res.get('accepted'):
        put('dram_bank_masks', res['bank_masks'], 'measured', f"bank = XOR functions of physical bits, null space of the row-conflict pairs ({res['banks']} banks, accuracy {res['accuracy']}, recall {res['recall']})")
        put('dram_row_shift', res['row_shift'], 'measured', 'lowest row bit: same-bank flips of 1-2 bits inside a huge page' + (f" (range {res['row_shift_range']})" if res.get('row_shift_range') else ''))
        if res.get('bank_busy_ns'): put('dram_bank_busy_ns', res['bank_busy_ns'], 'measured', f"ns per access, independent flushed loads to one bank (random lines: {res.get('random_access_ns')})")
    else: print('  DRAM addressing not measured:', res.get('reason'))
    bwv = M.run('bw', far, 2)
    if bwv: put('dram_bandwidth_gbps', bwv, 'measured', 'sequential vector read beyond the LLC, one core')
    # ---- TLB ladder -------------------------------------------------------------------------------------------------------------------------------------------------
    tl = []; maxn = int((l2b or (1 << 20)) // 128)
    for lg in range(3, 20):
        n = 1 << lg
        if n > maxn: break
        v = M.run('chase', 2, n, 0, 1, 0)
        if v: tl.append((n, v))
    T['tlb_ladder'] = tl
    if len(tl) >= 4:
        base = statistics.median([v for n, v in tl[:2]]); step = [(n, v) for n, v in tl if v > base * 1.25 + 0.3]
        if step:
            dtlb = max(2, step[0][0] // 2); put('dtlb_l1_entries', dtlb, 'measured', 'pages at which the dependent chase first slows (data cache resident)')
            plat2 = [v for n, v in tl if dtlb * 2 <= n <= dtlb * 8]; p2 = statistics.median(plat2) if plat2 else None
            if p2: put('dtlb_l2_latency_ns', max(0.0, p2 - base), 'measured', 'second-level TLB hit time: plateau after the first knee minus the resident plateau')
            big = [(n, v) for n, v in tl if p2 and v > 1.5 * p2 + 1.0]
            if big: put('dtlb_l2_entries', max(dtlb, big[0][0] // 2), 'measured', 'pages at which the chase leaves the second plateau')
            if tl[-1][1] > 1.5 * (p2 or base): put('page_walk_ns', tl[-1][1] - base, 'measured', 'largest page count of the ladder minus the resident plateau')
    # ---- second-level TLB set index: TLBleed's linear-hypothesis test (Gras et al., USENIX Security 2018, sec. 4) ------------------------------------------------------
    # K pages, one line each (L1-resident data), at a stride of 2^m pages. From 2^m >= L1 dTLB sets every access misses the L1 dTLB (constant second-level hit cost);
    # with a LINEAR second level of S sets and W ways the pages pile into one set once S >> m pages per set exceed W, and every access walks. The first m at which the
    # time jumps is matched against the linear prediction for every power-of-two S; no match (or no jump) means a hashed index (XOR_FOLD), as on Skylake and later.
    pg = C.get('page_size', {}).get('value') or os.sysconf('SC_PAGE_SIZE'); Kp = 32
    ix = [(m, M.run('chase', 3, Kp, pg << m, 1, 0)) for m in range(0, 15)]; ix = [(m, v) for m, v in ix if v]; T['stlb_index_probe'] = ix
    e2 = C.get('dtlb_l2_entries', {}).get('value'); d1 = C.get('dtlb_l1_entries', {}).get('value') or 64
    if len(ix) >= 10 and e2:
        l1sets = max(1, d1 // 4); plat = statistics.median([v for m, v in ix if (1 << m) >= l1sets][:3]); jump = next((m for m, v in ix if (1 << m) >= l1sets and v > 1.5 * plat + 1.0), None)
        first = lambda S, W: next((m for m in range(15) if -(-Kp // max(1, S >> m)) > W), None)
        cand = [S for S in (2 ** k for k in range(4, 11)) if e2 // S >= 2 and first(S, e2 // S) == jump]
        if jump is not None and cand:
            S = cand[0]; put('dtlb_l2_index', 'LINEAR', 'measured', f'{Kp} pages at a stride of 2^m pages first walk at m = {jump}: linear index with {S} sets'); put('dtlb_l2_assoc', e2 // S, 'measured', f'entries / {S} linear sets')
        else: put('dtlb_l2_index', 'XOR_FOLD', 'measured', f'first walk at m = {jump}: inconsistent with every linear index (entries {e2}): hashed set index (XOR fold)')
    # ---- reorder window ---------------------------------------------------------------------------------------------------------------------------------------------
    nops = [0, 16, 32, 64, 96, 128, 192, 256, 320, 384, 448, 512, 640, 768, 1024]; rb = [(n, M.run('rob', n)) for n in nops]; rb = [(n, v) for n, v in rb if v]; T['rob_ladder'] = rb
    if len(rb) > 5:
        t0, t1 = rb[0][1], rb[-1][1]
        if t1 > 1.5 * t0:
            mid = t0 + 0.5 * (t1 - t0); n = next((n for n, v in rb if v >= mid), rb[-1][0]); put('rob_entries', n, 'measured', 'NOPs between two independent misses at which the pair time reaches the midpoint between overlapped and serialized')
        else: put('rob_entries', rb[-1][0], 'measured', 'no serialization up to %d NOPs: the window is at least that large' % rb[-1][0])
    ns = [0, 16, 32, 48, 64, 96, 128, 160, 192, 256, 320, 384, 512]; rl = [(n, M.run('rs', n)) for n in ns]; rl = [(n, v) for n, v in rl if v]; T['rs_ladder'] = rl
    if len(rl) > 5:
        t0, t1 = rl[0][1], rl[-1][1]
        if t1 > 1.5 * t0:
            mid = t0 + 0.5 * (t1 - t0); n = next((n for n, v in rl if v >= mid), rl[-1][0]); put('scheduler_entries', n, 'measured', 'dependent (waiting) FP adds between two independent misses at which the pair time reaches the midpoint: the scheduler holds the waiting uops')
        else: put('scheduler_entries', rl[-1][0], 'measured', 'no serialization up to %d waiting uops: at least that large' % rl[-1][0])
    meta = dict(compiler=M.compiler, cpu=platform.processor() or platform.machine(), cpu_model=next((l.split(':', 1)[1].strip() for l in open('/proc/cpuinfo') if l.startswith('model name')), platform.machine()), python=sys.version.split()[0], core=core, environment=ENV, quick=a.quick, thp=T['thp_mode'], note='not measured (generic defaults in the simulator): prefetcher geometry, page-walk cache, walkers, nested factor, associativity where sysfs is silent')
    json.dump(dict(meta=meta, constants=C, tables=T), open(a.out, 'w'), indent=1)
    if T.get('chain_sweep') and T.get('far_span'):
        n, e = fit_mshr(a.out, T['far_span'], T['chain_sweep'], 30000)
        put('mshr_entries', n, 'fitted', f'miss-handling entries: simulator (entries hold a miss until its line returns; full pool delays the next miss, Van den Steen eq. 4.4) fitted to the huge-page chain sweep at the DRAM span (mean |err| {100 * e:.1f}%)')
        json.dump(dict(meta=meta, constants=C, tables=T), open(a.out, 'w'), indent=1)
    if T.get('chain_sweep'):                                                               # DRAM channel queue (Van den Steen eq. 4.5): a wiring choice, not an infrastructure default
        import random; sys.path.insert(0, HERE); import validate_machine as vm
        pts = [(k, v) for k, v in T['chain_sweep'] if k >= 4]; sc = {}
        for q in (True, False):
            sc[q] = round(100 * sum(abs((lambda hp, c: hp.cycles_to_ns(c))(*vm.sim_chase(a.out, {'dram_channel_queue': q}, T['far_span'], k, 1, random.Random(11), 30000)) / v - 1) for k, v in pts) / len(pts), 1)
        put('dram_channel_queue', sc[True] <= sc[False], 'fitted', f'rule flag: DRAM lines share one transfer channel (Van den Steen eq. 4.5); model selection on the huge-page chain sweep: mean |err| {sc} (on when tied: the composition so far)')
        json.dump(dict(meta=meta, constants=C, tables=T), open(a.out, 'w'), indent=1)
    if T.get('spacing_curve') and T.get('set_crowding'):
        sel, scores = select_spacing_model(a.out, T, 30000)
        put('dram_spacing_model', sel, 'fitted', f'rule flag, model selection on the set-crowding rows with k >= 2 and the huge-page chain sweep (not used to build the curve): mean |err| {scores}')
        if sel == 'CURVE': put('dram_spacing_curve', T['spacing_curve'], 'measured', 'ns per access vs spacing of the lines (24 chains, DRAM span, huge pages)')
        json.dump(dict(meta=meta, constants=C, tables=T), open(a.out, 'w'), indent=1)
    walkers = count_walkers(M)
    if walkers:
        put('pwc_walkers', walkers[0], 'measured', walkers[1])
        json.dump(dict(meta=meta, constants=C, tables=T), open(a.out, 'w'), indent=1)
    elif T.get('chain_sweep_4k'):
        (w, st, fb), e = fit_walkers(a.out, [(T['far_span'], T['chain_sweep_4k'])] + ([tuple(T['chain_sweep_4k_llc'])] if T.get('chain_sweep_4k_llc') else []), 60000 if a.quick else 200000)
        put('pwc_walkers', w, 'fitted', f'concurrent page walks, selected with the walk rule below on the 4 KiB-page chains (DRAM span and LLC/2; mean |err| {100 * e:.1f}%)')
        put('pwc_starts_at', st, 'fitted', 'rule flag: the walker reads the page table through L1 or from L2 (model selection, same data)')
        put('pwc_walk_fb', fb, 'fitted', 'rule flag: a walk that misses L1 holds a fill-buffer entry (the PTE line is filled into L1; model selection, same data)')
        json.dump(dict(meta=meta, constants=C, tables=T), open(a.out, 'w'), indent=1)
    if T.get('spacing_curve_4k'):
        sel, scores = select_walk_alloc(a.out, T, 30000)
        put('mshr_alloc_before_walk', sel, 'fitted', f'rule flag: the fill-buffer entry is taken at the TLB miss and held through the walk (RIDL: page-table entries are read through the LFB); model selection on the 4 KiB-page spacing curve: mean |err| {scores}')
        json.dump(dict(meta=meta, constants=C, tables=T), open(a.out, 'w'), indent=1)
    import core_calibration as cc                                                          # core side (ports, branches), store path, software prefetch, first-touch faults
    cc.measure(M, C, T, put, a.quick)
    json.dump(dict(meta=meta, constants=C, tables=T), open(a.out, 'w'), indent=1)
    cc.select(a.out, C, T, put, a.quick)
    json.dump(dict(meta=meta, constants=C, tables=T), open(a.out, 'w'), indent=1)
    import layout                                                                          # OS view + port wiring; what contradicts a probe is left out
    lay = layout.layout(C)
    for line in lay['disagreements']: print('  layout:', line)
    for cls, why in (lay.get('ports') or {}).get('left_out', {}).items(): print(f'  layout: ports of {cls} not used: {why}')
    print(f"  layout: port wiring from {lay['ports']['source']}" if lay.get('ports') else f"  layout: WARNING no port map ({lay.get('ports_missing')}): every operation class keeps its own units")
    json.dump(dict(meta=meta, constants=C, tables=T, layout=lay), open(a.out, 'w'), indent=1)
    print('wrote', a.out)


def select_walk_alloc(path, T, cap):
    """False (entry after translation: the model so far, the fallback) vs True (entry from the TLB miss), scored on the 4 KiB-page spacing curve (walks + crowding,
    data no other fit uses); True is kept only if it scores better"""
    import random; sys.path.insert(0, HERE); import validate_machine as vm
    far = T['far_span']; scores = {}
    for flag in (False, True):
        e = [abs((lambda hp, c: hp.cycles_to_ns(c))(*vm.sim_crowd(path, {'mshrs.allocate_before_walk': flag}, far, (sp // 64).bit_length() - 1, 1, 24, 0, random.Random(11), cap)) / v - 1) for sp, v in T['spacing_curve_4k']]
        scores[flag] = round(100 * sum(e) / len(e), 1)
    return scores[True] < scores[False], scores


def select_spacing_model(path, T, cap):
    """NONE (the model so far, the fallback) vs CURVE, scored on calibration rows that did not build the curve: set-crowding rows with k >= 2 (several low-bit values,
    so a spacing between the curve's points) and the huge-page chain sweep (spread lines: CURVE must not change them). CURVE is kept only if it scores better."""
    import random; sys.path.insert(0, HERE); import validate_machine as vm
    far = T['far_span']
    pts = [('crowd', 6, k, v) for k, v in T['set_crowding']['L1'] if k >= 2 and v] + [('crowd', T.get('set_crowding_L2_bits', 11), k, v) for k, v in T['set_crowding']['L2'] if k >= 2 and v]
    pts += [('chain', 0, k, v) for k, v in T.get('chain_sweep', []) if k in (8, 16, 24, 48)]
    scores = {}
    for model in ('NONE', 'CURVE'):
        ov = {'dram_spacing_model': model, 'dram_spacing_curve': T['spacing_curve']}; e = []
        for kind, s, k, v in pts:
            hp, c = (vm.sim_crowd(path, ov, far, s, k, 24, 1, random.Random(11), cap) if kind == 'crowd' else vm.sim_chase(path, ov, far, k, 1, random.Random(11), cap))
            e.append(abs(hp.cycles_to_ns(c) / v - 1))
        scores[model] = round(100 * sum(e) / len(e), 1)
    return ('CURVE' if scores['CURVE'] < scores['NONE'] else 'NONE'), scores


def fit_mshr(path, far, sweep, cap):
    """model selection on the calibration sweep (huge pages: no walks): the entry count whose simulated chain times are closest to the measured ones"""
    import random; sys.path.insert(0, HERE); import validate_machine as vm
    pts = [(k, v) for k, v in sweep if k >= 4]; best = None
    for n in range(8, 68, 4):
        e = sum(abs((lambda hp, c: hp.cycles_to_ns(c))(*vm.sim_chase(path, {'mshr_entries': n}, far, k, 1, random.Random(11), cap)) / v - 1) for k, v in pts) / len(pts)
        if best is None or e < best[1] - 1e-9: best = (n, e)
    return best


def count_walkers(M, pages=16384, chains=(1, 2, 4, 6, 8, 12, 16)):
    """(W, how) from the experiment in which walking is the only slow step (machine_sim/THEORY.md, 4): one chain costs data + walk, many chains saturate at walk / W. None: not measurable."""
    best = lambda k, packed: min((v for v in (M.run('tlbchase', pages, k, packed) for _ in range(3)) if v), default=None)
    d, t1 = best(1, 1), best(1, 0)
    many = [v for v in (best(k, 0) for k in chains) if v]
    if not d or not t1 or not many or t1 - d <= 0.2 * d: return None
    walk, floor = t1 - d, min(many); w = max(1, min(16, round(walk / floor)))
    return w, f'`tlbchase`: {pages} pages; one chain {t1:.1f} ns/load, the same lines packed {d:.1f} ns, so a walk is {walk:.1f} ns; {max(chains)} chains or fewer reach {floor:.2f} ns/load: {walk / floor:.2f} walks overlap'


def fit_walkers(path, groups, cap):
    """model selection: the walker count whose simulated 4 KiB-page chain times (the rest of the machine as measured) are closest to the measured ones, over every
    (span, [(chains, ns)]) group: the DRAM span alone could not tell 1 from 2 walkers (run 7 picked 1, the LLC-resident chains then ran 2-3x too slow)"""
    import random; sys.path.insert(0, HERE); import validate_machine as vm
    best = None; pts = [(span, k, v) for span, g in groups for k, v in g]
    for w, st, fb in [(w, 'L2', False) for w in (1, 2, 3, 4, 6, 8)]:          # the walk rule flags stay at their defaults: selecting them (run 9) followed noise, not evidence
        ov = {'pwc.walkers': w, 'pwc.starts_at': st, 'pwc.walk_holds_fill_buffer': fb}
        e = sum(abs((lambda hp, c: hp.cycles_to_ns(c))(*vm.sim_chase(path, ov, span, k, 0, random.Random(11), max(cap, span // 64 + 1) if span // 64 <= vm.CAP else cap)) / v - 1) for span, k, v in pts) / len(pts)
        w = (w, st, fb)
        # (a resident span is replayed as a full permutation, as the validation does: a sample of fresh addresses would never reach steady state)
        if best is None or e < best[1] - 1e-9: best = (w, e)
    return best


if __name__ == '__main__': main()
