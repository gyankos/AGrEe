"""Replay of an ORDERED instruction/memory trace of the real probe through hw.py (independent of probecalls.instantiate: the addresses, their order and the issuing instruction (stream id) come from valgrind lackey).
    valgrind --tool=lackey --trace-mem=yes --log-file=lk.out probe_machine arrays <kernel> <n> 0 1
    trace_replay.py lk.out <loop_lo> <loop_hi> <ops-per-iteration json> machine_constants.json
loop_lo/hi: the loop's instruction addresses relative to the binary (objdump) -> the run-time base is found from the trace. Events outside the loop are dropped (a probe's warm-up and timing code are not the kernel)."""
import sys, json, collections
sys.path.insert(0, '.'); sys.path.insert(0, '..'); sys.path.insert(0, '../..')

EXE_REGION = 0x3000000                       # valgrind maps a PIE executable low (0x108000) and ld.so / libc far above it: libc's hot loops (memset...) must not be taken for the kernel

def find_base(path, lo, hi):
    """run-time load base of the executable from a SMALL trace file: the most executed instruction of the window [lo, hi] is in the kernel loop; the load base is page aligned"""
    cnt = collections.Counter(int(l[3:].split(',')[0], 16) for l in open(path) if l[0] == 'I')
    win = [p for p in cnt if p < EXE_REGION and (lo <= (p & 0xFFF) + (lo & ~0xFFF) <= hi or lo <= (p & 0xFFF) + (lo & ~0xFFF) + 0x1000 <= hi)]
    if not win: return None
    hot = max(win, key=lambda p: cnt[p]); f = next(c for c in ((hot & 0xFFF) + (lo & ~0xFFF) + d for d in (0, 0x1000, -0x1000)) if lo <= c <= hi); return hot - f

def find_loop(path_or_lines, min_iterations=32, in_exe=None):
    """(lo, hi, report) absolute addresses of the kernel loop, found WITHOUT symbols (the compiler, the build and the dispatch target may differ): the instructions of the executable that issue memory accesses and run the most often
    (the loop body executes as often as the loop iterates; initialisation runs once per element group). `path_or_lines`: a lackey trace file or an iterable of normalised lines ('I  pc,size' / ' L addr,size' / ' S addr,size');
    in_exe(pc): True for the probe's own code (default: below EXE_REGION, where valgrind maps a PIE executable; libc lives far above). report = text for the diagnostic when nothing is found."""
    in_exe = in_exe or (lambda p: p < EXE_REGION)
    cnt = collections.Counter(); mem = set(); pc = None; lines = 0
    for ln in (open(path_or_lines) if isinstance(path_or_lines, str) else path_or_lines):
        lines += 1
        if ln[0] == 'I': pc = int(ln[3:].split(',')[0], 16); cnt[pc] += 1
        elif ln[:2] in (' L', ' S', ' M') and pc is not None and in_exe(pc): mem.add(pc)
    cand = [p for p in mem if cnt[p] >= min_iterations]
    top = sorted(((cnt[p], p) for p in mem), reverse=True)[:6]; rep = f'{lines} trace lines; executable instructions with memory accesses, most executed: ' + ', '.join(f'{p:#x} x{c}' for c, p in top)
    if not cand: return None, None, rep
    m = max(cnt[p] for p in cand); body = sorted(p for p in cand if cnt[p] >= 0.9 * m)
    return body[0], body[-1], rep + f'; loop {body[0]:#x}..{body[-1]:#x} ({len(body)} accessing instructions, {m} iterations)'

def dynamorio_lines(view_lines):
    """normalised lines from the text of `drcachesim -simulator_type view` (DynamoRIO drmemtrace): the ordered instruction fetches (with their pc) and the reads / writes of that instruction"""
    for ln in view_lines:
        t = ln.split()
        if len(t) < 6 or ':' not in t[1]: continue
        if t[3] == 'ifetch': yield f"I  {t[7][2:]},{t[4]}"
        elif t[3] in ('read', 'write') and '@' in t:
            a = t[t.index('@') + 1]; yield f" {'L' if t[3] == 'read' else 'S'} {a[2:]},{t[4]}"

def dynamorio_modules(modules_log, exe):
    """[(start, end)] of the probe's own mappings from drmemtrace's modules.log"""
    out = []
    for ln in open(modules_log):
        p = [x.strip() for x in ln.split(',')]
        if len(p) > 8 and p[-1] == exe and p[2].startswith('0x'): out.append((int(p[2], 16), int(p[3], 16)))
    return out

def parse_stream(lines, lo_a, hi_a, cap=600000):
    """[[(kind, addr, size, pc)] per loop iteration] from the lines of a lackey trace, read as they are produced (the file is never stored): only the accesses of instructions in [base + lo, base + hi]; at most `cap` iterations"""
    its, cur, seen, pc, first_pc = [], [], set(), None, None
    for ln in lines:
        if ln[0] == 'I': pc = int(ln[3:].split(',')[0], 16); continue
        if ln[:2] not in (' L', ' S', ' M') or pc is None or not (lo_a <= pc <= hi_a): continue
        a, sz = ln[3:].strip().split(','); a = int(a, 16); sz = int(sz)
        if pc in seen and cur and pc == first_pc:
            its.append(cur); cur = []; seen = set()
            if len(its) >= cap: return its
        if not cur: first_pc = pc
        seen.add(pc); cur.append((ln[1], a, sz, pc))
    if cur: its.append(cur)
    return its

def parse(path, lo, hi):
    """the same from a trace file (small traces)"""
    a, b, _ = find_loop(path)
    return [] if a is None else parse_stream(open(path), a, b)

def replay(its, ops, constants, cap=300000, warm=False, **override):
    """(platform, cycles per iteration) of the whole ordered trace; warm=False: from empty caches (cold single pass), warm=True: the trace is replayed once first so the timed pass starts from the state the previous pass left (the steady state of a kernel called repeatedly)"""
    import build_machine as bm, hw
    from hw import GatherDescriptor, LoopIteration, AccessKind
    hp, P, _ = bm.platform_from_constants(constants, **override); sid = {}; out = []
    cnt = {getattr(hw.OpClass, k): v for k, v in ops.get('counts', {}).items()}; ch = {getattr(hw.OpClass, k): v for k, v in ops.get('chain', {}).items()}
    for it in its[:cap]:
        gs = [GatherDescriptor(a, [1], [0], sz, sid.setdefault(pc, len(sid) + 1) + (100 if k == 'S' else 0), k == 'S', AccessKind.STORE if k == 'S' else AccessKind.LOAD) for k, a, sz, pc in it]
        out.append(LoopIteration(gs, 0.0, max(2, int(sum(cnt.values()) + len(gs) + 2)), 0, ops=dict(cnt), chain=dict(ch), loads=sum(k == 'L' for k, *_ in it), stores=sum(k == 'S' for k, *_ in it)))
    return hp, hp.run_loop(out, warm=warm)

if __name__ == '__main__':
    path, lo, hi, ops, consts = sys.argv[1], int(sys.argv[2], 16), int(sys.argv[3], 16), json.loads(sys.argv[4]), sys.argv[5]
    its = parse(path, lo, hi); hp, c = replay(its, ops, consts); print('replay ns per 1024 elements', round(hp.cycles_to_ns(c) * 32, 1), '(32 iterations)'); print('iterations', len(its), 'accesses/iteration', collections.Counter(len(i) for i in its).most_common(3), 'first', [hex(a) for _, a, _, _ in its[0]] if its else None)
