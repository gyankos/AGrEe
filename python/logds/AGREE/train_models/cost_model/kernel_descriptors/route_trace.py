"""hw.py's time for a ROUTE: one execution of every algorithm of a set, traced out of the real binary with DynamoRIO and replayed in the simulator. The tensors are those the
timing run used (tune_routes sized --sets 1 builds them from fixed seeds), and whatever the route executes is in the trace - Highway kernels, the route's own set-up code and
library calls (MKL) alike - because the region is delimited by two marker functions (tune_routes --roi 1), not by which symbols the instructions belong to.
"""
import bisect, collections, glob, os, random, re, shutil, subprocess, tempfile, zipfile

import numpy as np
import converge as C

SEEDS = 5                               # simulated repetitions: one random page-frame assignment each (what changes between two processes on the machine)
GAP = 4096                              # traced addresses closer than this are disassembled in one objdump call
ONE_THREAD = dict(OMP_NUM_THREADS='1', MKL_NUM_THREADS='1', MKL_THREADING_LAYER='SEQUENTIAL', OPENBLAS_NUM_THREADS='1',
                  LOGDS_CYCLES_PER_MS='3e6')      # the last: tune_routes' clock estimate, a loop of 10^9 instructions that would be most of every trace


def _symbol(binary, name):
    for l in subprocess.run(['nm', '--defined-only', binary], capture_output=True, text=True, check=True).stdout.splitlines():
        p = l.split()
        if len(p) == 3 and p[2] == name: return int(p[0], 16)
    raise RuntimeError(f'{binary} has no symbol {name}: rebuild it (mise run build:hw)')


def _modules(log):
    """drmemtrace's modules.log -> [(start, end, path)] of every mapped file"""
    out = []
    for ln in open(log, errors='replace'):
        p = [x.strip() for x in ln.split(',')]
        if len(p) > 8 and p[2].startswith('0x'): out.append((int(p[2], 16), int(p[3], 16), p[-1]))
    return sorted(out)


RECORD = np.dtype([('type', '<u2'), ('size', '<u2'), ('addr', '<u8')])        # drmemtrace's trace_entry_t
KINDS = np.zeros(1 << 16, 'U1')
for t in C.DR_INSTR: KINDS[t] = 'I'
for t, k in C.DR_DATA.items(): KINDS[t] = k


def _blocks(zipped):
    """the instruction and data records of one converted thread trace, as arrays. Most of a trace is the program around the regions: it is searched for markers, never turned into objects"""
    wanted = KINDS != ''
    with zipfile.ZipFile(zipped) as z:
        for name in sorted(z.namelist()):
            with z.open(name) as f:
                while block := f.read(12 << 18):
                    r = np.frombuffer(block, RECORD)
                    yield r[wanted[r['type']]]


def _regions(zipped, begin, end):
    """one iterator of record arrays per marked region, read as the trace is: a region of a large case is gigabytes of records and is never held whole. Each must be used up
    before the next is asked for"""
    blocks = _blocks(zipped); rest = None      # what of the current block is still to be searched

    def next_block():
        nonlocal rest
        if rest is None or not len(rest): rest = next(blocks, None)
        return rest

    def upto(marker):
        """the position of the first fetch of `marker` in the current block, None when it is not in it"""
        at = np.flatnonzero((rest['addr'] == marker) & (KINDS[rest['type']] == 'I'))
        return at[0] if len(at) else None

    def inside():
        nonlocal rest
        while next_block() is not None:
            k = upto(end)
            if k is None: part, rest = rest, None; yield part
            else: part, rest = rest[:k], rest[k + 1:]; yield part; return
    while next_block() is not None:
        k = upto(begin)
        if k is None: rest = None; continue
        rest = rest[k:]
        region = inside()
        yield region
        for _ in region: pass


def _tuples(region):
    for r in region: yield from zip(KINDS[r['type']].tolist(), r['addr'].tolist(), r['size'].tolist())


def _disassemble(path, vaddrs, ins, bases):
    """fills ins[absolute address] for the traced instructions of one mapped file"""
    base = bases[path]; want = sorted(a - base for a in vaddrs); spans = []
    for v in want:
        if spans and v - spans[-1][1] <= GAP: spans[-1][1] = v
        else: spans.append([v, v])
    wanted = set(want)

    def read(lo, hi):
        text = subprocess.run(['objdump', '-d', '--no-show-raw-insn', f'--start-address={lo:#x}', f'--stop-address={hi + 16:#x}', path], capture_output=True, text=True).stdout
        for l in text.splitlines():
            m = re.match(r'\s*([0-9a-f]+):\s+(\S+)\s*(.*)', l)
            if m and (v := int(m[1], 16)) in wanted: ins[base + v] = C.classify(m[2], m[3]); wanted.discard(v)
    for lo, hi in spans: read(lo, hi)
    for v in sorted(wanted)[:2000]: read(v, v)      # the disassembly of a span can fall out of step in padding: these from their own address


def twin(tune_routes):
    """the program built with -DLOGDS_TRACE_ROI next to tune_routes (cmake/trace_roi): the tracer is inside it and runs only around each marked call. None if it was not built"""
    path = tune_routes + '_roi'
    return path if os.access(path, os.X_OK) else None


def record(tune_routes, drrun, witness, bytes_, folder, extra=()):
    """runs the set of `witness` at `bytes_` once, traced -> [(program, trace directory, [case|route|want] in the order of its marked regions)]: with the twin, one trace per
    call that holds that call only; without it, one trace of the whole process under drrun (the same regions, far more to convert and read)"""
    program = twin(tune_routes) or tune_routes
    argv = [program, 'sized', os.path.join(folder, 'table.csv'), '--sets', '1', '--roi', '1', '--reps', '1', '--isolate', '0', '--bytes', str(bytes_), '--routes', witness, *extra]
    fixed = ['setarch', os.uname().machine, '-R'] if shutil.which('setarch') and subprocess.run(['setarch', os.uname().machine, '-R', 'true'], capture_output=True).returncode == 0 else []
    under = [] if program != tune_routes else [drrun, '-t', 'drmemtrace', '-offline', '-outdir', folder, '--']
    run = subprocess.run([*fixed, *under, *argv], stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True, env={**os.environ, **ONE_THREAD, 'LOGDS_TRACE_OUT': folder})
    keys = [l[4:] for l in run.stderr.splitlines() if l.startswith('roi ')]
    parts = [(folder, keys)] if under else [(os.path.join(folder, f'{n:04d}'), [k]) for n, k in enumerate(keys)]
    out = []
    for where, marked in parts:
        dirs = glob.glob(os.path.join(where, 'drmemtrace.*.dir'))
        if run.returncode or len(dirs) != 1: raise RuntimeError(f'DynamoRIO: exit {run.returncode}, {len(dirs)} traces of {marked[:1]}: {run.stderr[-300:]}')
        done = subprocess.run(C.converter(drrun, dirs[0]), capture_output=True, text=True)
        if done.returncode: raise RuntimeError(f'DynamoRIO conversion: exit {done.returncode}: {done.stderr[-300:]}')
        for f in glob.glob(os.path.join(dirs[0], 'raw', '*.raw*')): os.remove(f)      # converted: the raw records are as large again
        out.append((program, dirs[0], marked))
    return out


DRAWS = 3                   # extra samplings of a sampled call, each with its windows placed at random
FULL = 2_000_000            # calls of at most this many instructions are also simulated whole (LOGDS_SIM_FULL)


def extra_windows(n):
    """the samplings added beside the evenly spaced one for a call of `n` instructions -> {name: window numbers}; empty when the evenly spaced windows are already the whole call.
    'random0..': as many windows as the evenly spaced sampling keeps, one at a random place in each of that many equal stretches (a kernel whose work repeats with the spacing is
    otherwise met at the same point every time). 'full': every window, for the calls small enough"""
    size = C.WINDOW * C.CHUNK; total = (n + size - 1) // size
    if total <= C.WINDOWS: return {}
    every, kept = 1, 0                                   # window_call's own rule, on the window numbers alone
    for w in range(total):
        if kept >= C.WINDOWS: every *= 2; kept = len(range(0, w, every))
        if w % every == 0: kept += 1
    out = {}
    for d in range(DRAWS):
        rng = random.Random(1000 + d)
        out[f'random{d}'] = [rng.randrange(i * total // kept, (i + 1) * total // kept) for i in range(kept)]      # total > kept: no stretch is empty
    if n <= int(os.environ.get('LOGDS_SIM_FULL') or FULL): out['full'] = range(total)
    return out


def windows_of(events, plans, width, cap):
    """one pass over a call -> {name: [(lines touched since the previous segment, timed instructions)]} for several window choices at once, as window_call builds one"""
    want = set().union(*plans.values()); size = C.WINDOW * C.CHUNK
    seen = []; gap = collections.OrderedDict(); n = 0; window = -1; part = None; cur = None
    for kind, a, sz in events:
        if kind == 'I':
            cur = []
            if n % size == 0:
                window += 1; part = None
                if window in want: part = []; seen.append((window, gap, part)); gap = collections.OrderedDict()
            n += 1
            if part is not None: part.append((a, cur))
        elif cur is not None:
            C.add_access(cur, kind, a, sz, width)
            if part is None:
                for line in range(a // C.LINE, (a + sz - 1) // C.LINE + 1): C.touch(gap, line, kind != 'L', cap)
    out = {}
    for name, pick in plans.items():
        pick = set(pick); segments = []; carry = collections.OrderedDict()
        for i, before, items in seen:
            C.merge_lines(carry, before, cap)
            if i not in pick: C.merge_lines(carry, C.window_lines(items), cap); continue
            if segments and not carry: segments[-1][1].extend(items)
            else: segments.append((carry if segments or i else collections.OrderedDict(), list(items)))
            carry = collections.OrderedDict()
        out[name] = segments
    return out


def _sampling(segments, n, ins):
    """segments of one window choice -> the replay and the number of chunks of the whole call it stands for"""
    replay = [(C.pack_lines(before), C.chunks(items, ins)) for before, items in segments]
    timed = sum(len(items) for _, items in segments)
    return dict(replay=replay, chunks=n / timed * sum(len(its) for _, its in replay))


def trace_set(tune_routes, drrun, witness, bytes_, width, cap, extra=()):
    """-> {case|route|want: dict(replay, warm, chunks, instructions, unclassified)}: one execution of every algorithm of the set"""
    tune_routes = os.path.realpath(tune_routes)
    out = {}
    built = lambda: [(os.stat(f).st_size, os.stat(f).st_mtime_ns) for f in (tune_routes, twin(tune_routes)) if f]
    before = built()
    with tempfile.TemporaryDirectory(dir=os.environ.get('LOGDS_TRACE_DIR') or None) as d:
        for program, folder, keys in record(tune_routes, drrun, witness, bytes_, d, extra):
            # the markers are looked up in the program as it is now: one rebuilt since the trace was taken has them elsewhere, and the regions found would be nonsense
            if built() != before: raise RuntimeError(f'{witness} @{bytes_}: tune_routes was rebuilt while it was being traced: run again')
            out.update(_replay_input(program, folder, keys, f'{witness} @{bytes_}', width, cap))
            shutil.rmtree(folder, ignore_errors=True)
    return out


def _replay_input(program, folder, keys, what, width, cap):
    """one trace -> the replay input of each of its marked regions. A region that was announced and is not in the trace is an error, never a route that does nothing"""
    mods = _modules(os.path.join(folder, 'raw', 'modules.log')); bases = {}
    for lo, _, path in mods: bases[path] = min(lo, bases.get(path, lo))
    if program not in bases: raise RuntimeError(f'DynamoRIO: {program} is not in the module list of its own trace')
    begin, end = (bases[program] + _symbol(program, n) for n in ('logds_roi_begin', 'logds_roi_end'))
    zipped = sorted(glob.glob(os.path.join(folder, 'trace', '*.trace.zip')), key=os.path.getsize, reverse=True)
    if not zipped: raise RuntimeError('DynamoRIO: no thread trace')
    # first pass: which instructions the regions execute, so that only those are disassembled
    used = set(); found = 0
    for region in _regions(zipped[0], begin, end):
        found += 1
        for r in region: used.update(np.unique(r['addr'][KINDS[r['type']] == 'I']).tolist())
    if found != len(keys): raise RuntimeError(f'{what}: {len(keys)} executions announced, {found} found in the main thread\'s trace')
    starts = [m[0] for m in mods]; per = collections.defaultdict(list)
    for a in used:
        k = bisect.bisect_right(starts, a) - 1
        if k >= 0 and a < mods[k][1] and os.path.isfile(mods[k][2]): per[mods[k][2]].append(a)
    ins = {}
    for path, addresses in per.items(): _disassemble(path, addresses, ins, bases)
    out = {}
    for key, region, again in zip(keys, _regions(zipped[0], begin, end), _regions(zipped[0], begin, end)):
        unknown = [0, 0]

        def select(a):
            unknown[0] += 1; unknown[1] += a not in ins
            return a
        got = C.window_call(_tuples(region), select, ins, width, cap)
        plans = extra_windows(got[2]) if got is not None else {}
        more = windows_of(_tuples(again), plans, width, cap) if plans else {}
        for _ in again: pass                              # a region must be read to its end before the next one
        if got is None: continue
        segments, lines, n, _ = got
        out[key] = dict(**_sampling(segments, n, ins), warm=C.pack_lines(lines), instructions=n, unclassified=unknown[1] / max(1, unknown[0]), threads=len(zipped),
                        more={name: _sampling(s, n, ins) for name, s in more.items()}, whole=not plans)
    return out


def replay(case, constants, seeds=SEEDS):
    """-> simulated ns of the traced call, once per page-frame assignment"""
    out = []
    for seed in range(seeds):
        hp = C.bm.platform_from_constants(constants)[0]; hp.os_mm._rng = random.Random(seed)
        cycles = 0.0; timed = 0; warm = [case['warm']]
        for before, its in case['replay']:
            cycles += hp.run_loop(its, warm=True, warmup=C.warm_iterations(*warm, before)) * len(its); timed += len(its); warm = []
        out.append(hp.cycles_to_ns(cycles / timed) * case['chunks'])
    return out
