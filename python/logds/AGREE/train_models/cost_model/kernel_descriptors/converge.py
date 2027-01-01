#!/usr/bin/env python3
"""Adapts the probe extraction and the machine simulator until neither improves. The two sides share no evidence, so one cannot hide the other's error:
  ground truth   the ordered memory trace of the real kernel and its measured time. Traced with DynamoRIO (drmemtrace) when it is there: the real binary at its own vector width, AVX-512 and
                 -xHost builds included; else with valgrind lackey, which executes AVX2 at most (the timing and the program then use the AVX2 variant)
  extraction     how far the program's load bytes, store bytes and FP instructions are from the trace's (reported; the lowering follows from the source and has no switches: THEORY.md, 5).
  machine        constants moved while the REPLAY OF THE TRACE in hw.py (after the whole previous call) gets closer to the measured time on the training cases. No extraction is involved. Every other case is held out.
  structure      architectural alternatives of hw.py (STRUCTURE: replacement, inclusion of the last level, prefetchers ...), judged like the constants. The choice is written into the refined constants
                 file under "structure", which build_machine applies: this computer's configuration, nothing in the source changes.
All only accept a strict improvement, so the loop ends. Per kernel it then reports: machine error = replay / measured, extraction error = program / replay.
usage: converge.py (--probe BUILD/probe_kernel_cost | --measured pairing.json [--validation report.json]) --constants machine_constants.json --out DIR [--per-kernel 4] [--rounds 0] [--jobs N]
The constants must be of the traced vector width: machine constants of another width are replaced by a calibration of the right one. Traced runs need objdump, nm (binutils) and DynamoRIO (mise run build:dynamorio) or valgrind.

--measured (mise run adapt): the no-tracer loop on the times a pairing export already holds, over all its cases; nothing is run or timed, and constants that were measured are not moved.

--tracer none (also what `auto` does when neither is there): no trace, no replay. Rules and constants are judged by one thing, the program's PREDICTION against the measured time on the training
cases (the odd ones and the microbenchmarks guard the result). Less to install and much faster, but extraction and machine model cannot be told apart: an error in one can be absorbed by the other.
Writes, each name carrying the processor, the vector width (avx2 / avx512) and the start of the run (export_names.py): DIR/converge_*.json and .log, machine_constants_refined_*.json, extraction_rules_*.json;
and, only if neither the held-out predictions nor all of them get worse with them, DIR/extraction_rules.json: the same rules under the name pair_hw.py --rules reads (copy it next to pair_hw.py to use it)."""
import argparse, contextlib, struct, tempfile, zipfile, bisect, collections, concurrent.futures, gc, glob, json, math, multiprocessing, os, pickle, re, shutil, subprocess, sys, time
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, 'machine_sim', 'portable'))
import numpy as np
import export_names as xn
import pair_hw as P
import build_machine as bm
import trace_replay as TR      # DynamoRIO's view lines and module map, as trace_check.py reads them
import timing_core as tc
from machine_sim.hw import AccessKind, GatherDescriptor, LoopIteration, OpClass
from machine_sim.probecalls import Access, Ops, simulate
import machine_sim.hypotheses as H
from machine_sim.instructions import floor_ns

CHUNK = 64                    # kernel instructions per replayed "iteration"
WINDOW = 25                   # the timed part of a call: windows of this many chunks, evenly spread over the whole call ...
WINDOWS = 16                  # ... at most this many (when a call has more, every other one is dropped and the spacing doubles)
LINE = 64
ACCESS_CAP = 1_500_000        # a case with more accesses than this in its program is LARGE
REPLAY_CAP = 4_000_000      # a beyond-LLC case with more accesses than this is not traced: its accesses are held in memory (some GB at this size)
BYTES_CAP = 2 << 20           # ... or with more array bytes. DynamoRIO traces the large ones too; valgrind cannot (the probe fills the arrays under it, which dominates a trace)
STEPS = (0.7, 1.4)
# constants that may be moved (those the simulator reads for the core and the hierarchy); the probed value stays in the output next to the moved one
# architectural alternatives of hw.py ({component.attribute of build_machine: values}); what a core does here is not something a probe measures as a number, so it is chosen like a constant: by the fit
STRUCTURE = {'l1.replacement': ('LRU', 'BIT_PLRU', 'FIFO', 'SRRIP'), 'l2.replacement': ('LRU', 'BIT_PLRU', 'FIFO', 'SRRIP'), 'llc.replacement': ('LRU', 'BIT_PLRU', 'FIFO', 'SRRIP'),
             'l1.has_4k_aliasing': (False, True), 'mem.llc_inclusion': ('NINE', 'INCLUSIVE', 'VICTIM'), 'prefetcher.adjacent_line': (False, True), 'prefetcher.distance': (2, 4, 8, 16), 'prefetcher.min_train': (1, 2, 3),
             'prefetcher.stride_enabled': (True, False), 'prefetcher.stream_enabled': (True, False), 'prefetcher.trains_on_stores': (False, True), 
             'mshrs.hits_consume_entry': (False, True),
             # chosen once by the calibration on microbenchmarks, judged again here on the kernels
             'stores.drain_in_order': (False, True), 'stores.nt_bypasses_cache': (False, True), 'mem.sw_prefetch_level': (None, 0, 1), 'dram.channel_queue': (False, True),
             'dram.spacing_model': ('NONE', 'CURVE'), 'mshrs.allocate_before_walk': (False, True), 'pwc.starts_at': ('L1', 'L2'), 'pwc.walk_holds_fill_buffer': (False, True), 'pwc.serialize_with_miss': (True, False)}
STRUCTURE_GAIN = 0.01         # a structural change must lower the training error by this much (a constant's step: 0.003): many alternatives and few cases, small gains are noise
KNOBS = ('issue_per_cycle', 'load_ports_per_cycle', 'store_ports_per_cycle', 'rob_entries', 'mshr_entries', 'l1_ns', 'l2_ns', 'llc_ns', 'dram_ns', 'l2_serve_bytes_per_cycle', 'llc_serve_bytes_per_cycle',
         'dram_bandwidth_gbps', 'op_tp_ns_FMA', 'op_lat_ns_FMA', 'op_tp_ns_FP_ADD', 'op_lat_ns_FP_ADD', 'op_tp_ns_SHUFFLE', 'op_tp_ns_VEC_ALU')


UNEXPLAINED = 0.30      # median relative error above which a kernel counts as not explained
FIT_ITERS = int(os.environ.get('SIM_FIT_ITERS', 16000))      # the fit predicts every case hundreds of times: a case whose sample is not stable within this many iterations is reported, not fitted


def size_samples(chosen, desc, constants, sampled, jobs, say):
    """each case's sample size (from the pairing export when it has it); c['unstable']: its prediction still moves at FIT_ITERS, so it is no evidence about the machine"""
    for c in chosen:
        if sampled.get((c['kernel'], tuple(c['args']))): c['sim'] = sampled[(c['kernel'], tuple(c['args']))]
    H.sample_sizes(chosen, desc, constants, {}, FIT_ITERS, jobs)
    n = sum(c['unstable'] for c in chosen)
    if n: say(f'{n} of {len(chosen)} cases need more than {FIT_ITERS} simulated iterations to give a stable prediction: reported, neither fitted nor evidence (SIM_FIT_ITERS raises the limit)')


def classify(op, operands):
    """one line of objdump -d --no-show-raw-insn -> (op class or None, register it accumulates into or None, is FP arithmetic, register it writes or None)"""
    args = re.split(r',(?![^()]*\))', re.sub(r'\{[^}]*\}', '', operands.split('#')[0]).strip()); fp = bool(re.match(r'v?(fn?m(add|sub)\d+|add|sub|mul|div|sqrt|max|min)[ps][sd]$', op))
    cls = None
    if fp: cls = 'FMA' if ('fm' in op or 'mul' in op) else 'FP_DIV' if 'div' in op else 'FP_SQRT' if 'sqrt' in op else 'FP_ADD'
    elif re.match(r'v?(shuf|perm|unpck|extract|insert|hadd|broadcast|movhl|movlh)', op): cls = 'SHUFFLE'
    elif op.startswith('vp') or op.startswith('vxor') or op.startswith('vand'): cls = 'VEC_ALU'
    acc = args[-1] if fp and len(args) > 1 and ('231' in op or (cls == 'FP_ADD' and args[-1] in args[:-1])) else None
    number = lambda r: (re.match(r'%[xyz]mm(\d+)', r) or [None, None])[1]
    return (cls, number(acc) if acc else None, fp, number(args[-1]) if args[-1][-1:].isdigit() else None)


def kernel_code(probe, targets='AVX2'):
    """(sorted starts, ends) of every function compiled for the Highway target(s) matching `targets`, and {offset: (op class or None, register it accumulates into or None, is FP arithmetic, register it writes or None)} from objdump.
    Registers are numbered without their width: xmm3, ymm3 and zmm3 are the same one."""
    spans = []
    for l in subprocess.run(['nm', '-C', '-S', '--defined-only', probe], capture_output=True, text=True, check=True).stdout.splitlines():
        m = re.match(r'([0-9a-f]+) ([0-9a-f]+) [TtWw] (.*)', l)
        if m and re.search(f'::N_({targets})::', m[3]): spans.append((int(m[1], 16), int(m[1], 16) + int(m[2], 16)))
    spans.sort(); ins = {}
    for lo, hi in spans:
        text = subprocess.run(['objdump', '-d', '--no-show-raw-insn', f'--start-address={lo:#x}', f'--stop-address={hi:#x}', probe], capture_output=True, text=True, check=True).stdout
        for l in text.splitlines():
            m = re.match(r'\s*([0-9a-f]+):\s+(\S+)\s*(.*)', l)
            if not m: continue
            ins[int(m[1], 16)] = classify(m[2], m[3])
    return [s for s, _ in spans], [e for _, e in spans], ins


def add_access(mem, kind, addr, size, width):
    """appends one access of an instruction. valgrind reports a vector access of an FMA, gather or masked move lane by lane; lanes that are adjacent in memory are one access of the machine."""
    if mem and mem[-1][0] == kind and mem[-1][1] + mem[-1][2] == addr and mem[-1][2] + size <= width: mem[-1] = (kind, mem[-1][1], mem[-1][2] + size)
    else: mem.append((kind, addr, size))


# record types of a DynamoRIO trace (clients/drcachesim/common/trace_entry.h, trace_type_t); a record is {u16 type, u16 size, u64 address}
DR_INSTR = frozenset((10, 11, 12, 13, 14, 15, 16, 30, 31, 48, 49))      # fetched instructions, taken / untaken jumps included (not the repeats of a rep string, as trace_replay.dynamorio_lines)
DR_DATA = {0: 'L', 1: 'S'}


def dynamorio_events(folder):
    """(kind 'I'|'L'|'S', address, size) from the converted trace. Read directly: the `view` tool that prints it writes unbuffered text, minutes per trace"""
    found = glob.glob(os.path.join(folder, 'trace', '*.trace.zip'))
    if len(found) != 1: raise RuntimeError(f'DynamoRIO: expected one zipped thread trace in {folder}/trace, found {len(found)}')
    with zipfile.ZipFile(found[0]) as z:
        for name in sorted(z.namelist()):
            with z.open(name) as f:
                while block := f.read(12 << 16):
                    for t, size, addr in struct.iter_unpack('<HHQ', block):
                        if t in DR_INSTR: yield 'I', addr, size
                        elif t in DR_DATA: yield DR_DATA[t], addr, size


def lackey_events(lines):
    for l in lines:
        if l[0] == 73: a, sz = l[3:].split(b','); yield 'I', int(a, 16), int(sz)            # 'I  pc,size'
        elif l[0] == 32: a, sz = l[3:].split(b','); yield l[1:2].decode(), int(a, 16), int(sz)      # ' L addr,size' (S store, M modify)


def converter(drrun, folder):
    """the command that turns the raw records into the trace. The converter alone: asking an analysis tool (basic_counts) converts too, and then reads the whole trace again
    for counts nobody uses - the same trace in almost half the time. A DynamoRIO without the converter program falls back to that"""
    alone = os.path.join(os.path.dirname(os.path.dirname(os.path.realpath(drrun))), 'clients', 'bin64', 'drraw2trace')
    return [alone, '-indir', folder] if os.access(alone, os.X_OK) else [drrun, '-t', 'drmemtrace', '-indir', folder, '-tool', 'basic_counts']


def dynamorio_record(probe, argv, drrun, folder, calls=1):
    """records `calls` calls of the kernel and converts the trace; returns its directory"""
    env = {**os.environ, 'LOGDS_PROBE_CALLS': str(calls)}
    fixed = ['setarch', os.uname().machine, '-R'] if shutil.which('setarch') and subprocess.run(['setarch', os.uname().machine, '-R', 'true'], capture_output=True).returncode == 0 else []      # no address randomisation: runs repeat
    run = subprocess.run([*fixed, drrun, '-t', 'drmemtrace', '-offline', '-outdir', folder, '--', probe, *argv], stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True, env=env)
    dirs = glob.glob(os.path.join(folder, 'drmemtrace.*.dir'))
    if run.returncode or not dirs: raise RuntimeError(f'DynamoRIO: exit {run.returncode}: {run.stderr[-300:]}')
    run = subprocess.run(converter(drrun, dirs[0]), capture_output=True, text=True)
    if run.returncode: raise RuntimeError(f'DynamoRIO conversion: exit {run.returncode}: {run.stderr[-300:]}')
    return dirs[0]


@contextlib.contextmanager
def trace_events(probe, argv, drrun):
    """(events of one call, load address of the executable). drrun: DynamoRIO's; None: valgrind"""
    if not drrun:
        base = TR.probe_image(probe)[0]
        rfd, wfd = os.pipe(); env = {**os.environ, 'LOGDS_PROBE_CALLS': '1', 'LOGDS_PROBE_NO_AVX512': '1'}
        p = subprocess.Popen(['valgrind', '--tool=lackey', '--trace-mem=yes', f'--log-fd={wfd}', probe, *argv], pass_fds=(wfd,), stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, env=env)
        os.close(wfd)
        try:
            with os.fdopen(rfd, 'rb', buffering=1 << 20) as f:
                yield lackey_events(f), base
            if p.wait(): raise RuntimeError(f'valgrind: exit {p.returncode}')
        finally:
            if p.poll() is None: p.kill(); p.wait()
        return
    probe = os.path.realpath(probe)
    with tempfile.TemporaryDirectory(dir=os.environ.get('LOGDS_TRACE_DIR') or None) as d:      # a large case's trace is gigabytes: say where it goes
        folder = dynamorio_record(probe, argv, drrun, d)
        mods = TR.dynamorio_modules(os.path.join(folder, 'raw', 'modules.log'), probe)
        if not mods: raise RuntimeError('DynamoRIO: the probe is not in the module list of its own trace')
        yield dynamorio_events(folder), min(m[0] for m in mods)


def trace(probe, base, args, code, width=32, drrun=None, cap=0):
    """One call of the kernel, traced -> ([(lines since the previous segment, timed instructions)], lines of the call, number of instructions, (load bytes, store bytes, FP instructions)). Read as a stream, so memory
    does not grow with the kernel. `lines`: every cache line the call touches -> was it written, in the order of LAST use: replaying it leaves an LRU cache as the whole previous call would."""
    starts, ends, ins = code
    with trace_events(probe, [base] + [str(x) for x in args] + (['x'] if base == 'outer' else []), drrun) as (events, loaded_at):
        seen = [0, None, None]

        def select(a):
            off = a - loaded_at; k = bisect.bisect_right(starts, off) - 1
            if k >= 0 and off < ends[k]: return off
            seen[0] += 1; seen[1] = a if seen[1] is None or a < seen[1] else seen[1]; seen[2] = a if seen[2] is None or a > seen[2] else seen[2]
            return None
        out = window_call(events, select, ins, width, cap)
    if out is None: raise RuntimeError(f'no kernel instruction in the trace (dispatch target or load address differs): {base} {args}, {seen[0]} instructions traced'
                                       + (f' at {seen[1]:#x}..{seen[2]:#x}' if seen[0] else '') + f'; the kernel was expected at {loaded_at + starts[0]:#x}..{loaded_at + ends[-1]:#x}')
    return out


def window_call(events, select, ins, width=32, cap=0):
    """the events of one call -> what trace() returns, None when no instruction is selected. select(address) -> the key of the instruction in `ins`, None to leave it (and its accesses) out"""
    kept = {}; lines = collections.OrderedDict(); gap = collections.OrderedDict(); every = 1; window = -1; part = None; cur = None; n = lb = sb = fp = 0; size = WINDOW * CHUNK
    for kind, a, sz in events:
        if kind == 'I':
            off = select(a)
            if off is None: cur = None; continue
            cur = []
            if n % size == 0:                            # a new window of the call: is it one of the timed ones?
                window += 1
                if len(kept) >= WINDOWS:
                    every *= 2; thinned = {}; carry = collections.OrderedDict()
                    for i in sorted(kept):               # a dropped window is still executed: its lines go into the history before the next kept one
                        before, items = kept[i]; merge_lines(carry, before, cap)
                        if i % every == 0: thinned[i] = (carry, items); carry = collections.OrderedDict()
                        else: merge_lines(carry, window_lines(items), cap)
                    kept = thinned; merge_lines(carry, gap, cap); gap = carry
                part = None
                if window % every == 0: kept[window] = (gap, []); part = kept[window][1]; gap = collections.OrderedDict()
            n += 1; fp += ins[off][2] if off in ins else 0
            if part is not None: part.append((off, cur))
        elif cur is not None:
            wrote = kind != 'L'
            add_access(cur, kind, a, sz, width)
            if kind in 'LM': lb += sz
            if kind in 'SM': sb += sz
            for line in range(a // LINE, (a + sz - 1) // LINE + 1):
                touch(lines, line, wrote, cap)
                if part is None: touch(gap, line, wrote, cap)
    if not n: return None
    segments = []                                            # (lines touched since the previous segment, timed instructions); windows with nothing between them are one segment
    for i in sorted(kept):
        before, items = kept[i]
        if segments and not before: segments[-1][1].extend(items)
        else: segments.append((before if segments or i else collections.OrderedDict(), list(items)))
    return segments, lines, n, (lb, sb, fp)


def touch(history, line, wrote, cap):
    """history: line -> was it written, least recently used first, at most `cap` lines (what the caches can still hold)"""
    old = history.pop(line, False); history[line] = old or wrote
    if cap and len(history) > cap: history.popitem(last=False)


def merge_lines(history, later, cap):
    for line, wrote in later.items(): touch(history, line, wrote, cap)


def window_lines(items):
    out = collections.OrderedDict()
    for _, mem in items:
        for kind, a, sz in mem:
            for line in range(a // LINE, (a + sz - 1) // LINE + 1): touch(out, line, kind != 'L', 0)
    return out


def chunks(stream, ins):
    """the instruction stream as LoopIterations of CHUNK instructions: its accesses in order, its operation classes, and the longest accumulation chain (instructions adding into one register
    with no other write of that register in between: a register that is written afresh starts a new chain)"""
    out = []; sid = {}
    for i in range(0, len(stream), CHUNK):
        part = stream[i:i + CHUNK]; gs = []; ops = collections.Counter(); run = collections.Counter(); longest = collections.Counter(); loads = stores = 0
        for off, mem in part:
            cls, acc, _, written = ins.get(off, (None, None, False, None))
            if cls: ops[OpClass[cls]] += 1
            if acc: run[acc] += 1; longest[OpClass[cls]] = max(longest[OpClass[cls]], run[acc])
            elif written: run.pop(written, None)
            for k, a, s in mem:
                st = k != 'L'; loads += not st; stores += st
                gs.append(GatherDescriptor(a, [1], [0], s, sid.setdefault((off, st), len(sid) + 1), st, AccessKind.STORE if st else AccessKind.LOAD))
        out.append(LoopIteration(gs, 0.0, max(2, len(part)), 0, ops=dict(ops), chain=dict(longest), loads=loads, stores=stores))
    return out


def warm_up(lines):
    """the previous call, as far as the caches and TLBs remember it: each of its lines once, in the order of last use"""
    return [LoopIteration([GatherDescriptor(l * LINE, [1], [0], LINE, 0, w, AccessKind.STORE if w else AccessKind.LOAD) for l, w in lines.items()], 0.0, 2, 0)]


def pack_lines(lines):
    """the same history as two flat arrays (line, written). The traced cases are inherited by forked workers: an object per line costs hundreds of bytes and is copied into every
    worker that reads it (its reference count changes); an array is 9 bytes a line and stays shared"""
    return np.fromiter(lines, np.int64, len(lines)), np.fromiter(lines.values(), np.bool_, len(lines))


def warm_iterations(*histories, block=4096):
    """warm_up of the histories one after the other, built as the simulator reads it: only `block` lines exist as objects at a time"""
    for lines, wrote in histories:
        for i in range(0, len(lines), block):
            yield from warm_up(dict(zip(lines[i:i + block].tolist(), wrote[i:i + block].tolist())))


def program_counts(prog, vb):
    lb = sb = fp = 0.0
    for n in prog.root.children:
        t = float(n.trips)
        for x in n.body:
            if isinstance(x, Access):
                by = t * x.count * max(1, x.lanes if x.lanes else vb // 4) * (vb if x.vector else 4)
                if x.kind is AccessKind.LOAD: lb += by
                elif x.kind in (AccessKind.STORE, AccessKind.NT_STORE): sb += by
            elif isinstance(x, Ops): fp += t * sum(v for k, v in x.counts.items() if k in (OpClass.FMA, OpClass.FP_ADD, OpClass.FP_DIV, OpClass.FP_SQRT))
    return lb, sb, fp


def mismatch(prog_c, true_c):
    """mean |log ratio| of the three counts, each smoothed by 2% of the trace's own volume so that a count that is zero on both sides costs nothing"""
    e = (0.02 * (true_c[0] + true_c[1]) + 1, 0.02 * (true_c[0] + true_c[1]) + 1, 0.02 * true_c[2] + 1)
    return sum(abs(math.log((p + s) / (t + s))) for p, t, s in zip(prog_c, true_c, e)) / 3


G = {}                                          # inherited by the forked workers: the traced cases


def lines_cap(constants):
    """lines of history worth replaying: a quarter more than the last level holds"""
    hp = bm.platform_from_constants(constants)[0]; llc = hp.mem.levels[-1].store
    return int(1.25 * llc.num_sets * llc.ways)


def select_cases(desc, L, per_kernel, kernels=None, large=True):
    """per kernel, cases spread over the sizes, every second one held out. The large ones (arrays over BYTES_CAP or more than ACCESS_CAP accesses: where the predictions are worst) come first
    and are chosen on their own, so that they are never crowded out; large=False leaves them out (valgrind is too slow for them)"""
    by = {}
    for name, base, args in P.all_cases(False, set(kernels.split(',')) if kernels else None):
        prog = P.build(desc, base, args, L)[0]
        size = sum(float(n.trips) * sum(x.count for x in n.body if isinstance(x, Access)) for n in prog.root.children)
        big = sum(map(float, prog.arrays.values())) > BYTES_CAP or size > ACCESS_CAP
        if size > 0 and (large or not big): by.setdefault((not big, name), []).append((size, base, args))
    chosen = []
    for (small, name), v in sorted(by.items()):
        v.sort(); n = min(per_kernel, len(v)); picks = sorted({round(j * (len(v) - 1) / max(1, n - 1)) for j in range(n)})
        chosen += [dict(kernel=name, base=v[j][1], args=list(v[j][2]), held=bool(k % 2), large=not small) for k, j in enumerate(picks)]
    return chosen


def beyond_llc(desc, L, vb, llc, kernels=None):
    """per kernel, the cheapest case whose ONE call touches more than the last-level cache holds -> (cases, kernels that have none within REPLAY_CAP)"""
    best = {}; names = set()
    for name, base, args in P.all_cases(False, set(kernels.split(',')) if kernels else None):
        names.add(name); prog = P.build(desc, base, args, L)[0]
        n = sum(float(l.trips) * sum(x.count * max(1, x.lanes or vb // 4) for x in l.body if isinstance(x, Access)) for l in prog.root.children)
        if 0 < n <= REPLAY_CAP and P.footprint(P.leaf_loops(prog.root), {}, prog.arrays, vector_bytes=vb) > llc and (name not in best or n < best[name][0]): best[name] = (n, base, args)
    return [dict(kernel=k, base=b, args=list(a), held=True, large=True, beyond_llc=True) for k, (_, b, a) in sorted(best.items())], sorted(names - set(best))


def replay_one(job):
    i, constants = job; c = G['cases'][i]; hp, _, _ = bm.platform_from_constants(constants)
    cyc = 0.0; timed = 0; warm = [c['warm']]
    for before, its in c['replay']:                    # each segment starts from what the call itself left in the caches, not from the previous call alone
        cyc += hp.run_loop(its, warm=True, warmup=warm_iterations(*warm, before)) * len(its); timed += len(its); warm = []
    return hp.cycles_to_ns(cyc / timed) * c['chunks']


def predict_one(job):
    """hw.py's time for the program extracted from the source: no trace involved"""
    i, constants, rules, L, vb = job; c = G['cases'][i]
    Cn = {k: v['value'] for k, v in json.load(open(constants))['constants'].items() if v['value'] is not None}
    prog = P.build(G['desc'], c['base'], c['args'], L, rules)[0]; prog.state, _ = P.declared_state(prog, Cn); hp, _, _ = bm.platform_from_constants(constants)
    ns = simulate(prog, hp, {}, 4, vb, c.get('iters', FIT_ITERS), 1, warm_share=0.5).ns
    return max(ns, floor_ns(c.get('instructions'), Cn, hp))


def lerr(x, y): return abs(math.log(max(x, 1e-9) / y))
def median(v): v = sorted(v); return v[len(v) // 2] if v else None


def microbenchmarks(probed, moved, folder, say, measured=None, quick=True):
    """(median |error| with the probed constants, with the moved ones) of validate_machine.py --quick on the patterns the probes did not use; None when it cannot run"""
    script = os.path.join(HERE, 'machine_sim', 'portable', 'validate_machine.py'); mp = os.path.join(folder, 'trial_constants.json'); json.dump(moved, open(mp, 'w'))
    first, second = os.path.join(folder, 'guard_probed.json'), os.path.join(folder, 'guard_moved.json')
    say('checking the moved constants on the microbenchmark patterns (validate_machine.py)' + (f', on the times of {os.path.basename(measured)}: nothing is run' if measured else ''))
    if measured: first = measured          # the report already holds what the simulator said with the probed constants (the defaults have not changed): not computed again
    for constants, out, replay in (((mp, second, measured),) if measured else ((probed, first, None), (mp, second, first))):
        r = subprocess.run([sys.executable, script, '--constants', os.path.abspath(constants), '--out', os.path.abspath(out), *(['--quick'] if quick else []), *(['--replay', os.path.abspath(replay)] if replay else [])], capture_output=True, text=True, cwd=folder)
        if r.returncode or not os.path.exists(out): say(f'  validate_machine.py failed, no check: {(r.stderr or r.stdout).strip()[-200:]}'); return None
    os.remove(mp)
    err = lambda p: median([abs(x['err']) for x in json.load(open(p))['rows'] if x.get('role') == 'heldout'])
    e0, e1 = err(first), err(second); say(f'  median error on patterns not used by the probes: probed {100 * e0:.1f}%, moved {100 * e1:.1f}%'); return e0, e1


def vector_bytes(path): return int(json.load(open(path))['constants'].get('vector_bytes', {}).get('value') or 32)


def find_drrun(given=None):
    """the given one ($DRRUN), else the one built from submodules/dynamorio, else the one on PATH; None when there is none"""
    root = HERE
    while root != os.path.dirname(root) and not os.path.exists(os.path.join(root, 'mise.toml')): root = os.path.dirname(root)
    return next((x for x in (given or os.environ.get('DRRUN'), os.path.join(root, 'BUILD-dynamorio', 'bin64', 'drrun'), shutil.which('drrun')) if x and os.path.exists(x)), None)


def measured_cases(doc, desc, L):
    """every case a pairing export has a time for. Per kernel every second size is held out. A program that lacks the size of one of its arrays is a gap of the extraction: such a case is reported but
    is neither fitted nor a guard (the simulator's configuration must not be bent to make up for it)"""
    base = {(name, tuple(args)): b for name, b, args in P.all_cases(False, None)}; by = {}
    for r in doc['cases']:
        key = (r['kernel'], tuple(r['args']))
        if not r.get('measured_ns') or key not in base: continue
        prog, _, _, notes = P.build(desc, base[key], r['args'], L)
        if not prog.root.children: continue
        size = sum(float(n.trips) * sum(x.count for x in n.body if isinstance(x, Access)) for n in prog.root.children)
        by.setdefault(r['kernel'], []).append((size, r['args'], dict(kernel=r['kernel'], base=base[key], args=list(r['args']), measured_ns=r['measured_ns'], measured_reps_ns=r.get('measured_reps_ns'), measured_huge_ns=r.get('measured_huge_ns'), instructions=r.get('instructions'), gap=any('size unknown' in n for n in notes))))
    out = []
    for name, v in sorted(by.items()):
        for k, (_, _, c) in enumerate(sorted(v, key=lambda x: (x[0], x[1]))): out.append(dict(c, held=bool(k % 2)))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0]); ap.add_argument('--probe'); ap.add_argument('--measured', help='a pairing_*.json of this computer: its measured times are used, NOTHING is run or timed (no probes, no trace, no sudo); only the configuration of the simulator and the lowering rules change'); ap.add_argument('--validation', help='with --measured: a validation_report_*.json, the guard on the microbenchmark patterns is then re-scored from its times'); ap.add_argument('--constants', help='calibrated for AVX2; when absent or of another vector width, --build is calibrated for AVX2 first'); ap.add_argument('--out', required=True); ap.add_argument('--build', help='CMake build directory with probe_machine (default: the folder of --probe)'); ap.add_argument('--quick', action='store_true', help='quick calibration, when one is needed')
    ap.add_argument('--per-kernel', type=int, default=4); ap.add_argument('--rounds', type=int, default=0, help='0 (default): until nothing improves'); ap.add_argument('--reps', type=int, default=5); ap.add_argument('--core', default='auto'); ap.add_argument('--jobs', type=int, default=0); ap.add_argument('--kernels')
    ap.add_argument('--tracer', choices=('auto', 'dynamorio', 'valgrind', 'none'), default='auto'); ap.add_argument('--drrun', help="DynamoRIO's drrun (default $DRRUN, then BUILD-dynamorio/bin64/drrun of the repository, then PATH)")
    ap.add_argument('--isa', choices=('native', 'avx2'), default='native', help='avx2: DynamoRIO traces (and the run times) the AVX2 variant, as valgrind must')
    ap.add_argument('--times', help='JSON file of measured call times: cases found there are not timed again (to compare tracers on the same measurements), new ones are added')
    ap.add_argument('--rules-from', help='an extraction_rules.json of an earlier adaptation: its rules are on from the start, so that the adaptation continues where it stopped')
    ap.add_argument('--ledger-from', help="this machine's hypothesis ledger of an earlier experiment: its verdicts and history are carried on"); ap.add_argument('--no-hypotheses', action='store_true', help='adapt without testing causes first (nothing is crossed out)')
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
    where = os.environ.get('LOGDS_TRACE_DIR')
    if where and not os.path.isdir(where): raise SystemExit(f'LOGDS_TRACE_DIR={where} is not a folder (is the disk mounted?)')     # never create it: an unmounted disk would fill this one
    os.environ['LOGDS_TRACE_DIR'] = os.path.abspath(where or a.out)      # default: the results' disk, not /tmp
    print(f"temporary traces in {os.environ['LOGDS_TRACE_DIR']} ({shutil.disk_usage(os.environ['LOGDS_TRACE_DIR']).free / 1e9:.0f} GB free)", flush=True)
    old = None
    if a.measured:
        old = json.load(open(a.measured)); a.tracer = 'none'
        if not a.constants or vector_bytes(a.constants) != old.get('vector_bytes'): raise SystemExit('--measured needs the --constants of the same vector width as the times')
    elif not a.probe: ap.error('--probe (to time the kernels) or --measured (to reuse times) is needed')
    drrun = find_drrun(a.drrun) if a.tracer in ('auto', 'dynamorio') else None
    tracer = 'dynamorio' if drrun else a.tracer if a.tracer != 'auto' else 'valgrind' if shutil.which('valgrind') else 'none'
    traced = tracer != 'none'
    if a.tracer == 'dynamorio' and not drrun: raise SystemExit('--tracer dynamorio: no drrun (mise run build:dynamorio, or --drrun / $DRRUN)')
    for tool in {'dynamorio': ('objdump', 'nm'), 'valgrind': ('valgrind', 'objdump', 'nm'), 'none': ()}[tracer]:
        if not shutil.which(tool): raise SystemExit(f'converge.py needs {tool} on the PATH')
    started = time.time(); when = xn.stamp(started); model = xn.cpu_model()
    cpuflags = next((l for l in open('/proc/cpuinfo') if l.startswith('flags')), '')
    vb = 32 if tracer == 'valgrind' or a.isa == 'avx2' else vector_bytes(a.constants) if a.constants else 64 if ' avx512f' in cpuflags else 32
    isa = {16: 'sse', 32: 'avx2', 64: 'avx512'}[vb]
    # before anything runs a kernel: the loop counts of a case are cached at the first count, and choosing the cases already counts them
    if vb == 32: os.environ['LOGDS_PROBE_NO_AVX512'] = '1'      # count, time and trace the AVX2 variant: the only one valgrind runs
    out = lambda what, ext='json': os.path.join(a.out, xn.name(what, model, vb, when, ext))
    log = open(out('converge', 'log'), 'w')
    def say(m): print(m, flush=True); log.write(m + '\n'); log.flush()
    say(f'machine: {model}; {isa}; traced with {"DynamoRIO " + drrun if drrun else "valgrind (AVX2 at most)" if traced else "nothing: predictions against measured times"}; started {when}')
    dpath = os.path.join(a.out, 'descriptors.json')
    subprocess.run([sys.executable, os.path.join(HERE, 'extract.py'), '--root', P.KERNELS, '--out', dpath], check=True, capture_output=True)
    desc = {f"{d['file']}::{d['function']}": d for d in json.load(open(dpath))}
    if not a.constants or vector_bytes(a.constants) != vb:
        kept = sorted(glob.glob(os.path.join(a.out, f'machine_constants_{xn.slug(model)}_{isa}_*.json')))      # calibrated earlier on this processor
        target = kept[-1] if kept else out('machine_constants')
        if not kept:
            say(f'calibrating this computer for {isa}, the vector width of the traces (several minutes)')
            cmd = [sys.executable, os.path.join(HERE, 'machine_sim', 'portable', 'calibrate_machine.py'), '--build', a.build or os.path.dirname(os.path.abspath(a.probe)), '--out', os.path.abspath(target), '--core', a.core] + (['--quick'] if a.quick else [])
            p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, cwd=a.out, env={**os.environ, **({'LOGDS_PROBE_NO_AVX512': '1'} if vb == 32 else {}), 'PYTHONUNBUFFERED': '1'})
            for line in p.stdout: say('  ' + line.rstrip())
            if p.wait(): raise SystemExit('the calibration failed')
        a.constants = target
    K = json.load(open(a.constants)); L = vb // 4
    if not (K.get('layout') or {}).get('ports'):                                          # constants calibrated before layout.py, or llvm-mca could not be read then: the OS view and the port wiring are added to the copy used here
        import layout
        K['layout'] = layout.layout(K['constants']); a.constants = os.path.join(os.path.abspath(a.out), 'constants_with_layout.json'); json.dump(K, open(a.constants, 'w'), indent=1)
    wiring = (K['layout'].get('ports') or {})
    say(f"port wiring: {wiring['source']}" + ''.join(f'; {c} not used ({w})' for c, w in wiring.get('left_out', {}).items()) if wiring else 'port wiring: none (llvm-mca not found): every class keeps its own units')
    # ---- cases: per kernel, small enough to trace, spread over the sizes
    chosen = measured_cases(old, desc, L) if old else select_cases(desc, L, a.per_kernel, a.kernels, large=tracer != 'valgrind')
    if old and a.kernels: chosen = [c for c in chosen if c['kernel'] in a.kernels.split(',')]
    if not old and tracer != 'valgrind' and not a.quick:       # one case per kernel that does not fit the last level, held out: it tests the accuracy there (valgrind is too slow for them)
        llc = bm.platform_from_constants(a.constants)[0].mem.levels[-1].store
        more, none = beyond_llc(desc, L, vb, llc.num_sets * llc.ways * 64, a.kernels); have = {(c['kernel'], tuple(c['args'])) for c in chosen}
        for c in chosen: c['beyond_llc'] = any((c['kernel'], c['args']) == (m['kernel'], m['args']) for m in more)
        chosen += [c for c in more if (c['kernel'], tuple(c['args'])) not in have]
        say(f"{len(more)} cases touch more than the last-level cache" + (f"; none small enough to trace for: {', '.join(none)}" if none else ''))
    missing = sorted({c[0] for c in P.all_cases(False, None)} - {c['kernel'] for c in chosen})
    if old: say(f"{len(chosen)} measured cases of {os.path.basename(a.measured)} ({sum(c['held'] for c in chosen)} held out; {sum(c['gap'] for c in chosen)} with an array of unknown size are reported only)")
    else: say(f"{len(chosen)} cases to trace ({sum(c['held'] for c in chosen)} held out)" + (f"; no case small enough to trace: {', '.join(missing)}" if missing and not a.kernels else '') + (f"; {sum(c['large'] for c in chosen)} of them large" if tracer != 'valgrind' else f'; large cases (over {BYTES_CAP >> 20} MiB of arrays or {ACCESS_CAP} accesses) are not traced by valgrind: use DynamoRIO'))
    core = None if old else tc.cpu(a.core)
    times = json.load(open(a.times)) if a.times and os.path.exists(a.times) else {}
    spread_file = a.times + '.reps' if a.times else None      # every repetition behind each median: the noise the verdicts are judged against
    spread = json.load(open(spread_file)) if spread_file and os.path.exists(spread_file) else {}
    from pinning import pinned
    with contextlib.nullcontext() if old else pinned(a.core):          # SHIELD=1 / GOVERNOR=1: isolated for the timings, released before the (long) fitting
        for c in () if old else chosen:                                                                       # all timings first: nothing else runs beside them
            key = f"{vb} {c['base']} {' '.join(map(str, c['args']))}"
            if key not in times: spread[key] = P.measure(a.probe, core, c['base'], c['args'], a.reps); times[key] = P.median(spread[key])
            c['measured_ns'] = times[key]; c['measured_reps_ns'] = spread.get(key); say(f"timed {c['kernel']:14s} {' '.join(map(str, c['args'])):22s} {c['measured_ns']:12.0f} ns")
    if a.times: json.dump(times, open(a.times, 'w'), indent=1); json.dump(spread, open(spread_file, 'w'))
    code = kernel_code(a.probe, r'AVX3\w*' if vb == 64 else 'AVX2') if traced else None
    for c in chosen if traced else ():
        ins = code[2]
        try: segments, lines, n_ins, c['true'] = trace(a.probe, c['base'], c['args'], code, vb, drrun, lines_cap(a.constants))
        except RuntimeError as exc:
            if not (drrun and c.get('large')): raise
            d = os.environ.get('LOGDS_TRACE_DIR') or tempfile.gettempdir()
            say(f"NOT TRACED {c['kernel']} {' '.join(map(str, c['args']))}: {exc} ({shutil.disk_usage(d).free >> 30} GiB free in {d}); left out"); c['untraced'] = True; continue
        timed = [x for _, items in segments for x in items]
        c['replay'] = [(pack_lines(before), chunks(items, ins)) for before, items in segments]; c['warm'] = pack_lines(lines)
        c['truncated'] = len(timed) < n_ins; c['chunks'] = n_ins / len(timed) * sum(len(its) for _, its in c['replay']); del timed, lines, segments      # call time = cycles per timed chunk x the chunks of the whole call
        say(f"traced {c['kernel']:14s} {' '.join(map(str, c['args'])):22s} {n_ins:9d} instructions, loads {c['true'][0]} B, stores {c['true'][1]} B, FP {c['true'][2]}" + (f' (timed on windows: {100 * len(c["replay"]) / c["chunks"]:.0f}% of the call)' if c['truncated'] else ''))
    chosen = [c for c in chosen if not c.get('untraced')]
    G['cases'] = chosen; G['desc'] = desc
    jobs = a.jobs or max(1, len(os.sched_getaffinity(0)))
    gc.freeze()                                      # the traced cases are shared with the workers, not copied by their collector
    pool = concurrent.futures.ProcessPoolExecutor(jobs, mp_context=multiprocessing.get_context('fork'))      # a worker that dies (memory) raises here instead of hanging
    tmp = os.path.join(a.out, 'trial_constants.json')
    def predict(path, rl, idx): return list(pool.map(predict_one, [(i, path, rl, L, vb) for i in idx]))
    def replays(K_, idx, rl=None):
        """the quantity the constants are fitted on: the replayed trace's time; without a tracer, the program's prediction under the rules `rl`"""
        json.dump(K_, open(tmp, 'w'))
        return dict(zip(idx, pool.map(replay_one, [(i, tmp) for i in idx]) if traced else predict(tmp, rl if rl is not None else rules, idx)))
    sampled = {(r['kernel'], tuple(r['args'])): r['sim'] for r in (old or {}).get('cases', []) if r.get('sim')}
    size_samples(chosen, desc, a.constants, sampled, jobs, say)
    for c in chosen: c['gap'] = c.get('gap') or c['unstable']
    pool.shutdown(); pool = concurrent.futures.ProcessPoolExecutor(jobs, mp_context=multiprocessing.get_context('fork'))      # forked again: the workers need the sizes
    train = [i for i, c in enumerate(chosen) if not c['held'] and not c.get('gap')]; held = [i for i, c in enumerate(chosen) if c['held'] and not c.get('gap')]
    if not train: raise SystemExit('no case has a stable prediction to fit on: raise SIM_FIT_ITERS')
    # ---- rule out before adapting: each cause is tried on every case with a stable prediction; what a ruled-out cause stands for is not moved
    mslug = xn.slug(model); ledger_path = os.path.join(a.out, f'hypotheses_{mslug}.json'); ledger = H.load(a.ledger_from or ledger_path, mslug); dead = set()
    def rule_out(constants, rl, stage):
        res = H.evaluate([c for c in chosen if not c['gap']], desc, constants, rl, jobs, say)
        H.record(ledger, res, dict(run=when, stage=stage, commit=os.environ.get('LOGDS_COMMIT', ''), constants=os.path.basename(constants)))
        for k, v in res['verdicts'].items(): say(f"  {k:28s} {v['verdict']:16s} fixes {len(v['fixed'])} of {v['off']}, breaks {v['broken']}")
        ledger['evaluation'] = dict(stage=stage, run=when, cases=[dict(kernel=c['kernel'], args=c['args'], measured_ns=c['measured_ns'], iters=c['iters']) for c in res['cases']], ns=res['ns'],
                                    unstable=[[c['kernel'], c['args']] for c in chosen if c['unstable']])
        H.save(ledger_path, ledger)
    if not a.no_hypotheses:
        say('causes, tested with the constants as given:'); rule_out(a.constants, {}, 'before adaptation'); dead = H.crossed_out(ledger)
        if dead: say('crossed out on this machine, not adapted: ' + ', '.join(sorted(dead)))
    structure = dict(STRUCTURE)
    if 'walkers' in H.supported(ledger): structure['pwc.walkers'] = (1, 2, 4)
    score = lambda rep, idx: sum(lerr(rep[i], chosen[i]['measured_ns']) for i in idx) / len(idx) if idx else 0.0

    def extraction(rules):
        return sum(mismatch(program_counts(P.build(desc, c['base'], c['args'], L, rules)[0], vb), c['true']) for c in chosen) / len(chosen)

    def program_ns(K_path, rl): return predict(K_path, rl, range(len(chosen)))

    K_now = json.loads(json.dumps(K)); switched = json.load(open(a.rules_from)).get('rules', {}) if a.rules_from else {}; rules = {r: bool(switched.get(r)) for r in P.RULES}
    what = 'replay' if traced else 'program'
    every = list(range(len(chosen))); rep0 = replays(K_now, every); json.dump(K_now, open(tmp, 'w')); prog0 = program_ns(tmp, rules)
    ports = None
    if wiring:                                                                            # what the shared ports are worth on their own, before anything is adapted
        own = json.loads(json.dumps(K_now)); del own['layout']['ports']; without = replays(own, every); json.dump(K_now, open(tmp, 'w'))
        ports = dict(replay_log_err_without=score(without, every), replay_log_err_with=score(rep0, every), median_ratio_without=median([without[i] / chosen[i]['measured_ns'] for i in every]), median_ratio_with=median([rep0[i] / chosen[i]['measured_ns'] for i in every]))
        say(f"shared ports: {what} |log err| {ports['replay_log_err_without']:.3f} without, {ports['replay_log_err_with']:.3f} with; median {what}/measured {ports['median_ratio_without']:.2f} -> {ports['median_ratio_with']:.2f}")
    history = []; e_ext = extraction(rules) if traced else None
    mism = lambda: f"extraction count mismatch {e_ext:.3f}; " if traced else ''
    say(f"start: {mism()}{what} |log err| train {score(rep0, train):.3f} held-out {score(rep0, held):.3f}")
    best = score(rep0, train); rep = dict(rep0)
    def current(K_, key):
        comp, attr = key.split('.', 1); json.dump(K_, open(tmp, 'w')); v = getattr(bm.component(bm.platform_from_constants(tmp)[0], comp), attr)
        return v.name if hasattr(v, 'name') else v
    for rnd in range(1, (a.rounds or 1000) + 1):
        changed = []
        for r in P.RULES:                                     # ---- extraction: counts only (traced)
            if rules[r]: continue
            if not traced:                                    # no counts to compare with: the rule must bring the predictions closer to the measured times
                t = replays(K_now, train, {**rules, r: True}); s = score(t, train)
                if s < best - 0.003: say(f'  round {rnd} extraction: rule {r} ON, train |log err| {best:.3f} -> {s:.3f}'); rules[r] = True; best = s; rep.update(t); changed.append(r)
                continue
            e = extraction({**rules, r: True})
            if e < e_ext - 1e-3: say(f'  round {rnd} extraction: rule {r} ON, count mismatch {e_ext:.3f} -> {e:.3f}'); rules[r] = True; e_ext = e; changed.append(r)
        for key, values in structure.items():                  # ---- structure before constants, so that a measured number is not moved to make up for a wrong mechanism; the best alternative of each choice
            if key in dead: continue
            now = current(K_now, key); tries = []
            say(f'  round {rnd} structure: trying {key} (now {now})')
            for value in values:
                if value == now: continue
                trial = json.loads(json.dumps(K_now)); trial.setdefault('structure', {})[key] = value; t = replays(trial, train); tries.append((score(t, train), str(value), value, trial, t))
            s, _, value, trial, t = min(tries, key=lambda x: x[:2])
            if s < best - STRUCTURE_GAIN:
                say(f'  round {rnd} structure: {key} {now} -> {value}, train |log err| {best:.3f} -> {s:.3f}'); K_now = trial; best = s; rep.update(t); changed.append(key)
        for name in [k for k in KNOBS if k not in dead]:      # ---- machine: replayed traces (or predictions) against measured times, training cases only
            v = K_now['constants'].get(name, {}).get('value')
            if old and K['constants'].get(name, {}).get('prov') != 'fitted': continue        # saved results: what was measured stays as measured, only choices change
            if not isinstance(v, (int, float)) or not v: continue
            for f in STEPS:
                trial = json.loads(json.dumps(K_now)); nv = max(1, round(v * f)) if isinstance(v, int) else v * f
                p0 = K['constants'][name].get('probed', K['constants'][name]['value'])      # the probed value survives a resumed adaptation: the bounds stay around it
                if nv == v or not 0.33 <= nv / p0 <= 3.0: continue          # a constant never leaves a third to three times its probed value
                trial['constants'][name] = dict(trial['constants'][name], value=nv, probed=p0, prov='fitted', method=f'converge.py: {"replayed kernel traces" if traced else "predicted against measured kernel times"} (probed {p0})')
                t = replays(trial, train); s = score(t, train)
                if s < best - 0.003:
                    say(f'  round {rnd} machine: {name} {v:.4g} -> {nv:.4g}, train |log err| {best:.3f} -> {s:.3f}'); K_now = trial; best = s; rep.update(t); changed.append(name); break
        rep = replays(K_now, every)
        history.append(dict(round=rnd, changed=changed, rules=dict(rules), structure=dict(K_now.get('structure') or {}), extraction_mismatch=e_ext, replay_train=score(rep, train), replay_held=score(rep, held)))      # replay_*: the program's error without a tracer
        say(f"round {rnd}: {mism()}{what} |log err| train {score(rep, train):.3f} held-out {score(rep, held):.3f}")
        if not changed: say('converged: nothing improves either side'); break
    else: say(f'stopped after {rnd} rounds (still improving)')
    probed = rep0 if traced else replays(K, every)          # without a tracer the comparison is under the SAME rules: probed against moved constants
    if held and score(rep, held) > score(probed, held) + 0.003:       # the guard: constants that only fit the training cases are not kept
        say(f'machine constants REJECTED: held-out error rose {score(probed, held):.3f} -> {score(rep, held):.3f}; the probed constants are kept'); K_now = K; rep = probed
    os.remove(tmp)
    guard = None
    if K_now is not K:                              # second guard, on evidence neither side was adapted to: the access patterns of validate_machine.py, one set of measured times, both sets of constants
        guard = microbenchmarks(a.constants, K_now, a.out, say, a.validation, a.quick) if not old or a.validation else None
        if guard and guard[1] > guard[0] + 0.01:
            say(f'machine constants REJECTED: median error on the microbenchmark patterns rose {100 * guard[0]:.1f}% -> {100 * guard[1]:.1f}%; the probed constants are kept (what was tried is under "tried")'); tried, K_now, rep = K_now, K, probed
        else: tried = None
    else: tried = None
    refined = out('machine_constants_refined'); json.dump(K_now, open(refined, 'w'), indent=1)
    prog1 = program_ns(refined, rules)
    # third guard: rules that agree better with the counts can still predict worse (two errors that cancelled): they are used only if the held-out PREDICTIONS do not get worse
    off = prog0 if K_now is K and not any(switched.values()) else program_ns(refined, {r: False for r in P.RULES})
    program_held = [score(dict(enumerate(off)), held or every), score(dict(enumerate(prog1)), held or every)]
    program_all = [score(dict(enumerate(off)), every), score(dict(enumerate(prog1)), every)]      # traced: measured times never chose a rule, so every case is evidence here
    pool.shutdown()
    if not a.no_hypotheses:
        say('causes, tested again with the configuration in use:'); rule_out(refined, rules, 'after adaptation')
    adopted = program_held[1] <= program_held[0] + 0.003 and program_all[1] <= program_all[0] + 0.003
    active = os.path.join(a.out, 'extraction_rules.json')
    for path in (out('extraction_rules'), active) if adopted else (out('extraction_rules'),):
        json.dump(dict(rules=rules, adopted=adopted, selected_by='converge.py', created=when, machine=model), open(path, 'w'), indent=1)
    if not adopted:
        if os.path.exists(active): os.remove(active)        # a previous run's rules must not stay in use
        say(f'extraction rules NOT ADOPTED: program |log err| held-out {program_held[0]:.3f} -> {program_held[1]:.3f}, all cases {program_all[0]:.3f} -> {program_all[1]:.3f} (they are recorded, predictions keep the previous lowering)')
    cases = [dict(kernel=c['kernel'], args=c['args'], held=c['held'], truncated=c.get('truncated'), measured_ns=c['measured_ns'], measured_reps_ns=c.get('measured_reps_ns'), beyond_llc=c.get('beyond_llc', False), trace_counts=c.get('true'), program_counts=program_counts(P.build(desc, c['base'], c['args'], L, rules)[0], vb),
                  replay_ns_before=rep0[i] if traced else None, replay_ns=rep[i] if traced else None, program_ns_before=prog0[i], program_ns=prog1[i], program_ns_in_use=(prog1 if adopted else off)[i]) for i, c in enumerate(chosen)]
    table = {}
    judged = [c for c, x in zip(cases, chosen) if not x['unstable']]              # an unstable prediction says nothing about the model: listed in the file, left out of the table
    for n in sorted({c['kernel'] for c in judged}) + (['all'] if judged else []):
        v = [c for c in judged if n in ('all', c['kernel'])]
        replayed = dict(machine_before=lambda c: c['replay_ns_before'] / c['measured_ns'], machine=lambda c: c['replay_ns'] / c['measured_ns'],
                        extraction_before=lambda c: c['program_ns_before'] / c['replay_ns_before'], extraction=lambda c: c['program_ns'] / c['replay_ns'])
        table[n] = {k: median([x for x in map(f, v)]) for k, f in dict(**(replayed if traced else {}),
                    error_before=lambda c: abs(c['program_ns_before'] / c['measured_ns'] - 1), error=lambda c: abs(c['program_ns'] / c['measured_ns'] - 1)).items()} | dict(n=len(v))
    say(f"{'kernel':14s} {'n':>2s}  " + (f"{'replay/measured':>17s}  {'program/replay':>17s}  " if traced else '') + f"{'program |err|':>15s}")
    for n, t in table.items():
        middle = f"{t['machine_before']:6.2f} -> {t['machine']:6.2f}  {t['extraction_before']:6.2f} -> {t['extraction']:6.2f}  " if traced else ''
        say(f"{n:14s} {t['n']:2d}  {middle}{100 * t['error_before']:5.0f}% -> {100 * t['error']:4.0f}%")
    # what is left after the machine AND the lowering rules were adapted: a kernel far off while the others fit is not a matter of the hardware configuration, but of how the kernel is described
    unexplained = {n: t['error'] for n, t in table.items() if n != 'all' and t['error'] > UNEXPLAINED}
    say('left unexplained by the machine configuration and the lowering rules (median |err| above %.0f%%): ' % (100 * UNEXPLAINED) + (', '.join(f'{n} {100 * e:.0f}%' for n, e in sorted(unexplained.items(), key=lambda x: -x[1])) or 'none'))
    changes = lambda K_: {k: [K['constants'][k]['value'], v['value']] for k, v in K_['constants'].items() if v['value'] != K['constants'][k]['value']}
    moved = changes(K_now)
    json.dump(dict(schema='agree.converge/1', tracer=tracer, vector_bytes=vb, machine=model, started=when, duration_s=round(time.time() - started, 1), refined_constants=refined, layout=K['layout'], unstable=[[c['kernel'], c['args']] for c in chosen if c['unstable']], shared_ports=ports, rules=rules, rules_adopted=adopted, program_held_log_err=program_held, program_all_log_err=program_all, moved=moved, unexplained=unexplained, tried=changes(tried) if tried else None, microbenchmark_guard=guard, structure=K_now.get('structure') or {}, structure_tried=(tried or {}).get('structure') if tried else None, history=history, table=table, cases=cases, missing=missing), open(out('converge'), 'w'), indent=1)
    say(f"duration {time.time() - started:.0f} s")
    say(f"written: {out('converge')} (and .log), {os.path.basename(refined)}" + (", extraction_rules.json" if adopted else ""))


if __name__ == '__main__': main()
