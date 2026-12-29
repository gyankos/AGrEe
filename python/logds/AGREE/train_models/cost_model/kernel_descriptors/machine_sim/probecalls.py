import math
"""Probe-call programs: what a kernel does, as a tree of basic operations whose parameters are expressions in the DATA INPUTS (sizes, strides, extents, rates), not numbers.
   Program = arrays (name -> bytes expr) + a declared start State + a tree
   Loop(trips, body)        one iteration = the body's basic operations; trips and every parameter are expressions evaluated with the data-input environment `env`
   Seq(children)            one after the other (the machine keeps the state each leaves)
   Repeat(count, child)     the child `count` times: the first from the declared state, the others from the state it left
 basic operations (the body of a Loop):  Access (an address stream: UNIT / STRIDED / INDIRECT / APPEND over an array, LOAD / STORE / NT_STORE / PREFETCH),  Ops (operation-class counts and the
 loop-carried chain), Branch (count and misprediction rate per iteration)
 State (declared, default EMPTY = every cache, TLB, page-walk cache and prefetch table flushed): optional arrays resident at a level (clean or dirty) and optional pollution by unrelated lines.
 Two backends read the same tree: `simulate` (this file: instantiate -> LoopIteration -> hw.py) and, later, a pricer from the measured probes alone. Nothing here knows a machine."""
import os, random, sys
from dataclasses import dataclass, field
from enum import Enum
from typing import Dict, List, Optional, Tuple, Union
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.dirname(HERE))
from features import evaluate
from machine_sim.hw import AccessKind, GatherDescriptor, HardwarePlatform, LoopIteration, OpClass


class ArrayClass(Enum):
    UNIT = 0          # consecutive elements (vector width when the access is a vector access)
    STRIDED = 1       # `stride` elements apart
    INDIRECT = 2      # a data-dependent element of the array's extent
    APPEND = 3        # a counter advanced by the loop (compaction / append): consecutive


@dataclass
class Access:
    array: str
    cls: ArrayClass = ArrayClass.UNIT
    kind: AccessKind = AccessKind.LOAD
    vector: bool = True
    count: int = 1                  # accesses per iteration
    stride: str = '1'               # elements (STRIDED)
    extent: Optional[str] = None    # elements of the array that an INDIRECT access draws from (default: the array's declared size)
    clustered: str = '0'            # INDIRECT: probability that a draw repeats one of the last 16 indices (locality of the index data)
    lanes: int = 1                  # a gather: this many element accesses per count (vgather)
    run: int = 0                    # elements: the stream is cut into contiguous runs of this many elements, each starting at a random run of the array (rows picked through an index array)
    wrap: Optional[str] = None      # STRIDED over a 2-D traversal: iteration i is element (i mod wrap) of the strided direction and block (i div wrap) of the unit direction (a column sum)


@dataclass
class Ops:
    counts: Dict[OpClass, int] = field(default_factory=dict)
    chain: Dict[OpClass, int] = field(default_factory=dict)


@dataclass
class Branch:
    count: str = '1'
    rate: str = '0.05'              # misprediction probability: a property of the data, so an expression in the data inputs


BasicOp = Union[Access, Ops, Branch]


@dataclass
class Loop:
    trips: str
    body: List[BasicOp]
    dep_distance: int = 0
    first_touch_pages: str = '0'
    fresh: Tuple[str, ...] = ()     # arrays freshly mapped by this loop: the first access to each 4 KiB page is a minor fault
    label: str = ''


@dataclass
class Seq: children: list
@dataclass
class Repeat:
    count: str
    child: object


@dataclass
class State:
    """declared start state; the default is empty caches"""
    resident: Tuple[Tuple[str, int, bool], ...] = ()     # (array, first level that holds it (0 = L1), dirty)
    pollute: float = 0.0                                 # fraction of every level filled with unrelated lines
    pollute_dirty: float = 0.0                           # of which dirty
    repeated: bool = False                               # the call was already made (the probe's warm-up): what one call touches is resident where it fits


@dataclass
class Program:
    root: object
    arrays: Dict[str, str] = field(default_factory=dict)     # array -> bytes (expression)
    state: State = field(default_factory=State)
    assumptions: List[str] = field(default_factory=list)
    unmodelled: List[str] = field(default_factory=list)
    order: Optional[tuple] = None    # how the loops of `root` (a Seq of them) nest: (times per parent execution, leaf index or None, children); None: one loop after the other


@dataclass
class SimResult:
    cycles: float                    # total, for the real trip counts
    ns: float
    loops: List[Tuple[str, float, float]]      # (label, cycles per iteration, trips)


SPAN = 1 << 30


def ev(expr, env, default=0.0):
    try: return float(evaluate(str(expr), env))
    except Exception: return default


def layout(prog: Program) -> Dict[str, int]:
    names = list(prog.arrays)
    def walk(n):
        if isinstance(n, Loop):
            for b in n.body:
                if isinstance(b, Access) and b.array not in names: names.append(b.array)
        elif isinstance(n, Seq):
            for c in n.children: walk(c)
        elif isinstance(n, Repeat): walk(n.child)
    walk(prog.root)
    return {a: (k + 1) * SPAN for k, a in enumerate(names)}


def base_layout_for(loop: Loop) -> Dict[str, int]:
    names = []
    for b in loop.body:
        if isinstance(b, Access) and b.array not in names: names.append(b.array)
    return {a: (k + 1) * SPAN for k, a in enumerate(names)}


def instantiate(loop: Loop, env, base: Dict[str, int], arrays: Dict[str, str], elem=4, vector_bytes=32, max_iterations=20000, seed=1, page=4096, line=64) -> Tuple[List[LoopIteration], float]:
    """(iterations, real trip count): the loop's body for iteration i of at most `max_iterations`, all expressions evaluated at `env`"""
    trips = ev(loop.trips, env)
    if trips < 1: return [], 0.0
    n = int(min(trips, max_iterations)); rng = random.Random(seed); recent: Dict[str, List[int]] = {}
    acc = [b for b in loop.body if isinstance(b, Access)]; ops = [b for b in loop.body if isinstance(b, Ops)]; brs = [b for b in loop.body if isinstance(b, Branch)]
    counts: Dict[OpClass, int] = {}; chain: Dict[OpClass, int] = {}
    for o in ops:
        for k, v in o.counts.items(): counts[k] = counts.get(k, 0) + v
        for k, v in o.chain.items(): chain[k] = chain.get(k, 0) + v
    nb = sum(ev(b.count, env) for b in brs); rate = (sum(ev(b.count, env) * ev(b.rate, env) for b in brs) / nb) if nb else 0.0
    ext = {a: ev(arrays[a], env, 0.0) / elem if a in arrays else 0.0 for a in base}; pages = ev(loop.first_touch_pages, env)
    def addr(a: Access, i, j=0):
        i = i * a.count + j                                    # an unrolled body of `count` accesses covers consecutive elements: iteration i, copy j is element i * count + j
        step = vector_bytes if a.vector else elem
        span = int(ev(arrays[a.array], env, 0.0)) if a.array in arrays else 0          # a stream never leaves its array: a loop longer than the array passes over it again
        inside = lambda off: off % (span - span % step) if span >= step else off
        if a.cls is ArrayClass.STRIDED:
            if a.wrap:
                w = max(1, int(ev(a.wrap, env, 1.0))); return base[a.array] + inside((i % w) * int(ev(a.stride, env, 1.0)) * elem + (i // w) * step)
            return base[a.array] + inside(i * int(ev(a.stride, env, 1.0)) * elem)
        if a.cls is ArrayClass.INDIRECT:
            e = int(ev(a.extent, env, 0.0)) if a.extent else int(ext.get(a.array, 0)) or (1 << 20); r = recent.setdefault(a.array, [])
            idx = rng.choice(r) if r and rng.random() < ev(a.clustered, env) else rng.randrange(max(1, e)); r.append(idx); del r[:-16]; return base[a.array] + idx * elem
        if a.run and span >= 2 * a.run * elem:
            size = a.run * elem; k, off = divmod(i * step, size); r = random.Random(f'{seed} {a.array} {k}')      # the same run of the stream always lands on the same row
            return base[a.array] + r.randrange(span // size) * size + off
        return base[a.array] + inside(i * step)
    its = []; sid = {a.array: k + 1 for k, a in enumerate(acc)}; seen_pages: set = set()
    for i in range(n):
        gs = []; loads = stores = gathered = 0; new_pages = 0
        for a in acc:
            st = a.kind in (AccessKind.STORE, AccessKind.NT_STORE); sz = vector_bytes if a.vector else elem
            for _c in range(a.count):
                for _l in range(a.lanes or max(1, vector_bytes // elem)):
                    ad = addr(a, i, _c); parts = (ad % line + sz - 1) // line + 1; gs.append(GatherDescriptor(ad, [1], [0], sz, sid[a.array] + (100 if st else 0) + (200 if a.kind is AccessKind.PREFETCH else 0), st, a.kind))
                    if a.array in loop.fresh:
                        for pg in {ad // page, (ad + sz - 1) // page}:
                            if (a.array, pg) not in seen_pages: seen_pages.add((a.array, pg)); new_pages += 1
                    gathered += a.lanes != 1 and a.kind is AccessKind.LOAD; loads += parts * (a.kind is AccessKind.LOAD); stores += parts * st          # a split access takes a port slot per line (THEORY.md, 1)
        its.append(LoopIteration(gs, 0.0, max(2, int(sum(counts.values()) + loads + stores + nb + 2)), loop.dep_distance, ops=dict(counts), chain=dict(chain), gathered=gathered, loads=loads, stores=stores,
                                 branches=nb, mispredict_rate=rate, first_touch_pages=new_pages + (int(pages) if i == 0 else 0)))
    return its, trips


def footprint(loops, env, arrays: Dict[str, str], elem=4, vector_bytes=32, line=64) -> float:
    """bytes of distinct cache lines ONE call touches, from the access patterns at `env` (not the arrays' declared sizes: a call may reach a small part of a large array)"""
    touched: Dict[str, float] = {}
    for loop in loops:
        trips = ev(loop.trips, env)
        if trips < 1: continue
        for a in loop.body:
            if not isinstance(a, Access): continue
            step = vector_bytes if a.vector else elem; n = trips * a.count * max(1, a.lanes or vector_bytes // elem); span = ev(arrays.get(a.array, '0'), env)
            if a.cls is ArrayClass.INDIRECT:
                lines = max(1.0, (ev(a.extent, env) * elem if a.extent else span or (1 << 22)) / line); b = lines * -math.expm1(-n / lines) * line
            elif a.run and span >= 2 * a.run * elem:
                rows = span / (a.run * elem); b = rows * -math.expm1(-n * step / (a.run * elem) / rows) * a.run * elem
            elif a.cls is ArrayClass.STRIDED: b = n * min(line, max(step, abs(ev(a.stride, env, 1.0)) * elem))
            else: b = n * step
            touched[a.array] = max(touched.get(a.array, 0.0), min(b, span) if span else b)          # several passes over one array touch it once
    return sum(touched.values())


def leaf_loops(node):
    if isinstance(node, Loop): yield node
    elif isinstance(node, Seq):
        for c in node.children: yield from leaf_loops(c)
    elif isinstance(node, Repeat): yield from leaf_loops(node.child)


def resident_level(hp: HardwarePlatform, nbytes: float) -> Optional[int]:
    """the first cache level that keeps `nbytes` of lines from one call to the next (None: none; a set that does not fit is evicted before it comes round again)"""
    for i, l in enumerate(hp.mem.levels):
        if nbytes <= 0.9 * l.size_bytes: return i
    return None


def warm_start(hp: HardwarePlatform, its: list, level: Optional[int]) -> None:
    """the lines and translations of the timed iterations, as the previous identical call left them"""
    if level is None: return
    ls = hp.mem.l1_data.line_size; seen: Dict[int, None] = {}
    for it in its:
        for g in it.gathers:
            for ln in g.lines(ls): seen[ln] = None
    for ln in seen: hp.mem.preload(ln * ls, ls, level)


def apply_state(hp: HardwarePlatform, prog: Program, env, base: Dict[str, int], elem=4) -> None:
    """declared state -> the machine: flush, then the resident arrays, then the pollution (default: empty caches)"""
    hp.mem.flush()
    for arr, level, dirty in prog.state.resident:
        nbytes = int(ev(prog.arrays.get(arr, '0'), env))
        if nbytes > 0: hp.mem.preload(base[arr], nbytes, level, dirty)
    if prog.state.pollute > 0: hp.mem.pollute(prog.state.pollute, dirty_fraction=prog.state.pollute_dirty)


def interleave(order, sizes: List[int], cap: int) -> List[Tuple[int, int]]:
    """the loops' iterations in the order the nest runs them, at most `cap` of them: [(leaf, how many in a row)]. Inner loops too long for a few outer iterations to fit are shortened in the
    same proportion, so that the sample keeps the mix of the whole run."""
    def span(node):                                  # iterations of one execution of the node
        per, leaf, kids = node
        return (1 if leaf is not None else 0) + sum(k[0] * span(k) for k in kids)

    def period(node):                                # the largest repeating unit: the first node below the root that runs more than once
        for k in node[2]:
            if k[0] > 1.5: return span(k)
            p = period(k)
            if p: return p
        return 0
    scale = min(1.0, (cap / 4) / period(order)) if period(order) > cap / 4 else 1.0
    out: List[Tuple[int, int]] = []; owed: Dict[int, float] = {}; total = [0]

    def emit(leaf, n):
        n = min(n, cap - total[0])
        if n > 0: out.append((leaf, n)); total[0] += n

    def walk(node):
        _, leaf, kids = node
        if leaf is not None: emit(leaf, 1)
        for k in kids:
            if total[0] >= cap: return
            per, own, below = k
            if not below and own is not None:        # an innermost loop: its iterations run in a row
                owed[id(k)] = owed.get(id(k), 0.0) + per * scale
                n = int(owed[id(k)] + 1e-9)
                if n == 0 and id(k) not in owed: n = 1
                owed[id(k)] -= n; emit(own, n)
            else:
                owed[id(k)] = owed.get(id(k), 0.0) + per
                n = int(owed[id(k)] + 1e-9); owed[id(k)] -= n
                for _i in range(n):
                    if total[0] >= cap: return
                    walk(k)
    walk(order); return out


def run_nest(prog: Program, hp: HardwarePlatform, env, base, made, elem, vector_bytes, max_iterations, seed, steady) -> Tuple[float, List[Tuple[str, float, float]]]:
    """the whole nest as one stream of iterations: (cycles of the call, per-loop rows)"""
    leaves = list(leaf_loops(prog.root)); at = [0] * len(leaves); stream = []
    for n in leaves:
        if id(n) not in made: made[id(n)] = instantiate(n, env, base, prog.arrays, elem, vector_bytes, max_iterations, seed)
    for leaf, k in interleave(prog.order, [len(made[id(n)][0]) for n in leaves], max_iterations):
        its = made[id(leaves[leaf])][0]
        if not its: continue
        for _ in range(k):
            stream.append(its[at[leaf] % len(its)]); at[leaf] += 1
    if not stream: return 0.0, []
    # loops the sample did not reach are still paid for: at the sample's mean cost per iteration
    total = sum(made[id(n)][1] for n in leaves)
    c = hp.run_loop(stream, warm=steady)
    return c * total, [(n.label, c, made[id(n)][1]) for n in leaves if made[id(n)][1]]


def simulate(prog: Program, hp: HardwarePlatform, env, elem=4, vector_bytes=32, max_iterations=20000, seed=1, steady=False, warm_share=0.0) -> SimResult:
    """the program on the machine from its declared state. A Loop of `trips` iterations costs (cycles per simulated iteration) x trips; a Seq adds; a Repeat runs the child from the declared
    state once and from the state it left for the other repeats. steady=True: every Loop is replayed once before it is timed (a benchmark that calls the same loop repeatedly). warm_share: of a SAMPLED
    loop (more trips than max_iterations) the first share of the sample only warms the machine, the rest is timed (sampling.py)"""
    base = layout(prog); apply_state(hp, prog, env, base, elem); loops: List[Tuple[str, float, float]] = []; made = {}
    if prog.state.repeated:                  # only the lines that are timed are put in place, at the level where everything ONE call touches still fits
        level = resident_level(hp, footprint(leaf_loops(prog.root), env, prog.arrays, elem, vector_bytes))
        for n in leaf_loops(prog.root):
            made[id(n)] = instantiate(n, env, base, prog.arrays, elem, vector_bytes, max_iterations, seed); warm_start(hp, made[id(n)][0], level)
    def run(n) -> float:
        if isinstance(n, Loop):
            its, trips = made.get(id(n)) or instantiate(n, env, base, prog.arrays, elem, vector_bytes, max_iterations, seed)
            if not its: return 0.0
            w = int(len(its) * warm_share) if trips > len(its) else 0
            c = hp.run_loop(its[w:], warm=True, warmup=its[:w]) if w and not steady else hp.run_loop(its, warm=steady)
            loops.append((n.label, c, trips)); return c * trips
        if isinstance(n, Seq): return sum(run(c) for c in n.children)
        if isinstance(n, Repeat):
            k = int(ev(n.count, env, 1.0))
            if k < 1: return 0.0
            first = run(n.child); return first if k == 1 else first + (k - 1) * run(n.child)
        raise TypeError(n)
    if prog.order is not None: cyc, loops = run_nest(prog, hp, env, base, made, elem, vector_bytes, max_iterations, seed, steady)
    else: cyc = run(prog.root)
    return SimResult(cyc, hp.cycles_to_ns(cyc), loops)
