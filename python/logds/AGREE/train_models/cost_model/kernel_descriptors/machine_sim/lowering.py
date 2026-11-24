"""The tree-sitter walker as a compiler for the hardware: an extractor descriptor (extract.py: loops, array access classes, per-iteration operation counts, trip expressions) is compiled to a
PROBE-CALL PROGRAM (probecalls.py), not to instructions. Every number that the data decides stays a symbol of the data inputs; the program is instantiated and priced later.
 access class   -> Access:    unit / append / range / unknown: UNIT (or APPEND);  strided: STRIDED with the descriptor's coefficient expression;  indirect: INDIRECT over the extent symbol `ext_<array>`
                              (index locality: `clustered_<array>`)
 classes        -> Ops:       arith -> FMA, div -> FP_DIV, sqrt -> FP_SQRT, reduce -> SHUFFLE; k loop-carried accumulators -> a chain of arith / k operations
 census traits  -> Branch:    MERGE_TWO_POINTER / BINARY_SEARCH / BITMAP_SCAN: one data-dependent branch per iteration, rate symbol `rate_<TRAIT>`; other LOOP_BRANCH: `rate_LOOP_BRANCH`
 `Program.assumptions` lists every choice made for the workload and `Program.unmodelled` every census trait the program cannot express (sort, hash, opaque library calls, growth by copying).
`Workload` supplies values for the data-input symbols (defaults for the ones a caller leaves open); `lower_function` is the compact path used by the checks: program -> iterations."""
import os, sys
from dataclasses import dataclass, field
from typing import Dict, List, Optional
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.dirname(HERE))
from features import evaluate
from machine_sim.hw import AccessKind, LoopIteration, OpClass
from machine_sim.probecalls import Access, ArrayClass, Branch, Loop, Ops, Program, Seq, base_layout_for, instantiate, ev

DATA_DEPENDENT_BRANCH = ('MERGE_TWO_POINTER', 'BINARY_SEARCH', 'BITMAP_SCAN')
UNMODELLED = ('SORT', 'HASH_CONTAINER_OP', 'OPAQUE_LIB', 'DYN_GROW', 'CHASE_DEPENDENT')       # traits whose cost is not an access stream of the loop itself


@dataclass
class Workload:
    env: Dict[str, float]                                  # values of the data inputs (trip expressions, strides)
    index_extent: Dict[str, int] = field(default_factory=dict)      # elements of an indirectly addressed array (default `default_extent`)
    default_extent: int = 1 << 20
    elem_bytes: int = 4
    vector_bytes: int = 32
    clustered: float = 0.0
    branch_rates: Dict[str, float] = field(default_factory=dict)
    max_iterations: int = 20000
    seed: int = 1


@dataclass
class Lowered:
    iterations: List[LoopIteration]
    warmup: List[LoopIteration]
    assumptions: List[str]
    unmodelled: List[str]
    program: Optional[Program] = None


def _leaf_loops(desc: dict) -> List[dict]: return [l for l in desc.get('loops', []) if l.get('leaf')]


def loop_to_probe_loop(loop: dict, traits, ass: List[str]) -> Loop:
    trips = loop.get('trips') or loop.get('trips_exact') or '0'; acc = loop.get('access') or {}; ao = loop.get('array_ops') or {}; ops_pi = loop.get('classes') or {}
    body = []
    for arr in sorted(set(ao) | set(acc)):
        c = (acc.get(arr) or {}).get('cls', 'unit'); o = ao.get(arr, {}); cls = {'strided': ArrayClass.STRIDED, 'indirect': ArrayClass.INDIRECT, 'append': ArrayClass.APPEND}.get(c, ArrayClass.UNIT)
        if c in ('range', 'unknown'): ass.append(f'{arr}: access class {c} taken as unit stride')
        extra = dict(stride=str(acc[arr].get('coef', '1')) if cls is ArrayClass.STRIDED else '1', extent=f'ext_{arr}' if cls is ArrayClass.INDIRECT else None, clustered=f'clustered_{arr}' if cls is ArrayClass.INDIRECT else '0')
        for key, kind, vec in (('vload', AccessKind.LOAD, True), ('sload', AccessKind.LOAD, False), ('vstore', AccessKind.STORE, True), ('sstore', AccessKind.STORE, False)):
            if o.get(key): body.append(Access(arr, cls, kind, vec, int(o[key]), **extra))
        if o.get('vgather'): body.append(Access(arr, cls, AccessKind.LOAD, False, int(o['vgather']), lanes=0, **extra))        # lanes filled by the instantiator's vector width below
    ops = {}
    for k, cl in (('arith', OpClass.FMA), ('div', OpClass.FP_DIV), ('sqrt', OpClass.FP_SQRT), ('reduce', OpClass.SHUFFLE)):
        if ops_pi.get(k): ops[cl] = int(ops_pi[k])
    k_acc = int(loop.get('chains') or 0); chain = {OpClass.FMA: max(1, round(ops[OpClass.FMA] / k_acc))} if k_acc and OpClass.FMA in ops else {}          # k independent accumulators: each carries arith / k operations
    if not k_acc and ops_pi.get('arith'): ass.append('no loop-carried accumulator chain recorded: arithmetic is throughput-bound')
    if ops or chain: body.append(Ops(ops, chain))
    tr = set(traits or ()); dd = [t for t in DATA_DEPENDENT_BRANCH if t in tr]
    if dd: body.append(Branch('1', f'rate_{dd[0]}')); ass.append(f'one data-dependent branch per iteration ({dd[0]}): misprediction rate is the data input rate_{dd[0]} (default 0.5)')
    elif 'LOOP_BRANCH' in tr: body.append(Branch('1', 'rate_LOOP_BRANCH')); ass.append('one branch per iteration (LOOP_BRANCH): misprediction rate is the data input rate_LOOP_BRANCH (default 0.05)')
    return Loop(trips, body, label=f"loop {loop.get('id', '')}")


def to_program(desc: dict, traits=None) -> Optional[Program]:
    """the hottest leaf loop of the function (largest trip count at unit sizes is unknown symbolically: all leaf loops are emitted as a Seq, the caller instantiates with its env)"""
    ass: List[str] = []; loops = _leaf_loops(desc) or desc.get('loops', [])
    if not loops: return None
    nodes = [loop_to_probe_loop(l, traits, ass) for l in loops]
    return Program(nodes[0] if len(nodes) == 1 else Seq(nodes), assumptions=ass, unmodelled=sorted(t for t in UNMODELLED if t in set(traits or ())))


def _env(w: Workload, prog: Program) -> Dict[str, float]:
    e = dict(w.env)
    for t in DATA_DEPENDENT_BRANCH: e.setdefault(f'rate_{t}', w.branch_rates.get(t, 0.5))
    e.setdefault('rate_LOOP_BRANCH', w.branch_rates.get('LOOP_BRANCH', 0.05))
    def walk(n):
        if isinstance(n, Loop):
            for b in n.body:
                if isinstance(b, Access):
                    e.setdefault(f'ext_{b.array}', w.index_extent.get(b.array, w.default_extent)); e.setdefault(f'clustered_{b.array}', w.clustered)
        elif isinstance(n, Seq):
            for c in n.children: walk(c)
    walk(prog.root); return e


def lower_function(desc: dict, traits, w: Workload) -> Optional[Lowered]:
    """compact path: the leaf loop with the most trips at the workload's sizes -> iterations"""
    prog = to_program(desc, traits)
    if prog is None: return None
    env = _env(w, prog); leaves = prog.root.children if isinstance(prog.root, Seq) else [prog.root]
    best = max(leaves, key=lambda l: ev(l.trips, env)); 
    if ev(best.trips, env) < 1: return None
    for b in best.body:                                                       # vector gathers: one element access per lane
        if isinstance(b, Access) and b.lanes == 0: b.lanes = max(1, w.vector_bytes // w.elem_bytes)
    base = base_layout_for(best)
    its, _ = instantiate(best, env, base, prog.arrays, w.elem_bytes, w.vector_bytes, w.max_iterations, w.seed)
    return Lowered(its, its[: max(1, len(its) // 2)] if len(its) > 64 else its, prog.assumptions, prog.unmodelled, prog)
