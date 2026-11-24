"""Lowering of an extractor descriptor (extract.py: loops, array access classes, per-iteration operation counts, trip expressions) to simulator workloads (`LoopIteration` lists of hw.py).
The hardware is not involved: the lowering only says WHAT the loop does (addresses, operation classes, branches, stores, prefetches); how long it takes is the platform's parameters.
 access class   -> address stream:   unit / append / range / unknown: consecutive elements (vector width when the loop issues vector loads);  strided: coefficient x element size;
                                     indirect: a random element of the array's extent (`Workload.index_extent`, uniform unless `clustered` > 0: that fraction of draws repeats a recent index)
 classes        -> operations:       arith -> FMA, div -> FP_DIV, sqrt -> FP_SQRT, reduce -> SHUFFLE (horizontal), load / store -> load / store ports, gather / scatter -> one access per lane
 census traits  -> branches:         a function with MERGE_TWO_POINTER / BINARY_SEARCH / BITMAP_SCAN has one data-dependent branch per iteration (rate `Workload.branch_rates[trait]`, default 0.5),
                                     other LOOP_BRANCH functions have one branch whose misprediction rate is `Workload.branch_rates['LOOP_BRANCH']` (default 0.05)
 Nothing the loop does is guessed silently: `Lowered.assumptions` lists every workload choice and `Lowered.unmodelled` every census trait present that this lowering cannot express (sort, hash,
 opaque library calls: those need a trace generator or a measured cost)."""
import os, random, sys
from dataclasses import dataclass, field
from typing import Dict, List, Optional
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.dirname(HERE))
from features import evaluate
from machine_sim.hw import AccessKind, GatherDescriptor, LoopIteration, OpClass

DATA_DEPENDENT_BRANCH = ('MERGE_TWO_POINTER', 'BINARY_SEARCH', 'BITMAP_SCAN')
UNMODELLED = ('SORT', 'HASH_CONTAINER_OP', 'OPAQUE_LIB', 'DYN_GROW', 'CHASE_DEPENDENT')       # traits whose cost is not an access stream of the loop itself


@dataclass
class Workload:
    env: Dict[str, float]                                  # canonical sizes / parameter values of the function (trip expressions, strides)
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


def _eval(expr, env, default=None):
    try: return evaluate(expr, env)
    except Exception: return default


def lower_loop(loop: dict, traits: Optional[List[str]], w: Workload) -> Optional[Lowered]:
    """one leaf loop -> iterations (None when its trip count cannot be evaluated)"""
    n = _eval(loop.get('trips') or loop.get('trips_exact') or '0', w.env)
    if not n or n < 1: return None
    n = int(min(n, w.max_iterations)); rng = random.Random(w.seed); ass: List[str] = []; ops_pi = loop.get('classes') or {}; ao = loop.get('array_ops') or {}; acc = loop.get('access') or {}
    arrays = sorted(set(ao) | set(acc)); span = 1 << 30; base = {a: (k + 1) * span for k, a in enumerate(arrays)}; recent: Dict[str, List[int]] = {}
    vb = w.vector_bytes; eb = w.elem_bytes
    def addr(arr, i, vec):
        cls = (acc.get(arr) or {}).get('cls', 'unit'); step = vb if vec else eb
        if cls == 'strided':
            c = _eval((acc[arr] or {}).get('coef', '1'), w.env)
            if c is None: ass.append(f'{arr}: stride coefficient {acc[arr].get("coef")} unknown, taken as unit'); c = 1
            return base[arr] + i * int(c) * eb
        if cls == 'indirect':
            ext = w.index_extent.get(arr, w.default_extent); r = recent.setdefault(arr, [])
            idx = rng.choice(r) if r and rng.random() < w.clustered else rng.randrange(ext)
            r.append(idx); del r[:-16]; return base[arr] + idx * eb
        if cls in ('range', 'unknown'): ass.append(f'{arr}: access class {cls} taken as unit stride')
        return base[arr] + i * step
    fn_traits = set(traits or ()); br = 0.0; rate = 0.0
    dd = [t for t in DATA_DEPENDENT_BRANCH if t in fn_traits]
    if dd: br = 1.0; rate = w.branch_rates.get(dd[0], 0.5); ass.append(f'one data-dependent branch per iteration ({dd[0]}), misprediction rate {rate}')
    elif 'LOOP_BRANCH' in fn_traits: br = 1.0; rate = w.branch_rates.get('LOOP_BRANCH', 0.05); ass.append(f'one branch per iteration (LOOP_BRANCH), misprediction rate {rate}')
    ops = {}
    for k, cls in (('arith', OpClass.FMA), ('div', OpClass.FP_DIV), ('sqrt', OpClass.FP_SQRT), ('reduce', OpClass.SHUFFLE)):
        if ops_pi.get(k): ops[cls] = int(ops_pi[k])
    k_acc = int(loop.get('chains') or 0); chain = {OpClass.FMA: max(1, round(ops[OpClass.FMA] / k_acc))} if k_acc and OpClass.FMA in ops else {}          # k independent loop-carried accumulators: each carries arith / k operations
    its = []
    for i in range(n):
        gs = []; loads = stores = 0; stream = 0
        for arr in arrays:
            o = ao.get(arr, {}); vec_l, vec_s, vg = o.get('vload', 0), o.get('vstore', 0), o.get('vgather', 0); sl, ss = o.get('sload', 0), o.get('sstore', 0)
            stream += 1
            for _ in range(vec_l + sl):
                gs.append(GatherDescriptor(addr(arr, i, vec_l > 0), [1], [0], vb if vec_l else eb, stream)); loads += 1
            for _ in range(vec_s + ss):
                gs.append(GatherDescriptor(addr(arr, i, vec_s > 0), [1], [0], vb if vec_s else eb, stream + 100, True, AccessKind.STORE)); stores += 1
            for _ in range(vg):
                lanes = max(1, vb // eb)
                for _l in range(lanes): gs.append(GatherDescriptor(addr(arr, i, False), [1], [0], eb, stream + 200)); loads += 1
        its.append(LoopIteration(gs, 0.0, max(2, sum(ops.values()) + loads + stores + 2), 0, ops=dict(ops), chain=dict(chain), loads=loads, stores=stores, branches=br, mispredict_rate=rate))
    un = sorted(t for t in UNMODELLED if t in fn_traits)
    if not k_acc and ops_pi.get('arith'): ass.append('no loop-carried accumulator chain recorded: arithmetic is throughput-bound')
    warm = its[: max(1, n // 2)] if n > 64 else its
    return Lowered(its, warm, ass, un)


def leaf_loops(desc: dict) -> List[dict]: return [l for l in desc.get('loops', []) if l.get('leaf')]


def lower_function(desc: dict, traits: Optional[List[str]], w: Workload) -> Optional[Lowered]:
    """the leaf loop with the most trips (the one that dominates the time); None when no leaf loop can be evaluated"""
    best = None
    for l in leaf_loops(desc) or desc.get('loops', []):
        t = _eval(l.get('trips') or '0', w.env)
        if t and (best is None or t > best[0]): best = (t, l)
    return lower_loop(best[1], traits, w) if best else None
