"""The for-loop kernels of the `arrays` probe (probes.cpp) as probe-call programs: sum, dot, axpy, column sum, scale into a (fresh) output. The program is the SAME for every size; the data
inputs are `n` (elements; for the column sum n = m, the side of the matrix) and `L` (floats per vector). The declared start state is what the previous identical call left in the caches:
the arrays resident at the smallest level that holds them, empty when they exceed the last level. Used by validate_machine.py (rows), pricer checks and the regression test."""
import os, sys
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.path.insert(0, os.path.dirname(os.path.dirname(HERE)))
import build_machine as bm
from machine_sim.hw import AccessKind, OpClass
from machine_sim.probecalls import Access, ArrayClass, Loop, Ops, Program, State, simulate

KERNELS = {0: 'sum', 1: 'dot', 2: 'axpy', 3: 'column sum', 4: 'scale'}


def program(kernel: int, fresh: bool = False, state: State = State()) -> Program:
    U = ArrayClass.UNIT
    if kernel == 0: return Program(Loop('(n)/(4*L)', [Access('x', U, count=4), Ops({OpClass.FP_ADD: 4}, {OpClass.FP_ADD: 1})], label='sum'), {'x': '(n)*4'}, state)
    if kernel == 1: return Program(Loop('(n)/(4*L)', [Access('x', U, count=4), Access('y', U, count=4), Ops({OpClass.FMA: 4}, {OpClass.FMA: 1})], label='dot'), {'x': '(n)*4', 'y': '(n)*4'}, state)
    if kernel == 2: return Program(Loop('(n)/(4*L)', [Access('x', U, count=4), Access('y', U, count=4), Access('y', U, AccessKind.STORE, count=4), Ops({OpClass.FMA: 4})], label='axpy'), {'x': '(n)*4', 'y': '(n)*4'}, state)
    if kernel == 3: return Program(Loop('(n)*((n)/L)', [Access('x', ArrayClass.STRIDED, stride='n', wrap='n'), Ops({OpClass.FP_ADD: 1}, {OpClass.FP_ADD: 1})], label='column sum'), {'x': '(n)*(n)*4'}, state)
    return Program(Loop('(n)/(4*L)', [Access('x', U, count=4), Access('out', U, AccessKind.STORE, count=4), Ops({OpClass.FMA: 4})], fresh=('out',) if fresh else (), label='scale'), {'x': '(n)*4', 'out': '(n)*4'}, state)


def elements(kernel: int, n: int) -> int: return n * n if kernel == 3 else n


def declared_state(kernel: int, n: int, C: dict) -> State:
    """what the previous identical call left: every array the kernel touches resident at the smallest level holding the whole working set (L1 / L2 / LLC; the written array dirty), nothing when it exceeds the last level"""
    arrs = {0: ('x',), 1: ('x', 'y'), 2: ('x', 'y'), 3: ('x',), 4: ('x', 'out')}[kernel]; dirty = {2: 'y', 4: 'out'}.get(kernel)
    ws = (n * n if kernel == 3 else n) * 4 * len(arrs)
    for lvl, key in enumerate(('l1_size_bytes', 'l2_size_bytes', 'llc_size_bytes')):
        size = max(C.get(key, 0), C.get('llc_effective_bytes', 0)) if lvl == 2 else C.get(key, 0)
        if ws <= 0.9 * size: return State(resident=tuple((a, lvl, a == dirty) for a in arrs))
    return State(pollute=1.0, pollute_dirty=0.5 if dirty else 0.0)           # larger than the last level: the previous call left it full of its own lines, the written array's (half of them) dirty


def sim_arrays(path, ov, kernel, n, fresh, cap):
    """(platform, cycles per ELEMENT) of the kernel over n elements (column sum: an n x n matrix)"""
    import json
    hp, P, _ = bm.platform_from_constants(path, **ov); C = {k: v['value'] for k, v in json.load(open(path))['constants'].items()}; vb = int(C.get('vector_bytes', 32))
    prog = program(kernel, fresh, declared_state(kernel, n, C)); r = simulate(prog, hp, dict(n=n, L=vb // 4), 4, vb, cap, 1, steady=False)          # the declared state is what the previous call left
    return hp, r.cycles / elements(kernel, n)


class _Ns:
    """a 'platform' whose cycles are already nanoseconds (the pricer's result in the validation rows)"""
    @staticmethod
    def cycles_to_ns(x): return x


def price_arrays(path, kernel, n, fresh):
    """(object with cycles_to_ns, ns per element) from the pricer: the measured tables only, no simulation"""
    import json
    sys.path.insert(0, os.path.dirname(HERE)); from machine_sim.pricer import Pricer
    K = json.load(open(path)); C = {k: v['value'] for k, v in K['constants'].items()}; vb = int(C.get('vector_bytes', 32))
    prog = program(kernel, fresh, declared_state(kernel, n, C)); r = Pricer(K).price(prog, dict(n=n, L=vb // 4), steady=False)
    return _Ns, r.ns / elements(kernel, n)


def sizes(kernel, C, which):
    """element counts of the validation rows: working sets of 1/4 L1, 1/2 L2, 1/2 LLC (at least 2 x L2: the span the `bw` probe calibrates the level at) and 4 x LLC (column sum: the side m of a matrix, never a power of two)"""
    vb = int(C.get('vector_bytes', 32)); q = vb // 4 * 4; out = []
    LLC = max(C['llc_size_bytes'], C.get('llc_effective_bytes', 0))
    for w in which:
        b = {'l1': 0.25 * C['l1_size_bytes'], 'l2': 0.5 * C['l2_size_bytes'], 'llc': max(0.5 * LLC, 2 * C['l2_size_bytes']), 'dram': 4 * LLC}[w]
        if kernel == 3:
            m = max(16, int(round((b / 4) ** 0.5 / 16)) * 16); m += 16 if m & (m - 1) == 0 else 0; out.append(m)
        else: out.append(max(q, int(b / 4 / (2 if kernel in (1, 2, 4) else 1)) // (4 * (vb // 4)) * (4 * (vb // 4))))
    return out
