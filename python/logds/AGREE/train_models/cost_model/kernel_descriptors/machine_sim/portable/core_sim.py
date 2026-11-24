"""The core-side / store-path / software-prefetch probes of probes.cpp replayed through the simulator built from machine_constants.json (build_machine.py): the SAME loops, expressed as
LoopIteration lists. Used by core_calibration.py (model selection on calibration data) and validate_machine.py (held-out rows). Every function returns (platform, cycles per iteration)."""
import os, random, sys
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.path.insert(0, os.path.dirname(os.path.dirname(HERE)))
import build_machine as bm
from machine_sim.hw import GatherDescriptor, LoopIteration, OpClass, AccessKind

CLS = {'add': OpClass.FP_ADD, 'div': OpClass.FP_DIV, 'sqrt': OpClass.FP_SQRT, 'shuffle': OpClass.SHUFFLE, 'valu': OpClass.VEC_ALU, 'masked': OpClass.MASKED, 'idiv': OpClass.INT_DIV, 'bit': OpClass.BIT, 'exp': OpClass.TRANSCENDENTAL}


def _g(addr, kind=None, n=1, stride=64, size=64, stream=0): return GatherDescriptor(addr, [n], [stride], size, stream, kind in (AccessKind.STORE, AccessKind.NT_STORE), kind)


def sim_ops(path, ov, cls, tp, n=4000):
    """probe `op` / `iop`: one operation of class `cls` per iteration, 8 independent chains (tp) or one dependent chain"""
    hp, P, _ = bm.platform_from_constants(path, **ov); c = CLS[cls]
    it = LoopIteration([], 0.0, 1, 0, ops={c: 1}, chain={} if tp else {c: 1})
    return hp, hp.run_loop([it] * n, warm=False)


def sim_ports(path, ov, store, n=4000):
    hp, P, _ = bm.platform_from_constants(path, **ov)
    it = LoopIteration([], 0.0, 16, 0, loads=0 if store else 16, stores=16 if store else 0)
    return hp, hp.run_loop([it] * n, warm=False) / 16


def sim_branch(path, ov, sorted_, n=20000):
    """probe `branch`: one data-dependent branch per element; random bits mispredict half the time, sorted bits never"""
    hp, P, _ = bm.platform_from_constants(path, **ov)
    it = LoopIteration([_g(0)], 0.0, 5, 0, loads=1, branches=1.0, mispredict_rate=0.0 if sorted_ else 0.5)
    return hp, hp.run_loop([it] * n, warm=True)


def sim_stream(path, ov, kind, lines=65536, passes=2):
    """probe `stream`: sequential lines, kind 0 read / 1 store / 2 non-temporal store / 3 read-modify-write. The caches are shrunk (the stream only has to exceed the last level) so the replay stays small."""
    hp, P, _ = bm.platform_from_constants(path, thp_enabled=True, **{'l2_size_bytes': 256 * 1024, 'llc_size_bytes': 1024 * 1024, **ov})
    k = [None, AccessKind.STORE, AccessKind.NT_STORE, None][kind]
    its = []
    for i in range(lines):
        gs = [_g(i * 64, k, stream=1)] if kind != 3 else [_g(i * 64, None, stream=1), _g(i * 64, AccessKind.STORE, stream=2)]
        its.append(LoopIteration(gs, 0.0, 3 if kind != 3 else 5, 0, loads=1 if kind in (0, 3) else 0, stores=1 if kind else 0))
    return hp, hp.run_loop(its, warm=False) if passes <= 1 else hp.run_loop(its, warm=True, warmup=its)


def sim_sbuf(path, ov, n, span, rng, iters=6000):
    """probe `sbuf`: one store to a random cold line + n stores to L1-resident lines per iteration"""
    hp, P, _ = bm.platform_from_constants(path, thp_enabled=True, **ov); lines = span // 64
    mk = lambda m: [LoopIteration([_g(rng.randrange(lines) * 64, AccessKind.STORE, stream=1), _g((i & 7) * 64, AccessKind.STORE, stream=2)], 0.0, n + 3, 0, stores=n + 1) for i in range(m)]
    return hp, hp.run_loop(mk(iters), warm=True, warmup=mk(iters))


def sim_swpf(path, ov, dist, nops, span, rng, iters=6000):
    """probe `swpf`: one random load + nops NOPs per iteration; with dist > 0 the address of iteration i + dist is prefetched"""
    hp, P, _ = bm.platform_from_constants(path, thp_enabled=True, **ov); lines = span // 64
    def mk(m):
        ad = [rng.randrange(lines) * 64 for _ in range(m + max(dist, 0))]
        return [LoopIteration([_g(ad[i], stream=1)] + ([_g(ad[i + dist], AccessKind.PREFETCH, stream=2)] if dist else []), 0.0, nops + 3, 0, loads=1) for i in range(m)]
    return hp, hp.run_loop(mk(iters), warm=True, warmup=mk(iters))


def sim_fault(path, ov, pages=2000):
    """probe `fault`: first touch of fresh pages, one minor fault each"""
    hp, P, _ = bm.platform_from_constants(path, **ov)
    return hp, hp.run_loop([LoopIteration([_g(i * 4096)], 0.0, 3, 0, first_touch_pages=1) for i in range(pages)], warm=False)
