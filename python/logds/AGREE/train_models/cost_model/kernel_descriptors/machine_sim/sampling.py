"""How many iterations of a loop are simulated. A call of millions of iterations is sampled; the sample is raised until the prediction stops moving.

The sample is a WARMED WINDOW: of the first n iterations, the first half only touches the caches, TLBs and page-walk cache (what the repeated call of the measurement has in place), the second
half is timed. Timing the first n iterations from a cold start instead charges every first touch of data that the real, repeated call already holds. When n reaches the loop's trip count,
every iteration is timed (exact: nothing is sampled).

Limits (arguments, else environment): SIM_MAX_ITERS (cap, 'auto'), SIM_TOL (relative change accepted as stable, 0.03), SIM_SECONDS (time per case, 120), and MEMORY: the iterations are held
while they are replayed, so the cap is what the campaign's memory budget (LOGDS_MEM_BYTES, else 60% of MemAvailable) holds, shared by the processes that predict at once."""
import os, time
from dataclasses import dataclass
from .probecalls import Access, ev, leaf_loops, simulate

START = 4000
BYTES_PER_ACCESS, BYTES_PER_ITERATION = 900, 600      # measured: about 4 KB per iteration of 4.7 accesses (CPython 3.12)


def memory_budget() -> int:
    env = os.environ.get('LOGDS_MEM_BYTES')
    if env: return int(env)
    try:
        for line in open('/proc/meminfo'):
            if line.startswith('MemAvailable:'): return int(line.split()[1]) * 1024 * 6 // 10
    except OSError: pass
    return 4 << 30


@dataclass(frozen=True)
class Limits:
    max_iters: int = 0          # 0: as many as memory and time allow
    tol: float = 0.03
    seconds: float = 120.0
    jobs: int = 1               # processes predicting at once: they share the memory budget

    @staticmethod
    def of(max_iters=None, tol=None, seconds=None, jobs=1) -> 'Limits':
        m = str(max_iters if max_iters is not None else os.environ.get('SIM_MAX_ITERS') or os.environ.get('PAIR_MAX_ITERS') or 'auto')
        return Limits(0 if m == 'auto' else int(m), float(tol if tol is not None else os.environ.get('SIM_TOL', 0.03)),
                      float(seconds if seconds is not None else os.environ.get('SIM_SECONDS', 120)), max(1, jobs))


def memory_cap(prog, env, vector_bytes, elem, budget) -> int:
    """the most iterations of ONE loop that fit (the loops are held together)"""
    per = 0
    for l in leaf_loops(prog.root):
        per += BYTES_PER_ITERATION + BYTES_PER_ACCESS * sum(a.count * (a.lanes or max(1, vector_bytes // elem)) for a in l.body if isinstance(a, Access))
    return max(START, int(budget / per)) if per else START


def stable(prog, platform, env, elem=4, vector_bytes=32, seed=1, limits: Limits = None):
    """platform() -> a fresh HardwarePlatform. -> (SimResult, info): info = {iterations, converged, exact, change, stopped}. `converged` False: the prediction still moved when a limit was
    reached, so it says nothing about the machine model."""
    limits = limits or Limits.of()
    trips = max([ev(l.trips, env) for l in leaf_loops(prog.root)] or [0])
    cap = memory_cap(prog, env, vector_bytes, elem, memory_budget() / limits.jobs); why = 'memory'
    if limits.max_iters and limits.max_iters < cap: cap, why = limits.max_iters, 'SIM_MAX_ITERS'
    n = min(START, cap); last = None; change = None; t0 = time.time()
    while True:
        t = time.time()
        r = simulate(prog, platform(), env, elem, vector_bytes, n, seed, steady=False, warm_share=0.5)
        exact = n >= trips
        if last is not None: change = abs(r.ns - last) / max(r.ns, 1e-9)
        info = dict(iterations=int(min(n, trips)), converged=bool(exact or (change is not None and change <= limits.tol)), exact=bool(exact), change=change, stopped='')
        if info['converged']: return r, info
        if 2 * n > cap: info['stopped'] = why; return r, info
        if time.time() - t0 + 2.2 * (time.time() - t) > limits.seconds: info['stopped'] = 'time'; return r, info      # the next one would not fit
        last = r.ns; n *= 2
