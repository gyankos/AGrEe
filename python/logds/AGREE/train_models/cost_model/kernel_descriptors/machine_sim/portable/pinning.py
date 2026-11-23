"""Core selection / isolation / pinning for the portable bundle = the project's mechanism (logds.AGREE.experiments.commons.bench_cores), not a second one.
  --core auto   bench_cores.rank(1): fastest PHYSICAL core by a measured spin loop, SMT siblings returned (kept idle), cpu 0 avoided when other cores exist, kernel-isolated cores preferred, one NUMA node
  --core N      that logical cpu (its SMT siblings are looked up with bench_cores.siblings_of)
  --shield      bench_cores.shield(<core + siblings>) for the duration of the run (sudo; systemd or cset backend, SHIELD_BACKEND), released at the end; jobs start with bench_cores.exec_prefix()
The probe process additionally verifies its own affinity and the cpu it ran on (LOGDS_PROBE_CPU) and aborts the run otherwise."""
import contextlib, os, sys


def _bench_cores():
    try:
        from logds.AGREE.experiments.commons import bench_cores as bc
        return bc
    except ImportError:
        pass
    d = os.path.dirname(os.path.abspath(__file__))
    while d != os.path.dirname(d):                                  # repo checkout without the package installed: look for python/ above this file
        for cand in (d, os.path.join(d, 'python')):
            if os.path.exists(os.path.join(cand, 'logds', 'AGREE', 'experiments', 'commons', 'bench_cores.py')):
                sys.path.insert(0, cand)
                from logds.AGREE.experiments.commons import bench_cores as bc
                return bc
        d = os.path.dirname(d)
    return None


class Pin:
    def __init__(self, core, siblings, prefix, bc, shielded=False, how=''):
        self.core, self.siblings, self.prefix, self.bc, self.shielded, self.how = core, siblings, prefix, bc, shielded, how


@contextlib.contextmanager
def pinned(core_arg, shield=False, measure=True):
    """yields a Pin; the shield (if asked) is released on exit"""
    bc = _bench_cores(); allowed = sorted(os.sched_getaffinity(0))
    if core_arg in (None, 'auto'):
        if bc is None: raise SystemExit('--core auto needs the logds package (bench_cores); pass --core N, or install / run from the repository')
        prim, sibs = bc.rank(1, measure=measure); core = prim[0]; how = 'bench_cores.rank (fastest physical core, cpu 0 avoided, isolated preferred)'
    else:
        core = int(core_arg); how = 'given'
        sibs = bc.siblings_of([core]) if bc else [core]
    if core not in allowed: raise SystemExit(f'cpu {core} is not in the allowed set {allowed}')
    os.environ['LOGDS_PROBE_CPU'] = str(core)                      # exec_prefix passes LOGDS_* through the sudo / systemd-run scope
    if shield:
        if bc is None: raise SystemExit('--shield needs bench_cores (run from the repository)')
        bc.shield(sibs)
    try:
        prefix = bc.exec_prefix(core, shield) if bc else ['taskset', '-c', str(core)]
        yield Pin(core, sibs, prefix, bc, shield, how)
    finally:
        if shield: bc.release()
