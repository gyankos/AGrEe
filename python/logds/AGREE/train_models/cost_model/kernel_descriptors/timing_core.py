"""ONE core-selection / pinning mechanism for every timing script of the project: logds.AGREE.experiments.commons.bench_cores (the one experiments 1a, 1b/c and 3 were pinned with).
  cpu(arg)      the logical cpu to time on: an explicit number (--core N / argument) > $LOGDS_TIMING_CPU > bench_cores.rank(1) (fastest PHYSICAL core by a measured spin loop, cpu 0 avoided when other cores
                exist, kernel-isolated cores preferred, SMT siblings kept idle).  The choice is exported in $LOGDS_TIMING_CPU, so every later call in this process and in its children uses THE SAME cpu: the
                ranking is a measurement and could pick another core when repeated.  Across separate invocations pin it once:  export LOGDS_TIMING_CPU=$(python -m logds.AGREE.experiments.commons.bench_cores select 1 | ...)
  prefix(cpu)   the job prefix bench_cores.exec_prefix(cpu, shielded): `taskset -c cpu`, inside the shield scope when $SHIELD=1 (the shield itself is started / released by bench_cores shield / release)
  pair()        two physical cores (cross-core probes)
There is no fallback: without bench_cores the scripts stop."""
import os, sys


def bench_cores():
    try:
        from logds.AGREE.experiments.commons import bench_cores as bc
        return bc
    except ImportError:
        pass
    d = os.path.dirname(os.path.abspath(__file__))
    while d != os.path.dirname(d):
        for cand in (d, os.path.join(d, 'python')):
            if os.path.exists(os.path.join(cand, 'logds', 'AGREE', 'experiments', 'commons', 'bench_cores.py')):
                sys.path.insert(0, cand)
                from logds.AGREE.experiments.commons import bench_cores as bc
                return bc
        d = os.path.dirname(d)
    raise SystemExit('timing_core: logds.AGREE.experiments.commons.bench_cores not found (run from the repository / install the package); timing without the project core selection is not allowed')


def cpu(arg=None):
    """the cpu (as a string, as taskset wants it) to time on"""
    if arg is not None and str(arg) != 'auto': return str(arg)
    env = os.environ.get('LOGDS_TIMING_CPU')
    if env: return env
    prim, _ = bench_cores().rank(1); os.environ['LOGDS_TIMING_CPU'] = str(prim[0])
    return str(prim[0])


def prefix(core=None):
    """core: a cpu, 'a,b' (cross-core probes) or None (the selected cpu)"""
    c = str(core) if core is not None and ',' in str(core) else int(cpu(core))
    return bench_cores().exec_prefix(c, os.environ.get('SHIELD') == '1')


def pair():
    prim, _ = bench_cores().rank(2); return prim
