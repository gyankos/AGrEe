"""Core selection / shield / pinning of the bundle = the project's single mechanism (kernel_descriptors/timing_core.py -> logds.AGREE.experiments.commons.bench_cores), nothing of its own.
  --core auto   $LOGDS_TIMING_CPU if set, else bench_cores.rank(1) (fastest PHYSICAL core by a measured spin loop, cpu 0 avoided, isolated cores preferred, SMT siblings kept idle); exported, so the
                calibration and the validation of one session use the same cpu
  --core N      that logical cpu
  --shield      bench_cores.shield(<core + siblings>) for the run (sudo), released at the end; jobs start with bench_cores.exec_prefix() (SHIELD=1 for timing_core)
The probe process additionally verifies its own affinity and the cpu it ran on (LOGDS_PROBE_CPU) and aborts the run otherwise."""
import contextlib, os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'))
import timing_core as tc


class Pin:
    def __init__(self, core, siblings, prefix, shielded, how):
        self.core, self.siblings, self.prefix, self.shielded, self.how = core, siblings, prefix, shielded, how


@contextlib.contextmanager
def pinned(core_arg, shield=False, measure=True):
    bc = tc.bench_cores(); explicit = core_arg not in (None, 'auto')
    core = int(tc.cpu(core_arg)); sibs = bc.siblings_of([core])
    how = 'given' if explicit else ('$LOGDS_TIMING_CPU' if os.environ.get('LOGDS_TIMING_CPU') else 'bench_cores.rank')
    if core not in os.sched_getaffinity(0): raise SystemExit(f'cpu {core} is not in the allowed set {sorted(os.sched_getaffinity(0))}')
    os.environ['LOGDS_PROBE_CPU'] = str(core)                      # exec_prefix passes LOGDS_* through the sudo / systemd-run scope
    if shield:
        bc.shield(sibs); os.environ['SHIELD'] = '1'
    try: yield Pin(core, sibs, tc.prefix(core), shield, how)
    finally:
        if shield: bc.release(); os.environ.pop('SHIELD', None)
