"""Core selection / shield / pinning of the bundle = the project's single mechanism (kernel_descriptors/timing_core.py -> logds.AGREE.experiments.commons.bench_cores), nothing of its own.
  --core auto   $LOGDS_TIMING_CPU if set, else bench_cores.rank(1) (fastest PHYSICAL core by a measured spin loop, cpu 0 avoided, isolated cores preferred, SMT siblings kept idle); exported, so the
                calibration and the validation of one session use the same cpu
  --core N      that logical cpu
  --shield      bench_cores.shield(<core + siblings>) for the run (sudo), released at the end; jobs start with bench_cores.exec_prefix().  Same as the environment variable SHIELD=1 of run_table.sh
  GOVERNOR=1    (or --governor) the `performance` governor on the core and its SMT siblings for the run (sudo tee, as run_table.sh), the previous governors restored at the end, also on error / Ctrl-C
The probe process additionally verifies its own affinity and the cpu it ran on (LOGDS_PROBE_CPU) and aborts the run otherwise."""
import contextlib, os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'))
import timing_core as tc


class Pin:
    def __init__(self, core, siblings, prefix, shielded, how):
        self.core, self.siblings, self.prefix, self.shielded, self.how = core, siblings, prefix, shielded, how


@contextlib.contextmanager
def governor(cpus, on):
    saved = []
    if on:
        import subprocess
        for c in cpus:
            g = f'/sys/devices/system/cpu/cpu{c}/cpufreq/scaling_governor'
            if not os.path.exists(g): print(f'cpu{c}: no cpufreq (nothing to set)', file=sys.stderr); continue
            saved.append((g, open(g).read().strip()))
            if subprocess.run([*tc.bench_cores().sudo(), 'tee', g], input='performance', text=True, capture_output=True).returncode: print(f'cannot set the governor of cpu{c}', file=sys.stderr)
        print(f"governor: performance on {cpus} (was: {[v for _, v in saved] or 'n/a'})")
    try: yield
    finally:
        import subprocess
        for g, v in saved: subprocess.run([*tc.bench_cores().sudo(), 'tee', g], input=v, text=True, capture_output=True)


@contextlib.contextmanager
def pinned(core_arg, shield=None, gov=None):
    shield = (os.environ.get('SHIELD') == '1') if shield is None else shield
    gov = (os.environ.get('GOVERNOR') == '1') if gov is None else gov
    with _pinned(core_arg, shield) as pin, governor(pin.siblings, gov):
        pin.governor = gov; yield pin


@contextlib.contextmanager
def _pinned(core_arg, shield):
    bc = tc.bench_cores(); explicit = core_arg not in (None, 'auto')
    core = int(tc.cpu(core_arg)); sibs = bc.siblings_of([core])
    how = 'given' if explicit else ('$LOGDS_TIMING_CPU' if os.environ.get('LOGDS_TIMING_CPU') else 'bench_cores.rank')
    if bc.wait_usable([core]): raise SystemExit(f'cpu {core} cannot be used (allowed now: {sorted(c for c in bc.online_cpus() if bc.usable(c))}). A shield left over from a killed run? mise run unshield')
    os.environ['LOGDS_PROBE_CPU'] = str(core)                      # exec_prefix passes LOGDS_* through the sudo / systemd-run scope
    before = os.environ.get('SHIELD')
    if shield:
        bc.shield(sibs); os.environ['SHIELD'] = '1'
    try: yield Pin(core, sibs, tc.prefix(core), shield, how)
    finally:
        if shield:
            bc.release()                              # the caller's SHIELD stays: the next timed step isolates the core again
            if before is None: os.environ.pop('SHIELD', None)
            else: os.environ['SHIELD'] = before
