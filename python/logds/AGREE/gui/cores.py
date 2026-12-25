"""cores.py - the ONE core on which the editor times: the project's own selection and pinning (train_models/cost_model/kernel_descriptors/timing_core.py -> experiments/commons/bench_cores.py), used as run_pipeline.sh
uses it. See README.md, "Which core runs what". Standard library only.

    python cores.py show                    the core that would be used, and the cpus that stay out of its way
    python cores.py run COMMAND ...         runs a command as the editor runs a training: on that core, one thread (SHIELD=1 / GOVERNOR=1 as in the scripts)

The choice  --core N  >  $LOGDS_TIMING_CPU  >  the core this computer used last time (STATE/timing_core)  >  bench_cores: the fastest PHYSICAL core by a measured spin loop. --core auto measures again.
"""
import contextlib, hashlib, os, pathlib, platform, subprocess, sys, threading

PYTHON = str(pathlib.Path(__file__).resolve().parents[3])
if PYTHON not in sys.path: sys.path.insert(0, PYTHON)
from logds.AGREE.train_models.cost_model.kernel_descriptors import timing_core as tc
sys.path.insert(0, os.path.join(PYTHON, "logds/AGREE/train_models/cost_model/kernel_descriptors/machine_sim/portable"))
import pinning

STATE = pathlib.Path(os.environ.get("XDG_STATE_HOME") or pathlib.Path.home() / ".local/state") / "agree_editor"
ONE_THREAD = {"OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1", "MKL_DYNAMIC": "FALSE"}      # the timed kernels are single-threaded (scripts/exp3/run_table.sh)


class Busy(Exception):
    pass


def computer():                                   # kept next to the choice, as run_pipeline.sh does: another computer chooses again
    model = next((l for l in open("/proc/cpuinfo") if l.startswith("model name")), "")
    return hashlib.sha256(f"{platform.node()}\n{model}{os.cpu_count()}\n".encode()).hexdigest()[:12]


class Cores:
    def __init__(self, core=None, shield=None, governor=None, state=STATE):
        bc, kept = tc.bench_cores(), pathlib.Path(state) / "timing_core"; self.online = bc.online_cpus()
        self.shield = os.environ.get("SHIELD") == "1" if shield is None else shield; self.governor = os.environ.get("GOVERNOR") == "1" if governor is None else governor
        os.environ.pop("SHIELD", None)             # the shield is put up around every timed job, not kept while the editor waits
        remembered = kept.read_text().split() if kept.exists() else []
        if core not in (None, "auto"): self.how = "given"
        elif core is None and os.environ.get("LOGDS_TIMING_CPU"): self.how = "$LOGDS_TIMING_CPU"
        elif core is None and len(remembered) == 2 and remembered[1] == computer() and int(remembered[0]) in self.online: core, self.how = remembered[0], "chosen earlier on this computer"
        else: os.environ.pop("LOGDS_TIMING_CPU", None); self.how = "the fastest physical core, measured"
        self.core = int(tc.cpu(core))
        if self.core not in self.online: raise SystemExit(f"cpu {self.core} is not online ({self.online})")
        os.environ["LOGDS_TIMING_CPU"] = str(self.core)                        # every script started from here uses the same core
        kept.parent.mkdir(parents=True, exist_ok=True); kept.write_text(f"{self.core} {computer()}\n")
        self.siblings = bc.siblings_of([self.core]); self.rest = [c for c in self.online if c not in self.siblings]
        self.train = 1 if 1 in self.rest else self.rest[0] if self.rest else self.core; self.lock, self.doing = threading.Lock(), None

    def step_aside(self):
        """This process, and what it starts without a prefix, leaves the timing core and its SMT siblings alone. Before any thread is started."""
        if self.rest: os.sched_setaffinity(0, self.rest)

    def anywhere(self, argv): return ["taskset", "-c", ",".join(map(str, self.online)), *argv]          # undoes step_aside for a script that checks the core itself

    def describe(self):
        return {"core": self.core, "how": self.how, "siblings": [c for c in self.siblings if c != self.core], "rest": self.rest, "train": self.train, "shield": self.shield, "governor": self.governor, "doing": self.doing,
                "warning": "" if self.rest else "This computer has one physical core: the editor shares it with the runs, and times are not reliable."}

    # A command timed on the core: `with cores.timed("a training run") as t: Popen(t.command([...]), env=t.env)`
    @contextlib.contextmanager
    def timed(self, what, own=False):
        """One timed job at a time: another one raises Busy. own: the command chooses, shields and restores the core itself (the calibration scripts); it is told which core and may use every cpu."""
        if not self.lock.acquire(blocking=False): raise Busy(f"Core {self.core} is timing {self.doing}: one job at a time, so that they do not disturb each other. Wait for it, or stop it.")
        self.doing = what
        try:
            job = Job(self, own)
            if own: yield job; return
            up = False
            try:
                if self.shield: tc.bench_cores().shield(self.siblings); up = True      # sudo; its SystemExit says what is missing
                with contextlib.redirect_stdout(sys.stderr), pinning.governor(self.siblings, self.governor): yield job
            finally:
                if up: tc.bench_cores().release()
        finally: self.doing = None; self.lock.release()

    def others(self):
        """What else is running that would disturb a time (scripts/_busy.sh): reported, not refused."""
        script = pathlib.Path(PYTHON).parent / "scripts/_busy.sh"
        if not script.exists(): return []
        out = subprocess.run(["bash", "-c", 'source "$1"; timing_busy || true', "-", str(script)], capture_output=True, text=True).stdout
        return [l.strip() for l in out.splitlines() if l.strip()]


class Job:
    def __init__(self, cores, own):
        self.cores = cores; self.env = {**os.environ, **{k: os.environ.get(k, v) for k, v in ONE_THREAD.items()}, "LOGDS_TIMING_CPU": str(cores.core)}
        if own: self.env.update({"SHIELD": "1"} if cores.shield else {}, **({"GOVERNOR": "1"} if cores.governor else {}))
        self.own = own

    def command(self, argv):
        if self.own: return self.cores.anywhere(argv)
        if not self.cores.shield: return [*tc.bench_cores().exec_prefix(self.cores.core, False), *argv]
        saved = dict(os.environ); os.environ.update(self.env)                                       # exec_prefix hands the variables of this process to the shielded scope
        try: return [*tc.bench_cores().exec_prefix(self.cores.core, self.cores.shield), *argv]
        finally: os.environ.clear(); os.environ.update(saved)


def main():
    if len(sys.argv) > 2 and sys.argv[1] == "run":
        c = Cores(); print(f"core {c.core} ({c.how})", file=sys.stderr)
        with c.timed("a command") as job: sys.exit(subprocess.run(job.command(sys.argv[2:]), env=job.env).returncode)
    if sys.argv[1:] == ["show"]:
        d = Cores().describe(); print(f"timing core   {d['core']} ({d['how']})\nkept idle     {', '.join(map(str, d['siblings'])) or 'none: no SMT sibling'}\neditor        {', '.join(map(str, d['rest'])) or d['warning']}\ntraining of the decision model   {d['train']}"); return
    print(__doc__); sys.exit(2)


if __name__ == "__main__": main()
