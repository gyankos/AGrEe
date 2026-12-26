"""training.py - trains the route decision model from the editor: starts train_models/agree_pipeline.py (the project's checkpointed pipeline) and keeps what it reports, so that the page can follow it, be closed and come back.

A training has a folder of its own under STATE/decision, named after what it is made of (the table, or the size of the measurement, and the core): starting the same one again continues it, finished steps are kept.
While it runs it holds the timing core (cores.py), its measurements run there, and its fits on another core - never both at once, as in scripts/run_pipeline.sh."""
import hashlib, json, os, pathlib, signal, subprocess, threading

from cores import PYTHON, STATE

# how much is measured: the arguments of agree_pipeline.py
SIZES = {"small": ["--n-exp", "60", "--n-rand", "60", "--cap-cells", "60000", "--reps", "2", "--bind", "native", "--stream", "0"],
         "medium": ["--n-exp", "200", "--n-rand", "150", "--cap-cells", "4000000", "--reps", "3", "--bind", "native", "--stream", "0"],
         "full": ["--n-exp", "-1", "--n-rand", "300", "--reps", "5"]}


class Training:
    def __init__(self, cores, build, python):
        self.cores, self.build, self.python, self.p, self.folder, self.lock, self.state = cores, build, python, None, None, threading.Lock(), "idle"

    def start(self, request):
        table, size, seed = request.get("table") or "", request.get("size") or "small", int(request.get("seed") or 7)
        if size not in SIZES: raise ValueError(f"unknown size '{size}'")
        if table:
            table = str(pathlib.Path(table).expanduser().resolve())
            with open(table) as f: head = f.readline().rstrip("\n").split(",")
            missing = [c for c in ("case", "route", "want", "ms", "status") if c not in head]
            if missing: raise ValueError(f"{pathlib.Path(table).name} is not a route table (a CSV written by tune_routes): no column {', '.join(missing)}")
        missing = subprocess.run([self.python, "-c", "import importlib.util as u; print(*[m for m in ('numpy', 'pandas', 'sklearn', 'torch', 'yaml') if u.find_spec(m) is None])"], capture_output=True, text=True)
        if missing.returncode or missing.stdout.strip(): raise ValueError(f"{self.python} has no {', '.join(missing.stdout.split()) or 'usable interpreter'}: start the editor with --python PYTHON that has them")
        for b in ("tune_routes", *(["fit_gate"] if request.get("gate") else [])):
            if not os.access(os.path.join(self.build, b), os.X_OK): raise ValueError(f"no {b} in {self.build}: cmake --build {self.build} --target {b}")
        with self.lock:
            if self.state == "running": raise ValueError("a training is already running")
            hold = self.cores.timed("the training of the decision model"); job = hold.__enter__()              # raises Busy
            try:
                name = (f"table-{pathlib.Path(table).stem}-{hashlib.sha256(table.encode()).hexdigest()[:6]}" if table else f"{size}-core{self.cores.core}" + ("-refined" if request.get("machine") else "")) + f"-seed{seed}"
                self.folder = STATE / "decision" / name; self.folder.mkdir(parents=True, exist_ok=True); self.events = self.folder / "events.jsonl"; self.events.write_text("")
                stages = "h,d" if table else "a,c,h,d"; more = ["--table", table] if table else ["--table-only", *SIZES[size], *(["--machine", request["machine"]] if request.get("machine") else [])]
                mkl = os.environ.get("LOGDS_MKL_ROOT") or os.path.dirname(os.path.dirname(self.python))
                command = [self.python, "-m", "logds.AGREE.train_models.agree_pipeline", "--work", str(self.folder), "--stages", stages, "--build-dir", self.build, "--python", self.python, "--mkl-root", mkl, "--seed", str(seed),
                           "--time-core", str(self.cores.core), "--train-core", str(self.cores.train), "--events", str(self.events), *more, *([] if request.get("gate") else ["--no-gate"])]
                env = {**job.env, "PYTHONPATH": PYTHON + os.pathsep + os.environ.get("PYTHONPATH", ""), "PYTHONUNBUFFERED": "1", **({"SHIELD": "1"} if self.cores.shield else {})}
                env.pop("LOGDS_MACHINE", None)              # the pipeline measures this computer's constants into its own folder
                self.log = open(self.folder / "log.txt", "w")
                self.p = subprocess.Popen(self.cores.anywhere(command), env=env, stdout=self.log, stderr=subprocess.STDOUT, start_new_session=True)
            except BaseException as e:
                hold.__exit__(type(e), e, e.__traceback__); raise
            self.state = "running"; threading.Thread(target=self.wait, args=(hold,), daemon=True).start()

    def wait(self, hold):
        code = self.p.wait(); self.log.close(); hold.__exit__(None, None, None)
        self.state = "done" if code == 0 else "stopped" if code < 0 else "failed"

    def stop(self):
        if self.state == "running":
            try: os.killpg(self.p.pid, signal.SIGTERM)
            except ProcessLookupError: pass
            self.p.wait()

    def since(self, n):
        lines = self.events.read_text().splitlines() if self.folder else []; out = {"state": self.state, "folder": str(self.folder or ""), "events": [json.loads(l) for l in lines[n:]], "next": len(lines), "fitted": self.fitted()}
        if self.state == "failed": out["error"] = "\n".join((self.folder / "log.txt").read_text(errors="replace").strip().splitlines()[-4:])
        return out

    # the models trained on this computer, newest first: {name, path of deploy.json, scores}
    def fitted(self):
        out = []
        for f in sorted((STATE / "decision").glob("*/d_train/deploy.json"), key=lambda f: -f.stat().st_mtime):
            scores = f.parents[1] / "h_heldout/metrics.json"; j = json.loads(f.read_text())
            out.append({"name": f.parents[1].name, "path": str(f), "env": j["env"], "scores": json.loads(scores.read_text()) if scores.exists() else None})
        return out

    def environment(self, deploy):
        """The variables that make a run use a fitted model (deploy.json); "" = the compiled-in one."""
        return json.loads(pathlib.Path(deploy).read_text())["env"] if deploy else {}
