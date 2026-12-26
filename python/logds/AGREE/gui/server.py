"""AGrEe editor: a local page over the C++ service (agree_service), standard library only.

    python -I server.py --service BUILD/agree_service [--port 8765] [--core auto|N] [--shield] [--governor] [FILE.agree|FILE.yaml]          (or scripts/run_gui.sh BUILD [FILE], see README.md)

Everything that is timed - a run of the model, the hardware probes, the measured fit, the route table of the decision model - runs on ONE core, chosen by the project's own rule (cores.py), one job at a time;
the server and what it starts besides stay off that core and its SMT siblings.

The page (web/index.html, web/dist/app.js) sends JSON requests to /api; one long-lived agree_service answers them (program <-> model <-> YAML, checks, compilation). /api/run starts a process
of its own for every run, so that a training run never blocks editing, and streams its lines (one per logged step). /api/machine asks machine_service.py (the simulated machine of the Hardware tab and
the decision model); /api/probes runs the calibration and streams what every probe sets. Listens on 127.0.0.1 unless --host says otherwise.

With --follow EVENTS (what ide_on_browser starts, from C++ or Python) the page only watches: the dashboard shows the steps that the fitting process writes to EVENTS. Nothing is run or timed, and no
core is measured or taken. A page opened from another machine (--host) gets the dashboard and nothing else: no program conversion, no files.
"""
import argparse, ctypes, json, mimetypes, os, pathlib, select, signal, socket, subprocess, sys, tempfile, threading, time, urllib.parse, webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from cores import STATE, Busy, Cores
from logds.AGREE.train_models.cost_model.kernel_descriptors import export_names as names
from training import Training

WEB = pathlib.Path(__file__).resolve().parent / "web"
SPARSE = (".dims.npy", ".vals.npy", ".keys.npy", ".coords.npy")


def folder(path, base, every=False):
    """The sub-folders and tensor files of a folder, for the file selector (a browser does not reveal the path of a file it opens). The files of one sparse tensor are one entry."""
    d = pathlib.Path(path).expanduser() if path else base
    d = (d if d.is_absolute() else base / d).resolve()
    if not d.is_dir():
        d = d.parent if d.parent.is_dir() else base
    dirs, files = [], {}
    for f in sorted(d.iterdir(), key=lambda f: f.name.lower()):
        if f.name.startswith("."):
            continue
        try:
            if f.is_dir():
                dirs.append(f.name)
            elif f.name.endswith(SPARSE) and not every:
                files.setdefault(str(d / f.name[: -len(next(e for e in SPARSE if f.name.endswith(e)))]), "sparse")
            elif every or f.suffix in (".npy", ".csv", ".txt"):
                files[str(f)] = "" if every else {"npy": "dense", "csv": "cells", "txt": "cells"}[f.suffix[1:]]
        except OSError:
            continue
    return {"folder": str(d), "parent": str(d.parent), "folders": dirs, "files": [{"path": p, "name": pathlib.Path(p).name, "kind": k} for p, k in files.items()]}


class Service:
    """A long-lived process that answers one JSON line with one JSON line (agree_service, machine_service.py)."""

    def __init__(self, *command):
        self.command, self.lock, self.proc = command, threading.Lock(), None

    def start(self):
        return subprocess.Popen(self.command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, encoding="utf-8", bufsize=1)

    def ask(self, request):
        with self.lock:
            if self.proc is None or self.proc.poll() is not None:
                self.proc = self.start()
            try:
                self.proc.stdin.write(json.dumps(request) + "\n"); self.proc.stdin.flush()
                line = self.proc.stdout.readline()
            except OSError:
                line = ""
            if not line:                       # the process died on this request: the next one starts a new process
                code = self.proc.wait(); self.proc = None
                return json.dumps({"ok": False, "error": f"{pathlib.Path(self.command[-1]).name} stopped (exit code {code}) on this request"})
            return line


def probes(command, machine, send, env):
    """Runs calibrate_machine.py and sends one frame for every constant it stores, at the moment it stores it (its --events file)."""
    out = pathlib.Path(tempfile.mkdtemp(prefix="agree_probes_")); events, constants, log = out / "events.jsonl", out / "machine_constants.json", out / "calibration.log"; events.touch()
    send({"event": "begin", **json.loads(machine.ask({"cmd": "begin"}))})
    with open(log, "w") as f:
        p = subprocess.Popen([*command, "--events", str(events), "--out", str(constants)], stdout=f, stderr=subprocess.STDOUT, cwd=out, env=env)
    try:
        with open(events, encoding="utf-8") as f:
            rest, over = "", False
            while True:
                new = f.read(); rest += new
                while "\n" in rest:
                    line, rest = rest.split("\n", 1); send({**json.loads(machine.ask({"cmd": "event", "event": json.loads(line)})), "event": "frame"})
                if over and not new:
                    break
                over = p.poll() is not None
                if not over:
                    send(None); time.sleep(0.3)
        tail = log.read_text(errors="replace").strip().splitlines()[-1:] or ["no output"]
        send({"event": "done", "ok": True, "constants": str(constants)} if p.returncode == 0 and constants.exists() else {"event": "done", "ok": False, "error": f"calibrate_machine.py: {tail[0]}"})
    finally:
        if p.poll() is None:
            p.terminate()
            try:
                p.wait(10)
            except subprocess.TimeoutExpired:
                p.kill()


def fit(command, machine, work, report, quick, send, env):
    """validate_machine.py with the constants as they are now. report None: the access patterns are timed on this computer; else the times of that report are used again and only the simulator runs."""
    constants, out, log = work / "constants.json", work / ("fit.json" if report else "measured.json"), work / "fit.log"
    a = json.loads(machine.ask({"cmd": "write", "path": str(constants)}))
    if not a["ok"]:
        return send({"event": "done", "ok": False, "error": a["error"]})
    p = subprocess.Popen([*command, "--constants", str(constants), "--out", str(out), *(["--replay", str(report)] if report else []), *(["--quick"] if quick else [])], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1, cwd=work, env={**env, "PYTHONUNBUFFERED": "1"})
    try:
        last, lines = "", []
        for line in p.stdout:
            lines.append(line); last = line.strip() or last
            send({"event": "line", "text": line.rstrip()})
        log.write_text("".join(lines))
        if p.wait() or not out.exists():
            return send({"event": "done", "ok": False, "error": f"validate_machine.py: {last}"})
        send({"event": "done", "ok": True, "rows": json.loads(out.read_text())["rows"], "report": str(report or out)})
    finally:
        if p.poll() is None:
            p.terminate(); p.wait()


def newest(folder_, pattern):
    """the last written file of that name pattern, or None"""
    found = sorted(folder_.glob(pattern), key=lambda f: f.stat().st_mtime_ns)
    return found[-1] if found else None


def pair(command, machine, work, report, quick, send, env):
    """pair_hw.py with the constants as they are now: every probed kernel case, measured against its prediction on the simulated machine and by the pricer. report None: the kernels are timed on this
    computer; else the times of that export are used again and only the predictions are made."""
    constants, out = work / "constants.json", work / "pairing"
    rules = work / "converge" / "extraction_rules.json"
    if rules.exists():
        command = [*command, "--rules", str(rules)]
    a = json.loads(machine.ask({"cmd": "write", "path": str(constants)}))
    if not a["ok"]:
        return send({"event": "done", "ok": False, "error": a["error"]})
    more = ["--measured", str(report)] if report else (["--quick"] if quick else [])
    before = set(out.glob("pairing_*.json"))
    p = subprocess.Popen([*command, "--constants", str(constants), "--out", str(out), *more], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1, cwd=work, env={**env, "PYTHONUNBUFFERED": "1"})
    try:
        last = ""
        for line in p.stdout:
            last = line.strip() or last
            send({"event": "line", "text": line.rstrip()})
        code = p.wait(); new = sorted(set(out.glob("pairing_*.json")) - before)      # a run writes its own, named after the processor and its start
        result = new[-1] if new else None
        if code or result is None:
            return send({"event": "done", "ok": False, "error": f"pair_hw.py: {last}"})
        r = json.loads(result.read_text())
        keys = ("kernel", "args", "level", "measured_ns", "hw_ns", "pricer_ns", "error", "notes")
        send({"event": "done", "ok": True, "report": str(result), "summary": r["summary"], "cases": [{k: c.get(k) for k in keys} for c in r["cases"]]})
    finally:
        if p.poll() is None:
            p.terminate(); p.wait()


def converge(command, machine, work, quick, send, env):
    """converge.py: the extraction rules against the traces of the kernels, the machine constants against their replay, until neither improves"""
    constants, out = work / "constants.json", work / "converge"
    a = json.loads(machine.ask({"cmd": "write", "path": str(constants)}))
    if not a["ok"]:
        return send({"event": "done", "ok": False, "error": a["error"]})
    before = set(out.glob("converge_*.json"))
    p = subprocess.Popen([*command, "--constants", str(constants), "--out", str(out), *(["--quick", "--per-kernel", "2", "--rounds", "2"] if quick else [])], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1, cwd=work, env={**env, "PYTHONUNBUFFERED": "1"}, start_new_session=True)
    try:
        last = ""
        for line in p.stdout:
            last = line.strip() or last
            send({"event": "line", "text": line.rstrip()})
        code = p.wait(); new = sorted(set(out.glob("converge_*.json")) - before)
        result = new[-1] if new else None
        if code or result is None:
            return send({"event": "done", "ok": False, "error": f"converge.py: {last}"})
        r = json.loads(result.read_text())
        send({"event": "done", "ok": True, "table": r["table"], "rules": r["rules"], "adopted": r["rules_adopted"], "moved": r["moved"], "constants": r["refined_constants"]})
    finally:
        if p.poll() is None:                   # stopped from the page: the tracer and the workers go with it
            os.killpg(p.pid, signal.SIGTERM); p.wait()


class Watching:
    """Stands for Cores and Training when the page only follows a model being fitted: nothing is measured or started."""
    core = None

    def describe(self):
        return {"core": "-", "how": "watching a fit", "siblings": [], "rest": [], "shield": False, "governor": False, "warning": ""}

    def stop(self):
        pass


def handler(service, opened, base, machine, calibrate, pairing, converging, trained, cores, training, follow=None, host="127.0.0.1"):
    work = trained.parent; validate = [*calibrate[:2], str(pathlib.Path(calibrate[2]).with_name("validate_machine.py")), *calibrate[3:]]
    running = {}                                # the current run: /api/stop asks it to finish in order (by the pid it reports: inside the shield the process started here is sudo)

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *a):
            pass

        def reply(self, body, kind="application/json; charset=utf-8", status=200, save_as=None):
            body = body if isinstance(body, bytes) else body.encode()
            self.send_response(status)
            if save_as:                        # an export: the name says the processor and when (export_names.py)
                self.send_header("Content-Disposition", f'attachment; filename="{save_as}"')
            self.send_header("Content-Type", kind); self.send_header("Content-Length", str(len(body))); self.send_header("Cache-Control", "no-store")
            self.end_headers(); self.wfile.write(body)

        def local(self):                       # requests of other sites (a page open in the same browser) are refused
            named = self.headers.get("Host", "").rsplit(":", 1)[0]; origin = self.headers.get("Origin")
            allowed = ("127.0.0.1", "localhost") if host == "127.0.0.1" else None      # --host: any name of this machine, but still only pages of this server
            return (allowed is None or named in allowed) and (origin is None or origin.split("//")[-1].rsplit(":", 1)[0] == named or origin.split("//")[-1].rsplit(":", 1)[0] in ("127.0.0.1", "localhost"))

        def here(self):                        # the request comes from this machine
            return self.client_address[0].startswith("127.")

        def followed(self):                    # the events written so far, then each new one, until the page goes away
            self.send_response(200); self.send_header("Content-Type", "application/x-ndjson; charset=utf-8"); self.send_header("Connection", "close"); self.end_headers(); self.close_connection = True
            try:
                with open(follow, encoding="utf-8") as f:
                    rest = ""
                    while True:
                        rest += f.read()
                        *lines, rest = rest.split("\n")
                        for line in lines:
                            self.wfile.write((line + "\n").encode())
                        self.wfile.flush()
                        if select.select([self.connection], [], [], 0.2)[0] and not self.connection.recv(1, socket.MSG_PEEK):
                            return
            except OSError:
                pass

        def do_GET(self):
            if not self.local():
                return self.reply("{}", status=403)
            path = self.path.split("?")[0]
            if follow and path == "/api/follow":
                return self.followed()
            if follow and not self.here() and path.startswith("/api/") and path not in ("/api/opened", "/api/cores"):
                return self.reply("{}", status=403)
            if path == "/api/opened":
                return self.reply(json.dumps(opened))
            query = urllib.parse.parse_qs(urllib.parse.urlsplit(self.path).query)
            if path == "/api/trained":              # the model the last training run left, as a file to keep
                if not trained.exists():
                    return self.reply("{}", status=404)
                return self.reply(trained.read_bytes(), "application/yaml")
            if path == "/api/constants":            # what the Hardware tab saves
                f = work / "constants.json"; machine.ask({"cmd": "write", "path": str(f)}); data = f.read_bytes()
                return self.reply(data, save_as=names.of_constants("machine_constants", json.loads(data)))
            if path == "/api/measured":
                f = pathlib.Path(query.get("report", [str(work / "measured.json")])[0])
                if not (f.name == "measured.json" and f.parent == work and f.exists()):
                    return self.reply("{}", status=404)
                c = work / "constants.json"; vb = json.loads(c.read_text())["constants"].get("vector_bytes", {}).get("value") if c.exists() else 32
                return self.reply(f.read_bytes(), save_as=names.name("validation_report", names.cpu_model(), vb, names.stamp(f.stat().st_mtime), "json"))
            if path == "/api/pairing":              # the export of the last kernel pairing
                what, _, ext = query.get("file", ["pairing.json"])[0].partition(".")
                f = newest(work / ("converge" if what == "converge" else "pairing"), f"{what}_*.{ext}") if what in ("pairing", "converge") and ext in ("json", "csv", "log") else None
                return self.reply(f.read_bytes(), save_as=f.name) if f else self.reply("{}", status=404)
            if path == "/api/cores":
                return self.reply(json.dumps(cores.describe()))
            if path == "/api/train":                # what happened since event number `from`
                return self.reply(json.dumps(training.since(int(query.get("from", ["0"])[0]))))
            if path == "/api/files":
                try:
                    return self.reply(json.dumps(folder(query.get("in", [""])[0], base, "all" in query)))
                except OSError as e:
                    return self.reply(json.dumps({"error": str(e)}))
            f = (WEB / (path.lstrip("/") or "index.html")).resolve()
            if WEB not in f.parents or not f.is_file():
                return self.reply("not found", "text/plain", 404)
            kind = "text/javascript" if f.suffix in (".js", ".mjs") else mimetypes.guess_type(f.name)[0] or "application/octet-stream"
            self.reply(f.read_bytes(), kind + ("; charset=utf-8" if kind.startswith("text/") else ""))

        def do_POST(self):
            if not self.local():
                return self.reply("{}", status=403)
            request = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))))
            if follow and not (self.path == "/api" and self.here() and request.get("cmd") in ("catalog", "program", "model", "yaml", "compile")):      # watching: nothing runs
                return self.reply('{"ok": false, "error": "this page only watches a model being fitted"}', status=403)
            if self.path == "/api/machine":
                return self.reply(machine.ask(request))
            if self.path == "/api/stop":
                if running.get("pid"):
                    os.kill(running["pid"], signal.SIGTERM)
                return self.reply('{"ok": true}')
            if self.path in ("/api/train", "/api/train/stop"):
                try:
                    training.stop() if self.path.endswith("stop") else training.start(request)
                    return self.reply(json.dumps({"ok": True, **training.since(0)}))
                except (Busy, ValueError, OSError) as e:
                    return self.reply(json.dumps({"ok": False, "error": str(e)}))
            if self.path == "/api/route_machine":    # the refined constants as a machine file the runs can be told to use
                f = STATE / "refined_machine.conf"; return self.reply(machine.ask({"cmd": "write_route_machine", "path": str(f), "params": request.get("params")}))
            if self.path not in ("/api/run", "/api/probes", "/api/fit", "/api/pair", "/api/converge"):
                return self.reply(service.ask(request))
            self.send_response(200); self.send_header("Content-Type", "application/x-ndjson; charset=utf-8"); self.send_header("Connection", "close"); self.end_headers()
            self.close_connection = True
            def send(x):                               # None: only checks that the page is still there
                self.wfile.write(b"" if x is None else (json.dumps(x) + "\n").encode()); self.wfile.flush()
                if x is None and select.select([self.connection], [], [], 0)[0] and not self.connection.recv(1, socket.MSG_PEEK):
                    raise ConnectionResetError
            quick = ["--quick"] if request.get("quick") else []; core = ["--core", str(cores.core)]
            try:
                if self.path == "/api/fit" and request.get("report"):          # only the simulator runs: nothing is timed
                    return fit(cores.anywhere(validate + core), machine, work, request["report"], request.get("quick"), send, os.environ)
                if self.path == "/api/pair" and request.get("report"):         # only the predictions are made: nothing is timed
                    return pair(cores.anywhere(pairing + core), machine, work, request["report"], False, send, os.environ)
                with cores.timed({"/api/run": "a run of the model", "/api/probes": "the hardware probes", "/api/fit": "the access patterns of the fit", "/api/pair": "the kernel timings", "/api/converge": "the adaptation of the model"}[self.path], own=self.path != "/api/run") as job:
                    others = cores.others()
                    if others:
                        send({"event": "note", "text": "also running on this computer, times are less reliable: " + "; ".join(o[:90] for o in others[:3])})
                    if self.path == "/api/probes":
                        return probes(job.command(calibrate + core + quick), machine, send, job.env)
                    if self.path == "/api/fit":
                        return fit(job.command(validate + core), machine, work, None, request.get("quick"), send, job.env)
                    if self.path == "/api/pair":
                        return pair(job.command(pairing + core), machine, work, None, request.get("quick"), send, job.env)
                    if self.path == "/api/converge":
                        return converge(job.command(converging + core), machine, work, request.get("quick"), send, job.env)
                    self.train(request, job)
            except (Busy, SystemExit) as e:
                try:
                    send({"event": "done", "ok": False, "error": str(e)})
                except OSError:
                    pass
            except OSError:                            # the page closed the stream
                pass

        def train(self, request, job):
            use = request.pop("start", "")                       # where the parameters come from: "" = the model's own first values, "last" = the last training run, else a file
            if use:
                request["resume_from"] = str(trained) if use == "last" else use
            env = {**job.env, **training.environment(request.pop("decision", "")), **({"LOGDS_MACHINE": m} if (m := request.pop("machine", "")) else {})}; job.env = env
            p = subprocess.Popen(job.command(service.command), stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, encoding="utf-8", bufsize=1, env=env)
            try:
                p.stdin.write(json.dumps({**request, "cmd": "run", "save_to": str(trained)}) + "\n"); p.stdin.close()
                for line in p.stdout:
                    if "pid" not in running and '"begin"' in line[:200]:
                        running["pid"] = json.loads(line)["pid"]
                    self.wfile.write(line.encode()); self.wfile.flush()
            finally:
                try:                                   # the page closed the stream, or the run is over
                    os.kill(running.pop("pid", p.pid), signal.SIGKILL)
                except OSError:
                    pass
                p.wait()

    return Handler


def main():
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("--service", required=True, help="the agree_service executable of the CMake build"); a.add_argument("--port", type=int, default=8765); a.add_argument("file", nargs="?")
    a.add_argument("--build", help="CMake build directory with probe_machine, for the hardware probes (default: the folder of --service)")
    a.add_argument("--core", help="the core every timed job runs on: a cpu number, or auto to measure which physical core is the fastest (default: $LOGDS_TIMING_CPU, else the core chosen last time, else auto)")
    a.add_argument("--shield", action="store_true", default=None, help="isolate that core and its SMT siblings during every timed job, as SHIELD=1 (sudo)"); a.add_argument("--governor", action="store_true", default=None, help="performance governor on them meanwhile, as GOVERNOR=1 (sudo)")
    a.add_argument("--python", help="python with numpy, pandas, scikit-learn and torch, for the training of the decision model (default: $PYTHON, else this one)")
    a.add_argument("--follow", help="events file of a model being fitted: watch only (ide_on_browser)"); a.add_argument("--host", default="127.0.0.1", help="address to listen on; other than 127.0.0.1 only with --follow")
    a.add_argument("--open", action="store_true", help="open a web browser on the page")
    o = a.parse_args()
    if o.host != "127.0.0.1" and not o.follow:
        a.error("--host: the full editor runs programs and reads files, so it listens on 127.0.0.1 only")
    if o.follow:                                    # ends with the process that is fitting
        ctypes.CDLL(None).prctl(1, signal.SIGTERM)  # PR_SET_PDEATHSIG
    opened, base = {}, pathlib.Path.cwd()
    if o.file:
        base = pathlib.Path(o.file).resolve().parent
        opened = {"name": pathlib.Path(o.file).name, "text": pathlib.Path(o.file).read_text(encoding="utf-8"), "folder": str(base)}
    here, binary = pathlib.Path(__file__).resolve().parent, str(pathlib.Path(o.service).resolve())
    calibrate = [sys.executable, "-I", str(here.parent / "train_models/cost_model/kernel_descriptors/machine_sim/portable/calibrate_machine.py"), "--build", str(pathlib.Path(o.build or pathlib.Path(binary).parent).resolve())]
    python = o.python or os.environ.get("PYTHON") or sys.executable
    pairing = [python, "-I", str(here.parent / "train_models/cost_model/kernel_descriptors/pair_hw.py"), "--probe", str(pathlib.Path(o.build or pathlib.Path(binary).parent).resolve() / "probe_kernel_cost")]
    converging = [python, "-I", str(pathlib.Path(pairing[2]).with_name("converge.py")), *pairing[3:], "--build", calibrate[-1]]
    if o.follow:
        opened["follow"] = True; cores = training = Watching()
    else:
        cores = Cores(o.core, o.shield, o.governor); cores.step_aside(); training = Training(cores, calibrate[-1], o.python or os.environ.get("PYTHON") or sys.executable)
    trained = pathlib.Path(tempfile.mkdtemp(prefix="agree_model_")) / "trained.yaml"
    s = ThreadingHTTPServer((o.host, o.port), handler(Service(binary), opened, base, Service(o.python or os.environ.get("PYTHON") or sys.executable, "-I", str(here / "machine_service.py")), calibrate, pairing, converging, trained, cores, training, o.follow, o.host)); s.daemon_threads = True
    d = cores.describe(); url = f"http://{'127.0.0.1' if o.host == '0.0.0.0' else o.host}:{s.server_address[1]}"
    if o.follow:
        print(f"AGrEe editor, watching the fit: {url}", flush=True)
    else:
        print(f"AGrEe editor: {url}\ntimed jobs on core {d['core']} ({d['how']}){', shielded' if d['shield'] else ''}; editor on {d['rest'] or 'the same core'}{'. ' + d['warning'] if d['warning'] else ''}", flush=True)
    if o.open:
        threading.Thread(target=webbrowser.open, args=(url,), daemon=True).start()
    try:
        s.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        training.stop()                            # what was measured is kept: the same training continues from there


if __name__ == "__main__":
    main()
