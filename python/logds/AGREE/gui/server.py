"""AGrEe editor: a local page over the C++ service (agree_service), standard library only.

    python -I server.py --service BUILD/agree_service [--port 8765] [FILE.agree|FILE.yaml]

The page (web/index.html, web/dist/app.js) sends JSON requests to /api; one long-lived agree_service answers them (program <-> model <-> YAML, checks, compilation). /api/run starts a process
of its own for every run, so that a training run never blocks editing, and streams its lines (one per logged step). Listens on 127.0.0.1 only.
"""
import argparse, json, mimetypes, pathlib, subprocess, threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

WEB = pathlib.Path(__file__).resolve().parent / "web"


class Service:
    """The long-lived agree_service process: one line in, one line out."""

    def __init__(self, binary):
        self.binary, self.lock, self.proc = binary, threading.Lock(), None

    def start(self):
        return subprocess.Popen([self.binary], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, encoding="utf-8", bufsize=1)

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
                return json.dumps({"ok": False, "error": f"agree_service stopped (exit code {code}) on this request"})
            return line


def handler(service, opened):
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *a):
            pass

        def reply(self, body, kind="application/json; charset=utf-8", status=200):
            body = body if isinstance(body, bytes) else body.encode()
            self.send_response(status); self.send_header("Content-Type", kind); self.send_header("Content-Length", str(len(body))); self.send_header("Cache-Control", "no-store")
            self.end_headers(); self.wfile.write(body)

        def local(self):                       # requests of other sites (a page open in the same browser) are refused
            host = self.headers.get("Host", "").rsplit(":", 1)[0]; origin = self.headers.get("Origin")
            return host in ("127.0.0.1", "localhost") and (origin is None or origin.split("//")[-1].rsplit(":", 1)[0] in ("127.0.0.1", "localhost"))

        def do_GET(self):
            if not self.local():
                return self.reply("{}", status=403)
            path = self.path.split("?")[0]
            if path == "/api/opened":
                return self.reply(json.dumps(opened))
            f = (WEB / (path.lstrip("/") or "index.html")).resolve()
            if WEB not in f.parents or not f.is_file():
                return self.reply("not found", "text/plain", 404)
            kind = "text/javascript" if f.suffix in (".js", ".mjs") else mimetypes.guess_type(f.name)[0] or "application/octet-stream"
            self.reply(f.read_bytes(), kind + ("; charset=utf-8" if kind.startswith("text/") else ""))

        def do_POST(self):
            if not self.local():
                return self.reply("{}", status=403)
            request = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))))
            if self.path != "/api/run":
                return self.reply(service.ask(request))
            self.send_response(200); self.send_header("Content-Type", "application/x-ndjson; charset=utf-8"); self.send_header("Connection", "close"); self.end_headers()
            self.close_connection = True
            p = service.start()
            try:
                p.stdin.write(json.dumps({**request, "cmd": "run"}) + "\n"); p.stdin.close()
                for line in p.stdout:
                    self.wfile.write(line.encode()); self.wfile.flush()
            except OSError:                    # the page closed the stream: Stop
                pass
            finally:
                p.kill(); p.wait()

    return Handler


def main():
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("--service", required=True, help="the agree_service executable of the CMake build"); a.add_argument("--port", type=int, default=8765); a.add_argument("file", nargs="?")
    o = a.parse_args()
    opened = {}
    if o.file:
        opened = {"name": pathlib.Path(o.file).name, "text": pathlib.Path(o.file).read_text(encoding="utf-8")}
    s = ThreadingHTTPServer(("127.0.0.1", o.port), handler(Service(str(pathlib.Path(o.service).resolve())), opened)); s.daemon_threads = True
    print(f"AGrEe editor: http://127.0.0.1:{s.server_address[1]}", flush=True)
    try:
        s.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
