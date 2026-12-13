#!/usr/bin/env python3
"""Serve uncut_viewer.html on localhost with a working "Update" button.

  python3 tools/uncut_inspect/viewer_server.py [--root DIR] [--port 8098]
  -> open http://127.0.0.1:8098/

GET serves files under DIR only (the viewer page and the inspection photos it links). POST /update runs
make_viewer.py --run-model (the model on new captures, then a rebuild of the page) and returns its last output line;
the page then reloads itself. One update at a time. Listens on 127.0.0.1 only. Never touches the robot.
Long-running: start it as a user unit so it survives the terminal:
  systemd-run --user --unit uncut-viewer python3 ~/igus_rebel_ros2/tools/uncut_inspect/viewer_server.py
"""
import argparse
import functools
import subprocess
import sys
import threading
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

HERE = Path(__file__).resolve().parent
LOCK = threading.Lock()


class Handler(SimpleHTTPRequestHandler):
    root: Path = Path(".")

    def do_GET(self):  # noqa: N802
        if self.path in ("/", "/index.html"):
            self.path = "/uncut_viewer.html"
        super().do_GET()

    def list_directory(self, path):  # no directory listings
        self.send_error(404)
        return None

    def do_POST(self):  # noqa: N802
        if self.path != "/update":
            self.send_error(404)
            return
        if not LOCK.acquire(blocking=False):
            self._reply(409, "an update is already running")
            return
        try:
            proc = subprocess.run([sys.executable, str(HERE / "make_viewer.py"), "--root", str(self.root), "--run-model"],
                                  capture_output=True, text=True, timeout=1800)
            lines = (proc.stdout + proc.stderr).strip().splitlines()
            self._reply(200 if proc.returncode == 0 else 500, lines[-1] if lines else f"exit {proc.returncode}")
        except subprocess.TimeoutExpired:
            self._reply(500, "update timed out")
        finally:
            LOCK.release()

    def _reply(self, code, text):
        body = text.encode()
        self.send_response(code)
        self.send_header("Content-Type", "text/plain; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def end_headers(self):
        self.send_header("Cache-Control", "no-store")
        super().end_headers()

    def log_message(self, format, *args):  # noqa: A002  quiet: only updates
        if "POST" in str(args[0] if args else ""):
            super().log_message(format, *args)


def main():
    import make_viewer  # noqa: E402  (same folder)
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default=str(make_viewer.DEFAULT_ROOT))
    ap.add_argument("--port", type=int, default=8098)
    a = ap.parse_args()
    root = Path(a.root).resolve()
    if not (root / "uncut_viewer.html").is_file():
        subprocess.run([sys.executable, str(HERE / "make_viewer.py"), "--root", str(root)], check=False)
    Handler.root = root
    server = ThreadingHTTPServer(("127.0.0.1", a.port), functools.partial(Handler, directory=str(root)))
    print(f"uncut viewer: http://127.0.0.1:{a.port}/  (root {root})", flush=True)
    server.serve_forever()


if __name__ == "__main__":
    sys.path.insert(0, str(HERE))
    main()
