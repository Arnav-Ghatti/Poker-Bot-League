"""Local review server.

    python review/server.py            # then open http://127.0.0.1:8765/
    python review/server.py --port 9000

The page lets you upload a match log (.jsonl or .json). The server replays it
with the current bot in mybot/ in our seat, records every decision, and sends
the hands back for the game view.
"""
from __future__ import annotations

import argparse
import json
import sys
import traceback
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import unquote

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import replay as rp  # noqa: E402

MAX_BODY = 100 * 1024 * 1024


class Handler(SimpleHTTPRequestHandler):
    def __init__(self, *a, **kw):
        super().__init__(*a, directory=str(HERE), **kw)

    def end_headers(self):
        if self.command == "GET":
            self.send_header("Cache-Control", "no-store")
        super().end_headers()

    def log_message(self, fmt, *args):
        sys.stderr.write("%s %s\n" % (self.address_string(), fmt % args))

    def _json(self, code: int, obj: dict) -> None:
        body = json.dumps(obj, separators=(",", ":")).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def do_POST(self):
        if self.path.split("?")[0] != "/api/replay":
            self._json(404, {"error": "Unknown endpoint."})
            return
        try:
            length = int(self.headers.get("Content-Length") or 0)
        except ValueError:
            length = 0
        if length <= 0 or length > MAX_BODY:
            self._json(400, {"error": "The file is empty or too large."})
            return
        raw = self.rfile.read(length)
        name = unquote(self.headers.get("X-File-Name") or "upload")
        try:
            text = raw.decode("utf-8-sig")
            payload = rp.replay_text(text, name)
        except ValueError as e:
            self._json(400, {"error": str(e)})
            return
        except Exception as e:  # noqa: BLE001
            traceback.print_exc()
            self._json(500, {"error": f"Replay failed: {e}"})
            return
        self._json(200, payload)


def main() -> None:
    ap = argparse.ArgumentParser(description="Local poker match review server.")
    ap.add_argument("--port", type=int, default=8765)
    a = ap.parse_args()
    srv = ThreadingHTTPServer(("127.0.0.1", a.port), Handler)
    print(f"Review app: http://127.0.0.1:{a.port}/   (Ctrl+C to stop)", flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        srv.server_close()


if __name__ == "__main__":
    main()
