"""A local web server for the explorer page (standard library only).

    python -m tailrisk.explorer [--port 8765] [--no-browser]

It listens on this computer only (127.0.0.1) and reads the local data; stop it with Ctrl+C.
"""

from __future__ import annotations

import argparse
import json
import os
import threading
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

from .core import Explorer

PAGE = Path(__file__).with_name("page.html")


class Server(ThreadingHTTPServer):
    # On Windows this option would let two explorers share one port, and either could answer.
    allow_reuse_address = os.name != "nt"


def make_server(explorer: Explorer, port: int = 0) -> ThreadingHTTPServer:
    """The server, bound but not started; port 0 picks a free one."""

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            url = urlsplit(self.path)
            q = {k: v[0] for k, v in parse_qs(url.query).items()}
            try:
                if url.path == "/":
                    return self._send(200, "text/html", PAGE.read_bytes())
                if url.path == "/api/meta":
                    body = explorer.meta()
                elif url.path == "/api/series":
                    body = explorer.series(q["symbol"])
                elif url.path == "/api/day":
                    body = explorer.day(q["symbol"], int(q["end"]), int(q["window"]))
                elif url.path == "/api/path":
                    body = explorer.path(q["symbol"], int(q["end"]), int(q["window"]), int(q["days"]))
                else:
                    return self._json(404, {"error": f"no such page: {url.path}"})
            except KeyError as exc:
                return self._json(400, {"error": f"missing parameter {exc}"})
            except ValueError as exc:
                return self._json(400, {"error": str(exc)})
            self._json(200, body)

        def _json(self, status: int, body: dict) -> None:
            self._send(status, "application/json", json.dumps(body, allow_nan=False).encode("utf8"))

        def _send(self, status: int, kind: str, body: bytes) -> None:
            self.send_response(status)
            self.send_header("Content-Type", f"{kind}; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args) -> None:  # one line per request would bury the address
            pass

    return Server(("127.0.0.1", port), Handler)


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(prog="python -m tailrisk.explorer", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--port", type=int, default=8765)
    p.add_argument("--no-browser", action="store_true", help="do not open the page automatically")
    args = p.parse_args(argv)
    explorer = Explorer()
    if not explorer.symbols:
        raise SystemExit("no local data; run `python -m tailrisk.data download --universe` first")
    try:
        server = make_server(explorer, args.port)
    except OSError as exc:
        raise SystemExit(f"cannot use port {args.port} ({exc.strerror}); is the explorer already running? "
                         "Otherwise choose another one with --port") from None
    address = f"http://127.0.0.1:{server.server_address[1]}/"
    print(f"explorer running at {address} (Ctrl+C to stop)", flush=True)
    if not args.no_browser:
        threading.Timer(0.3, webbrowser.open, [address]).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
