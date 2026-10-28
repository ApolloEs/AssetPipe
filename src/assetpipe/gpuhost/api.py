"""The gpu-manager's HTTP API, for the web app only.

It listens inside the compose network (gpu-manager:8101) and is never
published to the host. Standard library, like gpu/server.py:

    GET  /state     what the manager is doing and why, the open session, the checks
    GET  /offers    the Choose a card list: ranked, with its age, vanished ones marked gone
    POST /rent      {offer_id, fallback}: the fast path, click to contract
    POST /run-now   rent at the next tick, whatever the count waiting
    POST /release   {hold}: release at the next tick; hold keeps the waiting jobs from renting again

Each request runs in its own thread; /rent makes the create call in it.
"""

from __future__ import annotations

import json
import logging
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

log = logging.getLogger(__name__)

PORT = 8101


def make_handler(manager) -> type[BaseHTTPRequestHandler]:
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            if self.path == "/state":
                return self._json(200, manager.state_view())
            if self.path == "/offers":
                return self._json(200, manager.offers_view())
            return self._json(404, {"error": "not found"})

        def do_POST(self) -> None:
            if self.path == "/run-now":
                manager.run_now.set()
                return self._json(202, {"ok": True})
            if self.path not in ("/release", "/rent"):
                return self._json(404, {"error": "not found"})
            try:
                length = int(self.headers.get("Content-Length", "0"))
                body = json.loads(self.rfile.read(length) or b"null") or {}
            except ValueError:
                return self._json(400, {"error": "body must be JSON"})
            if self.path == "/release":
                # hold: the jobs using or waiting for the GPU must not rent another by themselves
                manager.release_holds = bool(body.get("hold", False))
                manager.release_now.set()
                return self._json(202, {"ok": True})
            try:
                offer_id = int(body["offer_id"])
                fallback = bool(body.get("fallback", True))
            except (ValueError, TypeError, KeyError):
                return self._json(400, {"error": "body must be JSON with an integer offer_id"})
            result = manager.rent("choose", offer_id=offer_id, fallback=fallback, reason="Choose a card")
            return self._json(result.pop("status"), result)

        def _json(self, status: int, payload: dict[str, Any]) -> None:
            data = json.dumps(payload, default=str).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def log_message(self, fmt: str, *args: Any) -> None:
            log.debug(fmt, *args)

    return Handler


def serve(manager, host: str = "0.0.0.0", port: int = PORT) -> ThreadingHTTPServer:
    server = ThreadingHTTPServer((host, port), make_handler(manager))
    server.daemon_threads = True
    return server
