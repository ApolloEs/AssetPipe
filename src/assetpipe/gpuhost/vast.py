"""vast.ai's REST API, the calls renting needs.

The payloads follow the vastai CLI (its vastai/api/offers.py and instances.py),
which is a client of the same API. One HTTPS connection is kept open and reused,
so a click on the dashboard finds it warm: the create call is one request on an
open socket, not a CLI starting up and a TLS handshake.

The API key goes only into the Authorization header and is never logged.
"""

from __future__ import annotations

import http.client
import json
import ssl
import threading
import urllib.parse
from collections.abc import Callable
from typing import Any

HOST = "console.vast.ai"
TIMEOUT_SECONDS = 30.0
LABEL = "assetpipe-gpu"  # every instance we create carries it; startup adopts or destroys by it


class VastError(RuntimeError):
    """vast.ai answered, but not with what was asked for."""


class VastUnreachable(VastError):
    """vast.ai did not answer: network, DNS, TLS or a timeout."""


class VastAuthError(VastError):
    """The API key was refused (401/403)."""


class OfferGone(VastError):
    """The machine was rented by someone else first: pick another offer."""


# One request: (method, path, body) -> (status, parsed JSON or None). Tests pass a fake.
Transport = Callable[[str, str, dict | None], tuple[int, Any]]


class HttpsTransport:
    """A kept-alive connection to vast.ai, reopened once when the socket dropped."""

    def __init__(self, api_key: str, host: str = HOST, timeout: float = TIMEOUT_SECONDS,
                 context: ssl.SSLContext | None = None) -> None:
        self._headers = {"Authorization": f"Bearer {api_key}", "Accept": "application/json",
                         "User-Agent": "assetpipe-gpu-manager"}
        self._host, self._timeout = host, timeout
        self._context = context or ssl.create_default_context()  # the system's certificates
        self._conn: http.client.HTTPSConnection | None = None
        self._lock = threading.Lock()  # one request at a time on the one socket

    def __call__(self, method: str, path: str, body: dict | None = None) -> tuple[int, Any]:
        data = None if body is None else json.dumps(body).encode()
        headers = dict(self._headers, **({"Content-Type": "application/json"} if data else {}))
        with self._lock:
            for attempt in (1, 2):
                conn = self._conn or self._open()
                try:
                    conn.request(method, path, body=data, headers=headers)
                    reply = conn.getresponse()
                    raw = reply.read()
                    if reply.getheader("Connection", "").lower() == "close":
                        self._close()
                    break
                except (http.client.RemoteDisconnected, BrokenPipeError, ConnectionResetError) as exc:
                    # An idle keep-alive socket the server closed: reopen once
                    self._close()
                    if attempt == 2:
                        raise VastUnreachable(f"vast.ai closed the connection: {exc}") from None
                except (OSError, http.client.HTTPException) as exc:
                    self._close()
                    raise VastUnreachable(f"vast.ai unreachable: {type(exc).__name__}: {exc}") from None
        try:
            parsed = json.loads(raw) if raw else None
        except ValueError:
            parsed = {"raw": raw[:300].decode("utf-8", "replace")}
        return reply.status, parsed

    def warm(self) -> None:
        """Open the connection now, so the next request needs no handshake."""
        with self._lock:
            if self._conn is None:
                try:
                    self._open().connect()
                except OSError:
                    self._close()

    def _open(self) -> http.client.HTTPSConnection:
        self._conn = http.client.HTTPSConnection(self._host, timeout=self._timeout, context=self._context)
        return self._conn

    def _close(self) -> None:
        if self._conn is not None:
            self._conn.close()
        self._conn = None


def path(subpath: str, **query: Any) -> str:
    """/api/v0 plus the query, JSON-encoded per value as the CLI does."""
    full = subpath if subpath.startswith("/api/") else "/api/v0" + subpath
    if query:
        full += "?" + "&".join(
            f"{k}={urllib.parse.quote_plus(v if isinstance(v, str) else json.dumps(v))}"
            for k, v in query.items()
        )
    return full


class Vast:
    """The calls renting needs. Every method raises VastError (or a subclass) on failure."""

    def __init__(self, transport: Transport) -> None:
        self.transport = transport

    def _call(self, method: str, subpath: str, body: dict | None = None, **query: Any) -> Any:
        status, reply = self.transport(method, path(subpath, **query), body)
        # A bad key comes back as 401/403, or as 404 with error auth_error
        if status in (401, 403) or (isinstance(reply, dict) and reply.get("error") == "auth_error"):
            raise VastAuthError(f"vast.ai refused VAST_API_KEY ({status}): check .env")
        if status >= 400:
            # The whole reply: vast.ai puts a code in "error" and the prose in "msg"
            raise VastError(f"vast.ai {method} {subpath} answered {status}: {str(reply)[:300]}")
        return reply

    def search_offers(self, query: dict, *, storage_gb: float, order: str = "dph_total") -> list[dict]:
        """On-demand offers matching `query` (vast.ai's filter dict), cheapest first."""
        q = {"verified": {"eq": True}, "external": {"eq": False},
             "rentable": {"eq": True}, "rented": {"eq": False}}
        q.update(query)
        q.update(order=[[order, "asc"]], type="on-demand", allocated_storage=storage_gb)
        reply = self._call("POST", "/bundles/", q)
        return list((reply or {}).get("offers") or [])

    def create(self, offer_id: int, payload: dict) -> int:
        """Rent offer_id; returns the new instance's id. OfferGone if someone was faster.

        A contract that comes back without success (the machine queued it instead
        of starting it) is destroyed at once: it would start later, unwatched.
        """
        try:
            reply = self._call("PUT", f"/asks/{offer_id}/", payload)
        except VastAuthError:
            raise
        except VastError as exc:
            if "no_such_ask" in str(exc) or "not available" in str(exc).lower():
                raise OfferGone(f"offer {offer_id} is no longer available") from None
            raise
        contract = (reply or {}).get("new_contract")
        if not contract:
            raise OfferGone(f"offer {offer_id} is no longer available: {reply}")
        if not reply.get("success", False):
            self.destroy(int(contract))
            raise OfferGone(f"offer {offer_id} did not start (contract {contract} destroyed): {reply}")
        return int(contract)

    def instance(self, instance_id: int) -> dict | None:
        """One of our instances, or None when the account no longer has it."""
        reply = self._call("GET", f"/instances/{instance_id}/", owner="me")
        return (reply or {}).get("instances") or None

    def instances(self) -> list[dict]:
        """Every instance on the account: anything listed is still costing money."""
        rows: list[dict] = []
        params: dict[str, Any] = {"select_filters": {}, "order_by": [{"col": "id", "dir": "asc"}], "limit": 25}
        while True:
            reply = self._call("GET", "/api/v1/instances/", **params) or {}
            rows.extend(reply.get("instances") or [])
            if not reply.get("next_token"):
                return rows
            params["after_token"] = reply["next_token"]

    def destroy(self, instance_id: int) -> None:
        self._call("DELETE", f"/instances/{instance_id}/", {})

    def user(self) -> dict:
        """The account: credit, and a cheap check that the key works."""
        return self._call("GET", "/users/current/") or {}


def create_payload(image: str, *, disk_gb: int, onstart: str) -> dict:
    """What the CLI sends for `create instance --image … --ssh --direct --cancel-unavail`.

    Built once at startup, so the fast path only sends it.
    """
    return {
        "client_id": "me", "image": image, "env": {}, "price": None, "disk": disk_gb,
        "label": LABEL, "extra": None, "onstart": onstart, "image_login": None,
        "python_utf8": False, "lang_utf8": False, "use_jupyter_lab": False, "jupyter_dir": None,
        "force": False, "cancel_unavail": True, "template_hash_id": None, "user": None,
        "runtype": "ssh_direc ssh_proxy",
    }
