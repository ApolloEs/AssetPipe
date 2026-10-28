"""The GPU panel's buttons and the Choose a card page (decision 0007).

The web app never talks to vast.ai: it asks the gpu-manager (GPU_MANAGER_URL,
inside the compose network), which holds the session. Each button is a plain
POST form, then a redirect back with what happened, like the gates.
"""

from __future__ import annotations

import json
import urllib.error
import urllib.request
from typing import Any

from flask import (
    Blueprint,
    Response,
    flash,
    jsonify,
    redirect,
    render_template,
    request,
    url_for,
)

from assetpipe.web import services
from assetpipe.web.catalog import active_jobs

bp = Blueprint("gpu", __name__, url_prefix="/gpu")


class ManagerUnavailable(RuntimeError):
    """The gpu-manager is not configured, or does not answer."""


class ManagerClient:
    def __init__(self, url: str | None) -> None:
        self.url = url

    def get(self, path: str, timeout: float = 3.0) -> dict[str, Any]:
        return self._call("GET", path, None, timeout)

    def post(self, path: str, body: dict | None = None, timeout: float = 5.0) -> dict[str, Any]:
        return self._call("POST", path, body or {}, timeout)

    def _call(self, method: str, path: str, body: dict | None, timeout: float) -> dict[str, Any]:
        if not self.url:
            raise ManagerUnavailable("GPU_MANAGER_URL is not set: start the gpu profile")
        data = None if body is None else json.dumps(body).encode()
        req = urllib.request.Request(self.url + path, data=data, method=method,
                                     headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=timeout) as reply:
                return json.loads(reply.read())
        except urllib.error.HTTPError as exc:
            try:
                return json.loads(exc.read())
            except ValueError:
                return {"ok": False, "error": f"the gpu-manager answered {exc.code}"}
        except (urllib.error.URLError, OSError, ValueError) as exc:
            raise ManagerUnavailable(f"the gpu-manager does not answer at {self.url}: {exc}") from None


def manager() -> ManagerClient:
    return ManagerClient(services().settings.gpu_manager_url)


def manager_state() -> tuple[dict | None, str | None]:
    """The manager's /state for the dashboard, or why it is missing."""
    try:
        return manager().get("/state", timeout=2.0), None
    except ManagerUnavailable as exc:
        return None, str(exc)


@bp.post("/run-now")
def run_now() -> Response:
    return _button("/run-now", "Run now: renting at the next tick")


@bp.post("/release")
def release() -> Response | str:
    """Release now. With jobs using or waiting for the GPU, ask first.

    Either answer holds those jobs back: they run on the next GPU, but rent
    none by themselves. "cancel" then opens them in the In progress list.
    """
    with services().engine.connect() as conn:
        jobs = active_jobs(conn, gpu_only=True)
    answer = request.form.get("confirm")
    if jobs and answer not in ("hold", "cancel"):
        return render_template("gpu/release_confirm.html", jobs=jobs)
    if jobs and answer == "cancel":
        try:
            manager().post("/release", {"hold": True})
        except ManagerUnavailable as exc:
            flash(str(exc), "error")
            return redirect(url_for("dashboard.dashboard"), 303)
        flash("Releasing; these jobs are held until you cancel or run them", "ok")
        return redirect(url_for("catalog.active", ids=",".join(str(j.id) for j in jobs)), 303)
    hold = bool(jobs)
    done = (f"Release now: releasing; {len(jobs)} job(s) held until Run now, Choose a card or new work"
            if hold else "Release now: releasing at the next tick")
    return _button("/release", done, {"hold": hold})


def _button(path: str, done: str, body: dict | None = None) -> Response:
    try:
        manager().post(path, body)
        flash(done, "ok")
    except ManagerUnavailable as exc:
        flash(str(exc), "error")
    return redirect(url_for("dashboard.dashboard"), 303)


@bp.get("/offers")
def offers() -> str:
    return render_template("gpu/offers.html")


@bp.get("/offers.json")
def offers_json() -> tuple[Response, int]:
    try:
        return jsonify(manager().get("/offers", timeout=15.0)), 200
    except ManagerUnavailable as exc:
        return jsonify(error=str(exc), offers=[]), 503


@bp.post("/rent")
def rent() -> Response:
    try:
        offer_id = int(request.form.get("offer_id", ""))
    except ValueError:
        flash("pick an offer first", "error")
        return redirect(url_for("gpu.offers"), 303)
    fallback = request.form.get("fallback") == "on"
    try:
        result = manager().post("/rent", {"offer_id": offer_id, "fallback": fallback}, timeout=60.0)
    except ManagerUnavailable as exc:
        flash(str(exc), "error")
        return redirect(url_for("gpu.offers"), 303)
    if not result.get("ok"):
        flash(f"not rented: {result.get('error')}", "error")
        return redirect(url_for("gpu.offers"), 303)
    offer = result.get("offer") or {}
    fell_back = " (the first pick was gone: same card, within 5%)" if result.get("gone") else ""
    flash(f"rented {offer.get('gpu_name')} at ${float(offer.get('dph_total') or 0):.3f}/h, "
          f"contract in {result.get('seconds_to_contract')} s{fell_back}: booting", "ok")
    return redirect(url_for("dashboard.dashboard"), 303)
