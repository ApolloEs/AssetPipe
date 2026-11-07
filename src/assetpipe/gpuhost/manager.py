"""The gpu-manager: rents a GPU when work waits for one, holds the tunnel, releases it when idle.

One loop, every couple of seconds:

1. read the demand and the open session (gpu_sessions);
2. ask the policy (policy.decide) what to do;
3. move the session one step: renting -> booting -> ready -> releasing -> ended.

Booting is a series of short steps, one per tick, each with the boot deadline
over it: the instance runs -> SSH answers -> gpu/ is uploaded and setup started
(skipped when it already runs) -> the tunnel is up -> the GPU server's /health
says ready. Readiness is only ever read from /health through the tunnel, never
from a fresh SSH login per poll: on 25 Oct a host's flaky SSH hid for 40 minutes
that its server was ready.

Releasing destroys the instance and then waits until vast.ai no longer lists
it: only then is the session ended. A failure on the way (boot deadline, the
server gone silent) releases the same way and closes the session as failed.

The HTTP API (api.py) runs in other threads. Its fast path, Choose a card,
creates the instance in the request's own thread on the warm connection, under
the same lock the loop takes, then hands the session to the loop to boot.
"""

from __future__ import annotations

import json
import logging
import threading
import time
import urllib.request
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

from assetpipe.gpuhost import host as hosts
from assetpipe.gpuhost import offers as offerlist
from assetpipe.gpuhost.policy import APPLY_SUGGESTIONS, RELEASE, RENT, Decision, Rules, decide
from assetpipe.gpuhost.sessions import as_policy_session
from assetpipe.gpuhost.tokens import CheckFailed, check_token, image_exists
from assetpipe.gpuhost.vast import LABEL, OfferGone, Vast, VastError, create_payload

log = logging.getLogger(__name__)

BOOT_DEADLINE = timedelta(minutes=40)  # create to ready; the 24 Oct boot took 13
HEALTH_EVERY = timedelta(seconds=10)
HEALTH_GRACE = timedelta(minutes=2)  # a ready server silent this long has gone
SETUP_LOG_EVERY = timedelta(minutes=1)  # while booting, look for setup failing early
RELEASE_DEADLINE = timedelta(minutes=5)  # destroy retried every 30 s until gone
CHECKS_EVERY = timedelta(minutes=10)
CHECKS_RETRY = timedelta(minutes=1)  # while a check fails, or the account could not be read
OFFERS_EVERY = timedelta(seconds=4)  # while someone is looking at the list
OFFERS_INTEREST = timedelta(seconds=30)
GONE_SHOWN = timedelta(seconds=60)  # a vanished offer stays listed, marked gone, this long
AUTO_CANDIDATES = 3  # an automatic rent tries this many offers before giving up
AUTO_RETRY = timedelta(seconds=30)  # then waits this long before searching again
MAX_FAILED_IN_A_ROW = 2  # then automatic renting stops until a button is pressed
# vast.ai bills in arrears: after a session closes its credit is read again this
# often, for this long, until another session is requested (decision 0009)
SETTLE_EVERY = timedelta(minutes=1)
SETTLE_WINDOW = timedelta(minutes=30)
SETTLE_STEP = 0.0001  # $: smaller drops are rounding


def utcnow() -> datetime:
    return datetime.now(UTC)


def server_health(url: str = f"http://127.0.0.1:{hosts.SERVER_PORT}/health") -> dict | None:
    """The GPU server's /health through the tunnel, or None if it does not answer."""
    try:
        with urllib.request.urlopen(url, timeout=5) as reply:
            return json.loads(reply.read())
    except (OSError, ValueError):
        return None


@dataclass
class Boot:
    """Where a booting session is: the manager's memory, rebuilt after a restart."""

    step: str = "running"  # running -> ssh -> prepare -> tunnel -> health
    addresses: list[tuple[str, int]] = field(default_factory=list)
    deadline: datetime | None = None
    setup_checked_at: datetime | None = None


@dataclass
class Release:
    final_state: str  # ended or failed
    reason: str
    deadline: datetime
    destroyed_at: datetime | None = None


@dataclass
class OfferCache:
    offers: list[dict] = field(default_factory=list)
    fetched_at: datetime | None = None
    interest_at: datetime | None = None
    gone: dict[int, datetime] = field(default_factory=dict)  # offer id -> when it vanished
    error: str | None = None


class Manager:
    def __init__(
        self, settings, store, vast: Vast, access: hosts.Access, *,
        clock: Callable[[], datetime] = utcnow,
        health: Callable[[], dict | None] = server_health,
        runner: hosts.Runner = hosts.run,
        tunnel_factory: Callable[[hosts.Access, str, int], Any] | None = None,
        token_check: Callable[[str], str] = check_token,
        image_check: Callable[[str], None] = image_exists,
    ) -> None:
        self.settings, self.store, self.vast, self.access = settings, store, vast, access
        self.clock, self.health, self.runner = clock, health, runner
        self.tunnel_factory = tunnel_factory or (lambda access, h, p: hosts.Tunnel(access, h, p).start())
        self.token_check, self.image_check = token_check, image_check
        self.rules = Rules.from_settings(settings)
        self.image = settings.gpu_image or hosts.BASE_IMAGE
        self.payload = create_payload(self.image, disk_gb=offerlist.DISK_GB, onstart=hosts.ONSTART)

        self.lock = threading.RLock()  # the loop and the fast path never act on a session at once
        self.offers_lock = threading.Lock()  # the offer cache, read by the API while the loop boots
        self.next_auto_at: datetime | None = None  # after an automatic rent found nothing, wait
        self.settle_at: datetime | None = None  # the last credit re-read for a closed session
        self.run_now = threading.Event()
        self.release_now = threading.Event()
        self.release_holds = False  # with release_now: the waiting work must not rent again by itself
        self.checks: dict[str, dict] = {}
        self.checks_at: datetime | None = None
        self.cache = OfferCache()
        self.boot: Boot | None = None
        self.release: Release | None = None
        self.tunnel = None
        self.health_ok_at: datetime | None = None
        self.health_at: datetime | None = None
        self.decision = Decision("collect", "starting")
        self.failed_in_a_row = 0
        self.bad_machines: set[int] = set()  # hosts that failed a boot: skipped from now on
        self.reconciled = False
        self.reconcile_at: datetime | None = None

    # --- startup and shutdown ----------------------------------------------------------

    def startup(self) -> None:
        self.run_checks()
        with self.lock:
            self.reconcile()

    def run_checks(self) -> None:
        """Everything renting needs, checked before anyone can rent: shown on the dashboard."""
        now = self.clock()
        checks: dict[str, dict] = {}

        def check(name: str, fn: Callable[[], str]) -> None:
            try:
                checks[name] = {"ok": True, "detail": fn()}
            except (CheckFailed, VastError, OSError) as exc:
                checks[name] = {"ok": False, "detail": str(exc)}

        def vast_key() -> str:
            user = self.vast.user()
            return f"credit ${float(user.get('credit') or 0):.2f}"

        def hf() -> str:
            if not self.settings.hf_token:
                raise CheckFailed("HF_TOKEN is not set in .env")
            return f"Hugging Face user {self.token_check(self.settings.hf_token)}"

        def image() -> str:
            if not self.settings.gpu_image:
                return f"GPU_IMAGE unset: full setup on {hosts.BASE_IMAGE} (12-25 min boot)"
            self.image_check(self.settings.gpu_image)
            return self.settings.gpu_image

        def ssh_key() -> str:
            if not Path(self.access.key).is_file():
                raise CheckFailed(f"no SSH key at {self.access.key} (VAST_SSH_KEY)")
            missing = [n for n in hosts.UPLOADS if not (self.access.gpu_dir / n).is_file()]
            if missing:
                raise CheckFailed(f"gpu/ files missing from {self.access.gpu_dir}: {missing}")
            return "key and gpu/ files present"

        check("vast", vast_key)
        check("hf_token", hf)
        check("image", image)
        check("ssh", ssh_key)
        self.checks, self.checks_at = checks, now

    def checks_ok(self) -> tuple[bool, str]:
        failed = [f"{name}: {c['detail']}" for name, c in self.checks.items() if not c["ok"]]
        return (not failed, "; ".join(failed))

    def reconcile(self) -> None:
        """Make the account and gpu_sessions agree, once, at startup.

        Our running instance is adopted (rented by this manager before a
        restart, or by rent.py); one more running instance, or one stopped or
        exited, is destroyed. An open session with no instance is closed.
        """
        try:
            ours = [i for i in self.vast.instances() if i.get("label") == LABEL]
        except VastError as exc:
            log.error("cannot list instances at startup (%s); will retry", exc)
            return
        self.reconciled = True
        row = self.store.open()
        keep = None
        if row is not None and row.instance_id is not None:
            keep = next((i for i in ours if int(i["id"]) == int(row.instance_id)), None)
        if keep is None:
            keep = next((i for i in ours if i.get("actual_status") == "running"), None)
            if row is not None:
                self.store.close(row.id, "ended" if row.instance_id else "failed",
                                 "the instance was no longer on the account at startup")
                row = None
            if keep is not None:
                session_id = self.store.start(
                    "adopted", state="booting", instance_id=int(keep["id"]),
                    gpu_name=keep.get("gpu_name"), dph=keep.get("dph_total"),
                    contract_at=self.clock(), detail="adopted at startup",
                )
                log.warning("adopted running instance %s (session %s)", keep["id"], session_id)
                row = self.store.open()
        for instance in ours:
            if keep is None or int(instance["id"]) != int(keep["id"]):
                log.warning("destroying instance %s (%s) left on the account",
                            instance["id"], instance.get("actual_status"))
                self._destroy_quietly(int(instance["id"]))
        if row is None:
            return
        if row.state == "releasing":
            self.release = Release("ended", "released before the manager restarted", self.clock() + RELEASE_DEADLINE)
        elif row.state in ("booting", "ready"):
            self.boot = Boot(deadline=self.clock() + BOOT_DEADLINE)
            if row.state == "ready":
                self.store.update(row.id, state="booting", detail="reconnecting after a manager restart")

    def shutdown(self) -> None:
        """Destroy whatever is rented and wait to see it gone: nothing is left billing."""
        with self.lock:
            if self.tunnel is not None:
                self.tunnel.stop()
                self.tunnel = None
            row = self.store.open()
            if row is None:
                return
            if row.instance_id is None:
                self.store.close(row.id, "failed", "the manager stopped while renting")
                return
            log.warning("manager stopping: destroying instance %s", row.instance_id)
            deadline = time.monotonic() + 45
            while True:
                gone = self._destroy_and_check(int(row.instance_id))
                if gone or time.monotonic() > deadline:
                    break
                time.sleep(5)
            self.store.close(row.id, "ended", "the manager stopped" if gone
                             else "the manager stopped; vast.ai still listed the instance: check the account",
                             credit_after=self._credit())

    # --- the loop -----------------------------------------------------------------------

    def tick(self) -> None:
        now = self.clock()
        every = CHECKS_EVERY if self.checks_ok()[0] else CHECKS_RETRY
        if self.checks_at is None or now - self.checks_at >= every:
            self.run_checks()
        if not self.reconciled:
            # Nothing is rented before the account and gpu_sessions agree
            if self.reconcile_at is None or now - self.reconcile_at >= CHECKS_RETRY:
                self.reconcile_at = now
                with self.lock:
                    self.reconcile()
            if not self.reconciled:
                self.decision = Decision("collect", "cannot read the vast.ai account yet: "
                                                    + (self.checks_ok()[1] or "retrying"))
                return
        self.refresh_offers_if_watched(now)
        with self.lock:
            row = self.store.open()
            demand = self.store.demand()
            if row is not None and row.state == "ready" and demand.waiting:
                self.store.busy(row.id)
                row = self.store.open()
            decision = decide(
                demand, as_policy_session(row), now, self.rules,
                spent_today=self.store.spent_today(),
                run_now=self.run_now.is_set(), release_now=self.release_now.is_set(),
            )
            if row is None:
                decision = self._limit_auto(decision, now)
            self.decision = decision
            if row is None:
                self.settle_credit(now)
                self.release_now.clear()
                self.run_now.clear()  # used now, or refused with the reason shown
                if decision.action == RENT:
                    result = self.rent(decision.started_by or "auto", reason=decision.reason)
                    if not result["ok"]:
                        self.next_auto_at = now + AUTO_RETRY
                        self.decision = Decision("collect", f"could not rent: {result['error']}; "
                                                            f"trying again in {AUTO_RETRY.seconds} s")
                return
            self.run_now.clear()
            if row.state == "ready" and decision.action == APPLY_SUGGESTIONS:
                # The work they send keeps the GPU busy; if none could be applied,
                # nothing is due any more and the next tick releases as usual
                applied = self.store.apply_suggestions()
                self.decision = Decision(APPLY_SUGGESTIONS, f"{decision.reason}: {applied} applied")
                if applied:
                    self.store.busy(row.id)
                return
            if row.state in ("booting", "ready") and decision.action == RELEASE:
                # A Release now that was confirmed while work waited holds that work back
                hold = self.release_now.is_set() and self.release_holds
                self.release_now.clear()
                self.release_holds = False
                self.begin_release(row, "ended", decision.reason, hold=hold)
            elif row.state == "booting":
                self.boot_step(row, now)
            elif row.state == "ready":
                self.watch_ready(row, now)
            elif row.state == "releasing":
                self.release_step(row, now)

    def _limit_auto(self, decision: Decision, now: datetime) -> Decision:
        """Renting stops when a check fails; automatic renting also after rentals
        keep failing, and for a moment after one found nothing to rent."""
        if decision.action != RENT:
            return decision
        ok, why = self.checks_ok()
        if not ok:
            return Decision("collect", f"cannot rent: {why}")
        if decision.started_by == "auto":
            if self.failed_in_a_row >= MAX_FAILED_IN_A_ROW:
                return Decision("collect", f"{self.failed_in_a_row} rentals in a row failed to boot: "
                                           "Run now or Choose a card to try again")
            if self.next_auto_at is not None and now < self.next_auto_at:
                return self.decision
        return decision

    # --- renting ------------------------------------------------------------------------

    def rent(self, started_by: str, *, offer_id: int | None = None, fallback: bool = True,
             reason: str = "") -> dict:
        """Create an instance and open a booting session for it.

        offer_id given (Choose a card): that offer, then, with fallback, the best
        cached offer of the same card within 5% of its price. Otherwise the best
        fresh offers, up to AUTO_CANDIDATES. Returns what happened, for the API.
        """
        with self.lock:
            requested = self.clock()
            if self.store.open() is not None:
                return {"ok": False, "status": 409, "error": "a GPU session is already open"}
            if offer_id is None:
                try:
                    candidates = self.search_offers()[:AUTO_CANDIDATES]
                except VastError as exc:
                    self.decision = Decision("collect", f"cannot list offers: {exc}")
                    return {"ok": False, "status": 502, "error": str(exc)}
                if not candidates:
                    self.decision = Decision("collect", "no suitable offer right now")
                    return {"ok": False, "status": 503, "error": "no suitable offer right now"}
            else:
                chosen = self.cached_offer(offer_id)
                if chosen is None:
                    return {"ok": False, "status": 410, "error": f"offer {offer_id} is gone, or not in the list"}
                ok, why = self.checks_ok()
                if not ok:
                    return {"ok": False, "status": 409, "error": f"cannot rent: {why}"}
                candidates = [chosen]
            session_id = self.store.start(started_by, requested_at=requested, offer_id=int(candidates[0]["id"]),
                                          gpu_name=candidates[0].get("gpu_name"), detail=reason or "renting")
            attempts = gone = 0
            tried: set[int] = set()
            offer = candidates[0]
            queue = list(candidates)
            while queue:
                offer = queue.pop(0)
                tried.add(int(offer["id"]))
                attempts += 1
                try:
                    instance_id = self.vast.create(int(offer["id"]), self.payload)
                except OfferGone as exc:
                    gone += 1
                    self.cache.gone.setdefault(int(offer["id"]), self.clock())
                    log.info("%s", exc)
                    if offer_id is not None and fallback and not queue:
                        alternative = offerlist.same_card(offer, self.cache.offers, exclude=tried | set(self.cache.gone))
                        if alternative is not None:
                            queue.append(alternative)
                    continue
                except VastError as exc:
                    self.store.close(session_id, "failed", f"create failed: {exc}",
                                     create_attempts=attempts, offers_gone=gone)
                    return {"ok": False, "status": 502, "error": str(exc)}
                contract_at = self.clock()
                self.store.update(
                    session_id, state="booting", instance_id=instance_id, offer_id=int(offer["id"]),
                    gpu_name=offer.get("gpu_name"), dph=offer.get("dph_total"), contract_at=contract_at,
                    create_attempts=attempts, offers_gone=gone, credit_before=self._credit(),
                    detail=f"contract {instance_id}: starting",
                )
                self.boot = Boot(deadline=contract_at + BOOT_DEADLINE)
                self.health_ok_at = None
                seconds = (contract_at - requested).total_seconds()
                log.info("rented offer %s as instance %s (%s, $%s/h) in %.1f s, %d attempt(s)",
                         offer["id"], instance_id, offer.get("gpu_name"), offer.get("dph_total"), seconds, attempts)
                return {"ok": True, "status": 201, "session_id": str(session_id), "instance_id": instance_id,
                        "offer": offer, "seconds_to_contract": round(seconds, 2),
                        "attempts": attempts, "gone": gone}
            self.store.close(session_id, "failed", "every offer tried was gone",
                             create_attempts=attempts, offers_gone=gone)
            return {"ok": False, "status": 410, "error": "the offer was gone" + (
                ", and no fallback within 5%" if offer_id is not None and fallback else ""),
                "attempts": attempts, "gone": gone}

    # --- booting ------------------------------------------------------------------------

    def boot_step(self, row, now: datetime) -> None:
        boot = self.boot or Boot(deadline=now + BOOT_DEADLINE)
        self.boot = boot
        if boot.deadline and now >= boot.deadline:
            return self.fail(row, f"not ready within {int(BOOT_DEADLINE.total_seconds() // 60)} min of the contract")
        if boot.step == "running":
            try:
                instance = self.vast.instance(int(row.instance_id))
            except VastError as exc:
                self.store.update(row.id, detail=f"waiting for vast.ai: {exc}")
                return
            if instance is None:
                return self.fail(row, "the instance vanished from the account")
            if instance.get("intended_status") == "stopped":
                return self.fail(row, f"queued instead of started: {instance.get('status_msg')}")
            if instance.get("actual_status") != "running":
                status = f"{instance.get('actual_status')}: {instance.get('status_msg') or ''}".strip()
                self.store.update(row.id, detail=f"starting ({status[:120]})")
                return
            boot.addresses = hosts.ssh_addresses(instance)
            boot.step = "ssh"
            self.store.update(row.id, detail="running; waiting for SSH")
        if boot.step == "ssh":
            for host_, port in boot.addresses:
                if hosts.answers(self.access, host_, port, self.runner):
                    self.store.update(row.id, host=host_, port=port, detail="SSH answers; uploading gpu/")
                    boot.step = "prepare"
                    return
            return
        if boot.step == "prepare":
            already = self.runner(self.access.ssh(row.host, row.port, "tmux has-session -t gpu"),
                                  check=False, timeout=40).returncode == 0
            if not already:
                try:
                    hosts.prepare(self.access, row.host, row.port, self.settings.hf_token or "",
                                  "weights" if self.settings.gpu_image else "all", self.runner)
                except Exception as exc:  # scp or ssh failed: tried again next tick
                    self.store.update(row.id, detail=f"upload failed, retrying: {str(exc)[:200]}")
                    return
            boot.step = "tunnel"
            self.store.update(row.id, detail="setup started: downloading the weights, then loading the models")
        if boot.step == "tunnel":
            if self.tunnel is not None:
                self.tunnel.stop()
            self.tunnel = self.tunnel_factory(self.access, row.host, row.port)
            boot.step = "health"
            return
        if boot.step == "health":
            reply = self.health()
            if reply and reply.get("ready"):
                self.health_ok_at = now
                self.store.update(row.id, state="ready", ready_at=now, last_busy_at=now,
                                  detail=f"ready: {reply.get('gpu')}, {reply.get('detail', '')}")
                self.boot = None
                self.failed_in_a_row = 0
                log.info("GPU ready: %s", reply.get("gpu"))
                return
            if boot.setup_checked_at is None or now - boot.setup_checked_at >= SETUP_LOG_EVERY:
                boot.setup_checked_at = now
                setup = hosts.setup_log(self.access, row.host, row.port, self.runner)
                if "GPU_EXIT" in setup:
                    return self.fail(row, f"setup or the server stopped: {setup.splitlines()[-1][:200]}")
                last = (setup.splitlines() or ["starting"])[-1]
                self.store.update(row.id, detail=f"booting: {(reply or {}).get('detail') or last}"[:300])

    # --- ready and releasing ----------------------------------------------------------------

    def watch_ready(self, row, now: datetime) -> None:
        if self.tunnel is None and row.host:
            self.tunnel = self.tunnel_factory(self.access, row.host, row.port)
        if self.health_at is not None and now - self.health_at < HEALTH_EVERY:
            return
        self.health_at = now
        reply = self.health()
        if reply and reply.get("ready"):
            self.health_ok_at = now
            return
        if self.health_ok_at is None:
            self.health_ok_at = now
        if now - self.health_ok_at >= HEALTH_GRACE:
            self.fail(row, "the GPU server stopped answering for 2 min")

    def fail(self, row, reason: str) -> None:
        log.error("session %s failed: %s", row.id, reason)
        self.failed_in_a_row += 1
        self.begin_release(row, "failed", reason)

    def begin_release(self, row, final_state: str, reason: str, *, hold: bool = False) -> None:
        if self.tunnel is not None:
            self.tunnel.stop()
            self.tunnel = None
        self.boot = None
        if hold:
            reason += ", holding the waiting jobs back"
        self.release = Release(final_state, reason, self.clock() + RELEASE_DEADLINE)
        self.store.update(row.id, state="releasing", detail=f"releasing: {reason}", holds_waiting_work=hold)
        self.release_step(self.store.open(), self.clock())

    def release_step(self, row, now: datetime) -> None:
        release = self.release or Release("ended", "released", now + RELEASE_DEADLINE)
        self.release = release
        if release.destroyed_at is None or now - release.destroyed_at >= timedelta(seconds=30):
            release.destroyed_at = now
            if self._destroy_and_check(int(row.instance_id)):
                return self._closed(row, release)
        elif self._gone(int(row.instance_id)):
            return self._closed(row, release)
        if now >= release.deadline:
            self.store.update(row.id, detail=f"vast.ai still lists instance {row.instance_id} after "
                                             f"{int(RELEASE_DEADLINE.total_seconds() // 60)} min: check the account")

    def _closed(self, row, release: Release) -> None:
        self.store.close(row.id, release.final_state, release.reason, credit_after=self._credit())
        log.info("session %s %s: %s", row.id, release.final_state, release.reason)
        if release.final_state == "failed" and row.offer_id is not None:
            machine = next((o.get("machine_id") for o in self.cache.offers if o["id"] == row.offer_id), None)
            if machine is not None:
                self.bad_machines.add(int(machine))
        self.release = None

    def _destroy_and_check(self, instance_id: int) -> bool:
        self._destroy_quietly(instance_id)
        return self._gone(instance_id)

    def _destroy_quietly(self, instance_id: int) -> None:
        try:
            self.vast.destroy(instance_id)
        except VastError as exc:
            log.warning("destroy %s: %s", instance_id, exc)

    def _gone(self, instance_id: int) -> bool:
        try:
            return all(int(i["id"]) != instance_id for i in self.vast.instances())
        except VastError:
            return False

    def settle_credit(self, now: datetime) -> None:
        """Lower the last session's credit_after as its late charges land. Only lower:
        a rise is a top-up, not a refund of the session."""
        if self.settle_at is not None and now - self.settle_at < SETTLE_EVERY:
            return
        self.settle_at = now
        row = self.store.settling(SETTLE_WINDOW)
        if row is None:
            return
        credit = self._credit()
        # A hundredth of a cent: the stored numeric and the API's float differ in the last digits
        if credit is not None and credit < float(row.credit_after) - SETTLE_STEP:
            log.info("session %s: credit settled at $%.4f (was $%.4f)",
                     row.id, credit, float(row.credit_after))
            self.store.update(row.id, credit_after=credit)

    def _credit(self) -> float | None:
        try:
            return float(self.vast.user().get("credit"))
        except (VastError, TypeError, ValueError):
            return None

    # --- offers ---------------------------------------------------------------------------

    def search_offers(self) -> list[dict]:
        """Fresh offers, ranked. The cache keeps what vanished since, marked gone, for a minute."""
        rows = self.vast.search_offers(offerlist.OFFER_QUERY, storage_gb=offerlist.DISK_GB)
        ranked = [o for o in offerlist.rank(rows, max_dph=self.settings.gpu_max_dph)
                  if int(o.get("machine_id") or -1) not in self.bad_machines]
        with self.offers_lock:
            now = self.clock()
            current = {int(o["id"]) for o in ranked}
            for offer in self.cache.offers:
                if int(offer["id"]) not in current:
                    self.cache.gone.setdefault(int(offer["id"]), now)
            self.cache.gone = {k: v for k, v in self.cache.gone.items() if now - v < GONE_SHOWN}
            vanished = [o for o in self.cache.offers
                        if int(o["id"]) not in current and int(o["id"]) in self.cache.gone]
            self.cache.offers = ranked + vanished
            self.cache.fetched_at, self.cache.error = now, None
        return [o for o in ranked if int(o["id"]) not in self.cache.gone]

    def cached_offer(self, offer_id: int) -> dict | None:
        with self.offers_lock:
            return next((o for o in self.cache.offers
                         if int(o["id"]) == offer_id and offer_id not in self.cache.gone), None)

    def refresh_offers_if_watched(self, now: datetime) -> None:
        watched = self.cache.interest_at is not None and now - self.cache.interest_at < OFFERS_INTEREST
        stale = self.cache.fetched_at is None or now - self.cache.fetched_at >= OFFERS_EVERY
        if watched and stale:
            try:
                self.search_offers()
            except VastError as exc:
                self.cache.error = str(exc)

    def offers_view(self) -> dict:
        """The list for Choose a card. Asking for it keeps it fresh for 30 s."""
        self.cache.interest_at = self.clock()
        self.refresh_offers_if_watched(self.cache.interest_at)
        with self.offers_lock:
            # Measured after the refresh, which may just have happened
            age = None if self.cache.fetched_at is None else max(
                0.0, (self.clock() - self.cache.fetched_at).total_seconds())
            offers = [dict(o, gone=int(o["id"]) in self.cache.gone) for o in self.cache.offers]
        return {"offers": offers, "age_seconds": age, "error": self.cache.error,
                "checks_ok": self.checks_ok()[0], "checks": self.checks}

    # --- state for the dashboard ---------------------------------------------------------------

    def state_view(self) -> dict:
        row = self.store.open()
        ok, why = self.checks_ok()
        session = None
        if row is not None:
            session = {k: (v.isoformat() if isinstance(v, datetime) else
                           float(v) if k in ("dph", "credit_before", "credit_after") and v is not None else
                           str(v) if k == "id" else v)
                       for k, v in row._mapping.items()}
            session["boot_step"] = self.boot.step if self.boot else None
        return {
            "action": self.decision.action, "reason": self.decision.reason,
            "session": session, "checks": self.checks, "checks_ok": ok, "checks_problem": why,
            "image": self.image, "failed_in_a_row": self.failed_in_a_row,
            "tunnel_restarts": getattr(self.tunnel, "restarts", 0),
            "caps": {"max_dph": self.settings.gpu_max_dph, "daily_budget_usd": self.settings.gpu_daily_budget_usd,
                     "max_session_hours": self.settings.gpu_max_session_hours},
            "rules": {"batch_start": self.rules.batch_start, "idle_minutes": self.rules.idle_minutes,
                      "gate_grace_minutes": self.rules.gate_grace_minutes,
                      "batch_max_wait_minutes": self.rules.batch_max_wait_minutes},
        }


def run_forever(manager: Manager, stop: threading.Event, every: float = 2.0) -> None:
    manager.startup()
    while not stop.is_set():
        try:
            manager.tick()
        except Exception:
            # e.g. the database or vast.ai is down for a moment: never let one pass end the loop
            log.exception("manager tick failed; trying again")
        stop.wait(every)
    manager.shutdown()
