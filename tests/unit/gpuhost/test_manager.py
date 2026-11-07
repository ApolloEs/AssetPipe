"""The gpu-manager's loop against a fake vast.ai, a fake host and a fake clock.

No database: FakeStore keeps gpu_sessions rows in memory with the same rules
(one open session; ended and failed set ended_at). The real store's SQL is
tested against Postgres in tests/integration/test_gpu_sessions.py.
"""

from __future__ import annotations

import subprocess
import uuid
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace

import pytest

from assetpipe.config import load_settings
from assetpipe.gpuhost import host as hosts
from assetpipe.gpuhost.manager import BOOT_DEADLINE, HEALTH_GRACE, Manager
from assetpipe.gpuhost.policy import OPEN, Demand
from assetpipe.gpuhost.vast import LABEL, OfferGone

START = datetime(2026, 10, 26, 12, 0, tzinfo=UTC)


class Clock:
    def __init__(self) -> None:
        self.now = START

    def __call__(self) -> datetime:
        return self.now

    def advance(self, **delta: float) -> None:
        self.now += timedelta(**delta)


@dataclass
class Row:
    id: uuid.UUID
    started_by: str
    state: str = "renting"
    offer_id: int | None = None
    instance_id: int | None = None
    gpu_name: str | None = None
    dph: float | None = None
    host: str | None = None
    port: int | None = None
    detail: str | None = None
    end_reason: str | None = None
    create_attempts: int = 0
    offers_gone: int = 0
    credit_before: float | None = None
    credit_after: float | None = None
    requested_at: datetime | None = None
    contract_at: datetime | None = None
    ready_at: datetime | None = None
    last_busy_at: datetime | None = None
    ended_at: datetime | None = None
    holds_waiting_work: bool = False

    @property
    def _mapping(self) -> dict:
        return dict(self.__dict__)


@dataclass
class FakeStore:
    clock: Clock
    demand_now: Demand = field(default_factory=lambda: Demand(0))
    rows: list[Row] = field(default_factory=list)
    suggestions: int = 0  # applied by apply_suggestions, once

    def demand(self) -> Demand:
        return self.demand_now

    def apply_suggestions(self) -> int:
        applied, self.suggestions = self.suggestions, 0
        if applied:  # the work they sent: a mesh task waits for the GPU
            self.demand_now = Demand(1)
        return applied

    def open(self) -> Row | None:
        found = [r for r in self.rows if r.state in OPEN]
        assert len(found) <= 1, "two open sessions"
        return replace(found[0]) if found else None

    def start(self, started_by: str, **fields) -> uuid.UUID:
        assert self.open() is None, "the unique index refuses a second open session"
        row = Row(uuid.uuid4(), started_by, requested_at=fields.pop("requested_at", self.clock()), **fields)
        self.rows.append(row)
        return row.id

    def _row(self, session_id) -> Row:
        return next(r for r in self.rows if r.id == session_id)

    def update(self, session_id, **fields) -> None:
        row = self._row(session_id)
        for k, v in fields.items():
            setattr(row, k, v)

    def busy(self, session_id) -> None:
        self._row(session_id).last_busy_at = self.clock()

    def close(self, session_id, state, reason, **fields) -> None:
        self.update(session_id, **fields)
        self.update(session_id, state=state, end_reason=reason, ended_at=self.clock())

    def spent_today(self) -> float:
        return 0.0

    def settling(self, window: timedelta) -> Row | None:
        if not self.rows or self.rows[-1].ended_at is None or self.rows[-1].credit_after is None:
            return None
        last = self.rows[-1]  # rows are in the order requested
        return replace(last) if self.clock() - last.ended_at < window else None


class FakeVast:
    """Offers, contracts and instances in memory; `gone` offers are taken by someone else."""

    def __init__(self, offers: list[dict], *, gone: set[int] = frozenset()) -> None:
        self.offers, self.gone = offers, set(gone)
        self.listed: dict[int, dict] = {}  # instance id -> instance
        self.created: list[int] = []
        self.destroyed: list[int] = []
        self.next_id = 100
        self.destroy_works = True

    def search_offers(self, query, *, storage_gb, order="dph_total"):
        return [o for o in self.offers if o["id"] not in self.gone]

    def create(self, offer_id, payload):
        self.created.append(offer_id)
        if offer_id in self.gone:
            raise OfferGone(f"offer {offer_id} is no longer available")
        self.next_id += 1
        offer = next(o for o in self.offers if o["id"] == offer_id)
        self.listed[self.next_id] = {
            "id": self.next_id, "label": LABEL, "actual_status": "loading", "intended_status": "running",
            "gpu_name": offer["gpu_name"], "dph_total": offer["dph_total"],
            "public_ipaddr": "10.0.0.1", "ports": {"22/tcp": [{"HostPort": "2222"}]},
        }
        return self.next_id

    def start(self, instance_id: int) -> None:
        self.listed[instance_id]["actual_status"] = "running"

    def instance(self, instance_id):
        return self.listed.get(instance_id)

    def instances(self):
        return list(self.listed.values())

    def destroy(self, instance_id):
        self.destroyed.append(instance_id)
        if self.destroy_works:
            self.listed.pop(instance_id, None)

    credit = 8.0

    def user(self):
        return {"credit": self.credit}


def offer(id: int, dph: float, gpu: str = "RTX 3090") -> dict:
    return {"id": id, "machine_id": id * 10, "dph_total": dph, "compute_cap": 860, "gpu_name": gpu,
            "inet_down": 900, "inet_down_cost": 0.001, "reliability": 0.995, "cpu_ram": 65536}


class FakeHost:
    """The runner for ssh/scp: records commands; `ssh_ok` decides whether sshd answers."""

    def __init__(self) -> None:
        self.ssh_ok = True
        self.tmux_running = False
        self.commands: list[list[str]] = []

    def __call__(self, cmd, *, input=None, check=True, timeout=None):
        self.commands.append(list(cmd))
        joined = " ".join(cmd)
        if cmd[0] == "ssh" and not self.ssh_ok:
            return subprocess.CompletedProcess(cmd, 255, b"", b"")
        if "tmux has-session" in joined:
            return subprocess.CompletedProcess(cmd, 0 if self.tmux_running else 1, b"", b"")
        if "tmux new-session" in joined:
            self.tmux_running = True
        return subprocess.CompletedProcess(cmd, 0, b"=== weights: start", b"")


class FakeTunnel:
    def __init__(self) -> None:
        self.stopped = False
        self.restarts = 0

    def stop(self) -> None:
        self.stopped = True


@pytest.fixture
def rig(tmp_path: Path):
    clock = Clock()
    store = FakeStore(clock)
    vast = FakeVast([offer(1, 0.30), offer(2, 0.31), offer(3, 0.40, "RTX 4090")])
    host = FakeHost()
    health = SimpleNamespace(reply=None)
    tunnels: list[FakeTunnel] = []
    gpu = tmp_path / "gpu"
    gpu.mkdir()
    for name in hosts.UPLOADS:
        (gpu / name).write_text("x")
    key = tmp_path / "key"
    key.write_text("k")
    settings = load_settings({"DATABASE_URL": "postgresql://x", "HF_TOKEN": "hf_x",
                              "GPU_IMAGE": "someone/assetpipe-gpu:abc"})
    access = hosts.Access(key=key, state_dir=tmp_path / "state", gpu_dir=gpu)

    def tunnel_factory(access, h, p):
        tunnels.append(FakeTunnel())
        return tunnels[-1]

    manager = Manager(settings, store, vast, access, clock=clock, health=lambda: health.reply,
                      runner=host, tunnel_factory=tunnel_factory,
                      token_check=lambda token: "someone", image_check=lambda image: None)
    manager.startup()
    return SimpleNamespace(m=manager, clock=clock, store=store, vast=vast, host=host, health=health,
                           tunnels=tunnels)


def boot_to_ready(rig) -> None:
    """Tick until ready: the instance starts, SSH answers, setup starts, the server answers."""
    rig.m.tick()  # renting -> booting, instance loading
    instance_id = rig.store.open().instance_id
    rig.m.tick()  # still loading
    rig.vast.start(instance_id)
    for _ in range(4):  # running -> ssh -> prepare -> tunnel
        rig.m.tick()
    rig.health.reply = {"ready": True, "gpu": "RTX 3090", "detail": "ready after 291s"}
    rig.m.tick()
    assert rig.store.open().state == "ready"


def test_nothing_is_rented_while_nothing_waits(rig) -> None:
    rig.m.tick()
    assert rig.vast.created == [] and rig.store.open() is None
    assert rig.m.decision.reason == "nothing waits for the GPU"


def test_a_waiting_prompt_rents_the_best_offer_boots_and_then_releases_when_idle(rig) -> None:
    rig.store.demand_now = Demand(1)
    boot_to_ready(rig)
    row = rig.store.open()
    assert rig.vast.created == [1] and row.started_by == "auto"
    assert row.dph == 0.30 and row.host == "10.0.0.1" and row.port == 2222
    assert row.credit_before == 8.0
    # The token went up through stdin, never in a command line
    assert not any("hf_x" in " ".join(c) for c in rig.host.commands)
    assert any("setup.sh weights" in " ".join(c) for c in rig.host.commands)
    assert len(rig.tunnels) == 1

    rig.store.demand_now = Demand(0)
    rig.clock.advance(minutes=9)
    rig.m.tick()
    assert rig.store.open().state == "ready"
    rig.clock.advance(minutes=1)
    rig.m.tick()
    assert rig.store.open() is None
    ended = rig.store.rows[-1]
    assert ended.state == "ended" and "idle for 10 min" in ended.end_reason
    assert rig.vast.listed == {} and rig.tunnels[0].stopped


def test_work_arriving_while_ready_keeps_it_busy(rig) -> None:
    rig.store.demand_now = Demand(1)
    boot_to_ready(rig)
    rig.clock.advance(minutes=30)
    rig.m.tick()  # still working: the idle clock restarts
    rig.store.demand_now = Demand(0)
    rig.clock.advance(minutes=9)
    rig.m.tick()
    assert rig.store.open().state == "ready"


def test_a_gone_offer_falls_back_to_the_same_card_within_five_percent(rig) -> None:
    rig.m.offers_view()  # the list the user saw
    rig.vast.gone = {1}
    result = rig.m.rent("choose", offer_id=1, fallback=True)
    assert result["ok"] and result["offer"]["id"] == 2 and result["gone"] == 1
    row = rig.store.open()
    assert (row.create_attempts, row.offers_gone, row.started_by) == (2, 1, "choose")
    assert rig.vast.created == [1, 2]


def test_without_fallback_a_gone_offer_rents_nothing(rig) -> None:
    rig.m.offers_view()
    rig.vast.gone = {1}
    result = rig.m.rent("choose", offer_id=1, fallback=False)
    assert not result["ok"] and result["status"] == 410
    assert rig.vast.created == [1] and rig.store.open() is None
    assert rig.store.rows[-1].state == "failed"


def test_a_second_rent_is_refused_while_one_is_open(rig) -> None:
    rig.m.offers_view()
    assert rig.m.rent("choose", offer_id=1)["ok"]
    assert rig.m.rent("choose", offer_id=2)["status"] == 409


def test_run_now_rents_whatever_the_count(rig) -> None:
    rig.m.rules = replace(rig.m.rules, batch_start=5)
    rig.store.demand_now = Demand(1)
    rig.m.tick()
    assert rig.store.open() is None
    rig.m.run_now.set()
    rig.m.tick()
    assert rig.store.open().started_by == "run_now"


def test_a_boot_past_its_deadline_is_destroyed_and_fails(rig) -> None:
    rig.store.demand_now = Demand(1)
    rig.m.tick()
    instance_id = rig.store.open().instance_id
    rig.clock.advance(seconds=BOOT_DEADLINE.total_seconds())
    rig.m.tick()
    assert rig.store.open() is None
    failed = rig.store.rows[-1]
    assert failed.state == "failed" and "not ready within 40 min" in failed.end_reason
    assert instance_id in rig.vast.destroyed and rig.vast.listed == {}


def test_after_two_failed_boots_automatic_renting_stops(rig) -> None:
    rig.store.demand_now = Demand(1)
    for _ in range(2):
        rig.m.tick()
        rig.clock.advance(seconds=BOOT_DEADLINE.total_seconds())
        rig.m.tick()
    rig.m.tick()
    assert rig.store.open() is None and len(rig.vast.created) == 2
    assert "2 rentals in a row failed" in rig.m.decision.reason


def test_a_ready_server_that_goes_silent_is_released_as_failed(rig) -> None:
    rig.store.demand_now = Demand(1)
    boot_to_ready(rig)
    rig.health.reply = None
    rig.clock.advance(seconds=11)
    rig.m.tick()
    assert rig.store.open().state == "ready"  # within the grace
    rig.clock.advance(seconds=HEALTH_GRACE.total_seconds())
    rig.m.tick()
    assert rig.store.rows[-1].state == "failed"


def test_release_waits_until_vast_no_longer_lists_the_instance(rig) -> None:
    rig.store.demand_now = Demand(1)
    boot_to_ready(rig)
    rig.vast.destroy_works = False
    rig.m.release_now.set()
    rig.m.tick()
    assert rig.store.open().state == "releasing"
    rig.vast.destroy_works = True
    rig.clock.advance(seconds=31)
    rig.m.tick()
    assert rig.store.open() is None and rig.store.rows[-1].state == "ended"


def test_shutdown_destroys_what_it_rented(rig) -> None:
    rig.store.demand_now = Demand(1)
    boot_to_ready(rig)
    rig.m.shutdown()
    assert rig.vast.listed == {} and rig.store.rows[-1].end_reason == "the manager stopped"


def test_startup_adopts_a_running_instance_and_destroys_the_rest(rig) -> None:
    vast = rig.vast
    first = vast.create(1, {})
    vast.start(first)
    second = vast.create(2, {})
    vast.listed[second]["actual_status"] = "exited"
    rig.m.startup()
    row = rig.store.open()
    assert row.started_by == "adopted" and row.instance_id == first and row.state == "booting"
    assert second in vast.destroyed
    # It boots without starting setup a second time when it already runs
    rig.host.tmux_running = True
    for _ in range(3):
        rig.m.tick()
    assert not any("tmux new-session" in " ".join(c) for c in rig.host.commands)


def test_a_failed_check_blocks_renting_and_says_why(rig) -> None:
    rig.m.checks["hf_token"] = {"ok": False, "detail": "Hugging Face rejected HF_TOKEN (401)"}
    rig.store.demand_now = Demand(3)
    rig.m.tick()
    assert rig.vast.created == []
    assert "HF_TOKEN (401)" in rig.m.decision.reason
    assert rig.m.offers_view()["checks_ok"] is False


def test_nothing_is_rented_until_the_account_could_be_read(rig) -> None:
    from assetpipe.gpuhost.vast import VastError

    rig.m.reconciled = False
    listing = rig.vast.instances
    rig.vast.instances = lambda: (_ for _ in ()).throw(VastError("vast.ai unreachable"))
    rig.store.demand_now = Demand(2)
    rig.m.tick()
    assert rig.vast.created == [] and "cannot read the vast.ai account" in rig.m.decision.reason
    rig.vast.instances = listing
    rig.clock.advance(minutes=1)
    rig.m.tick()
    assert rig.vast.created == [1]


def test_a_release_confirmed_with_work_waiting_holds_it_back(rig) -> None:
    rig.store.demand_now = Demand(2)
    boot_to_ready(rig)
    rig.m.release_holds = True
    rig.m.release_now.set()
    rig.m.tick()  # releasing; the fake vast.ai destroys at once, so it ends in this tick
    released = rig.store.rows[-1]
    assert released.state == "ended" and released.holds_waiting_work
    assert "holding the waiting jobs back" in released.end_reason
    # The real store now reports the same jobs as held (hold_since): nothing is rented again
    rig.store.demand_now = Demand(2, held=2)
    rig.clock.advance(minutes=2)
    rig.m.tick()
    assert rig.store.open() is None and len(rig.vast.created) == 1
    assert "held since Release now" in rig.m.decision.reason


def test_a_plain_release_holds_nothing(rig) -> None:
    rig.store.demand_now = Demand(1)
    boot_to_ready(rig)
    rig.store.demand_now = Demand(0)
    rig.m.release_now.set()
    rig.m.tick()
    assert rig.store.rows[-1].holds_waiting_work is False


def test_the_credit_is_read_again_after_release_as_late_charges_land(rig) -> None:
    rig.store.demand_now = Demand(1)
    boot_to_ready(rig)
    rig.store.demand_now = Demand(0)
    rig.m.release_now.set()
    rig.m.tick()
    while rig.store.open() is not None:
        rig.m.tick()
    session = rig.store.rows[-1]
    assert session.credit_after == 8.0

    rig.vast.credit = 7.93  # vast.ai bills the last minutes after the release
    rig.clock.advance(minutes=1)
    rig.m.tick()
    assert session.credit_after == 7.93
    rig.vast.credit = 20.0  # a top-up is not a refund
    rig.clock.advance(minutes=1)
    rig.m.tick()
    assert session.credit_after == 7.93
    rig.vast.credit = 7.5  # past the window, a charge is not this session's to claim
    rig.clock.advance(minutes=31)
    rig.m.tick()
    assert session.credit_after == 7.93


def test_suggest_mode_keeps_the_gpu_working_instead_of_releasing(rig) -> None:
    """Only gates wait, one with a judge's suggestion: at the grace's end it is applied, not released."""
    rig.store.demand_now = Demand(1)
    boot_to_ready(rig)
    rig.store.demand_now = Demand(0, at_gate=1, suggestions_due=1)
    rig.store.suggestions = 1
    rig.clock.advance(minutes=15)
    rig.m.tick()
    assert rig.store.open().state == "ready"
    assert "applying 1 judge suggestion(s)" in rig.m.decision.reason and rig.m.decision.reason.endswith("1 applied")
    rig.m.tick()
    assert rig.store.open().state == "ready"  # the suggestion's work holds it


def test_a_suggestion_that_cannot_be_applied_lets_the_gpu_go(rig) -> None:
    rig.store.demand_now = Demand(1)
    boot_to_ready(rig)
    rig.store.demand_now = Demand(0, at_gate=1, suggestions_due=1)
    rig.clock.advance(minutes=15)
    rig.m.tick()  # nothing applied: apply_suggestions marked it waiting
    assert rig.m.decision.reason.endswith("0 applied")
    rig.store.demand_now = Demand(0, at_gate=1)
    rig.m.tick()
    assert rig.store.open() is None
