"""When to rent and when to release: one pure function, no I/O.

The manager reads demand and its session from the database, asks decide(),
and does what it says. Everything that makes the decision is an argument, so
the tests are tables of situations and the answers expected.

The phases (decision 0007):
- collecting: nothing rented; prompts that need the GPU wait until
  GPU_BATCH_START of them do, or Run now is pressed, or one has waited
  GPU_BATCH_MAX_WAIT_MINUTES (when set);
- renting and booting: hold;
- running: new prompts join at once (overfill: the gpu-worker claims them);
- releasing: after GPU_IDLE_MINUTES with nothing for the GPU, or
  GPU_GATE_GRACE_MINUTES when only gates wait (a reviewer may be about to send
  more work), or Release now; then back to collecting. When only gates wait
  and some of them hold a judge's suggestion nobody has decided on (suggest
  mode, decision 0012), the grace ends by applying those instead: the work they
  send keeps the rental busy.

A Release now confirmed while jobs use or wait for the GPU holds them back:
they count as `held`, and rent nothing by themselves. Run now, Choose a card,
or new GPU work (a new prompt, a gate accept) rents, and they run on it.

Caps are optional and unset by default. When one is set and reached, automatic
renting stops and the reason says so; Run now and Choose a card go past it.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta

COLLECT, RENT, HOLD, RELEASE = "collect", "rent", "hold", "release"
APPLY_SUGGESTIONS = "apply_suggestions"
OPEN = ("renting", "booting", "ready", "releasing")


@dataclass(frozen=True)
class Demand:
    """What waits for the GPU, read at one moment."""

    waiting: int  # jobs, or a kit's parts, with a GPU task queued or running
    at_gate: int = 0  # jobs whose next GPU task waits on a reviewer
    oldest_wait: timedelta | None = None  # how long the oldest queued GPU task has waited (held ones aside)
    held: int = 0  # of `waiting`, jobs held back by a release: they run on the next GPU, but rent none
    suggestions_due: int = 0  # gates holding a confident judge's suggestion in suggest mode


@dataclass(frozen=True)
class Session:
    """The open session, as the policy needs it."""

    state: str
    started_by: str
    contract_at: datetime | None = None
    ready_at: datetime | None = None
    last_busy_at: datetime | None = None


@dataclass(frozen=True)
class Rules:
    batch_start: int = 1
    idle_minutes: int = 10
    gate_grace_minutes: int = 15
    batch_max_wait_minutes: int | None = None
    daily_budget_usd: float | None = None
    max_session_hours: float | None = None

    @classmethod
    def from_settings(cls, settings) -> Rules:
        return cls(
            batch_start=settings.gpu_batch_start, idle_minutes=settings.gpu_idle_minutes,
            gate_grace_minutes=settings.gpu_gate_grace_minutes,
            batch_max_wait_minutes=settings.gpu_batch_max_wait_minutes,
            daily_budget_usd=settings.gpu_daily_budget_usd,
            max_session_hours=settings.gpu_max_session_hours,
        )


@dataclass(frozen=True)
class Decision:
    action: str  # collect, rent, hold, release or apply_suggestions
    reason: str  # one sentence for the dashboard
    started_by: str | None = None  # for rent: auto or run_now


def decide(
    demand: Demand, session: Session | None, now: datetime, rules: Rules, *,
    spent_today: float = 0.0, run_now: bool = False, release_now: bool = False,
) -> Decision:
    if session is None or session.state not in OPEN:
        return _collecting(demand, rules, spent_today, run_now)
    if release_now:
        return Decision(RELEASE, "Release now was pressed")
    if session.state == "releasing":
        return Decision(HOLD, "releasing: waiting for vast.ai to confirm the instance is gone")
    if session.state in ("renting", "booting"):
        return Decision(HOLD, f"{session.state}: the GPU is not ready yet")
    return _running(demand, session, now, rules)


def _collecting(demand: Demand, rules: Rules, spent_today: float, run_now: bool) -> Decision:
    if run_now:
        return Decision(RENT, "Run now was pressed", started_by="run_now")
    # Held jobs (a release held them back) run on the next GPU but rent none
    fresh = demand.waiting - demand.held
    held = (f"; {demand.held} held since Release now (Run now, Choose a card or new work rents)"
            if demand.held else "")
    count = f"{fresh} of {rules.batch_start} waiting{held}"
    if fresh == 0:
        return Decision(COLLECT, f"{demand.held} job(s) held since Release now: Run now, Choose a card "
                                 "or new work rents" if demand.held else "nothing waits for the GPU")
    if rules.daily_budget_usd is not None and spent_today >= rules.daily_budget_usd:
        return Decision(COLLECT, f"{count}, but today's GPU spend ${spent_today:.2f} reached "
                                 f"GPU_DAILY_BUDGET_USD (${rules.daily_budget_usd:.2f}): Run now rents anyway")
    if fresh >= rules.batch_start:
        return Decision(RENT, f"{count}: renting", started_by="auto")
    if (rules.batch_max_wait_minutes is not None and demand.oldest_wait is not None
            and demand.oldest_wait >= timedelta(minutes=rules.batch_max_wait_minutes)):
        return Decision(RENT, f"{count}, and one has waited {_minutes(demand.oldest_wait)} "
                              f"(GPU_BATCH_MAX_WAIT_MINUTES): renting", started_by="auto")
    return Decision(COLLECT, f"{count}: collecting")


def _running(demand: Demand, session: Session, now: datetime, rules: Rules) -> Decision:
    if (rules.max_session_hours is not None and session.started_by == "auto"
            and session.contract_at is not None
            and now - session.contract_at >= timedelta(hours=rules.max_session_hours)):
        return Decision(RELEASE, f"up {_minutes(now - session.contract_at)}: GPU_MAX_SESSION_HOURS "
                                 f"({rules.max_session_hours:g} h) reached")
    if demand.waiting:
        return Decision(HOLD, f"working: {demand.waiting} job(s) on the GPU or waiting for it")
    idle = now - (session.last_busy_at or session.ready_at or now)
    if demand.at_gate:
        limit = timedelta(minutes=rules.gate_grace_minutes)
        if idle >= limit and demand.suggestions_due:
            return Decision(APPLY_SUGGESTIONS, f"only gates waited for {_minutes(idle)}: applying "
                                               f"{demand.suggestions_due} judge suggestion(s) nobody decided on")
        if idle >= limit:
            return Decision(RELEASE, f"only gates waited for {_minutes(idle)} (GPU_GATE_GRACE_MINUTES)")
        return Decision(HOLD, f"{demand.at_gate} job(s) at a gate: holding {_count(idle)} of "
                              f"{rules.gate_grace_minutes} min for the reviewer")
    limit = timedelta(minutes=rules.idle_minutes)
    if idle >= limit:
        return Decision(RELEASE, f"idle for {_minutes(idle)} (GPU_IDLE_MINUTES)")
    return Decision(HOLD, f"idle {_count(idle)} of {rules.idle_minutes} min")


def _count(delta: timedelta) -> int:
    return max(0, round(delta.total_seconds() / 60))


def _minutes(delta: timedelta) -> str:
    return f"{_count(delta)} min"
