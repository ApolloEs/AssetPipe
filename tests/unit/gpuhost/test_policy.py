"""When to rent and release: gpuhost.policy.decide, as tables of situations."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

import pytest

from assetpipe.gpuhost.policy import (
    APPLY_SUGGESTIONS,
    COLLECT,
    HOLD,
    RELEASE,
    RENT,
    Demand,
    Rules,
    Session,
    decide,
)

NOW = datetime(2026, 10, 26, 12, 0, tzinfo=UTC)


def minutes(n: float) -> timedelta:
    return timedelta(minutes=n)


def ready(*, idle: float = 0, up: float = 30, by: str = "auto") -> Session:
    return Session("ready", by, contract_at=NOW - minutes(up), ready_at=NOW - minutes(up - 13),
                   last_busy_at=NOW - minutes(idle))


@pytest.mark.parametrize(
    ("demand", "rules", "kwargs", "action", "started_by", "said"),
    [
        (Demand(0), Rules(), {}, COLLECT, None, "nothing waits"),
        (Demand(1), Rules(), {}, RENT, "auto", "1 of 1 waiting"),
        (Demand(2), Rules(batch_start=5), {}, COLLECT, None, "2 of 5 waiting: collecting"),
        (Demand(5), Rules(batch_start=5), {}, RENT, "auto", "5 of 5"),
        (Demand(0), Rules(batch_start=5), {"run_now": True}, RENT, "run_now", "Run now"),
        (Demand(1), Rules(batch_start=5), {"run_now": True}, RENT, "run_now", "Run now"),
        # A lone prompt that has waited long enough
        (Demand(1, oldest_wait=minutes(31)), Rules(batch_start=5, batch_max_wait_minutes=30), {}, RENT, "auto", "waited 31 min"),
        (Demand(1, oldest_wait=minutes(29)), Rules(batch_start=5, batch_max_wait_minutes=30), {}, COLLECT, None, "collecting"),
        # Unset by default: no wait limit
        (Demand(1, oldest_wait=minutes(600)), Rules(batch_start=5), {}, COLLECT, None, "collecting"),
        # The daily budget stops automatic renting, and says so; Run now goes past it
        (Demand(3), Rules(daily_budget_usd=2.0), {"spent_today": 2.0}, COLLECT, None, "GPU_DAILY_BUDGET_USD"),
        (Demand(3), Rules(daily_budget_usd=2.0), {"spent_today": 1.99}, RENT, "auto", "renting"),
        (Demand(3), Rules(daily_budget_usd=2.0), {"spent_today": 5.0, "run_now": True}, RENT, "run_now", "Run now"),
    ],
)
def test_collecting(demand, rules, kwargs, action, started_by, said) -> None:
    decision = decide(demand, None, NOW, rules, **kwargs)
    assert (decision.action, decision.started_by) == (action, started_by)
    assert said in decision.reason


@pytest.mark.parametrize(
    ("demand", "session", "rules", "kwargs", "action", "said"),
    [
        # Overfill: anything waiting holds the session
        (Demand(3), ready(idle=0), Rules(), {}, HOLD, "working: 3 job(s)"),
        (Demand(0), ready(idle=9), Rules(), {}, HOLD, "idle 9 of 10 min"),
        (Demand(0), ready(idle=10), Rules(), {}, RELEASE, "idle for 10 min"),
        # Only gates waiting: the longer grace, for the reviewer
        (Demand(0, at_gate=1), ready(idle=12), Rules(), {}, HOLD, "at a gate: holding 12 of 15 min"),
        (Demand(0, at_gate=1), ready(idle=15), Rules(), {}, RELEASE, "only gates waited for 15 min"),
        # Suggest mode: the grace ends by applying the judge's suggestions instead
        (Demand(0, at_gate=2, suggestions_due=1), ready(idle=12), Rules(), {}, HOLD, "holding 12 of 15 min"),
        (Demand(0, at_gate=2, suggestions_due=1), ready(idle=15), Rules(), {}, APPLY_SUGGESTIONS,
         "applying 1 judge suggestion(s)"),
        (Demand(0), ready(idle=1), Rules(), {"release_now": True}, RELEASE, "Release now"),
        # A session cap ends an automatic session even with work waiting
        (Demand(2), ready(up=61), Rules(max_session_hours=1), {}, RELEASE, "GPU_MAX_SESSION_HOURS"),
        # but not one you started with a button
        (Demand(2), ready(up=61, by="run_now"), Rules(max_session_hours=1), {}, HOLD, "working"),
        (Demand(2), ready(up=61, by="choose"), Rules(max_session_hours=1), {}, HOLD, "working"),
    ],
)
def test_running(demand, session, rules, kwargs, action, said) -> None:
    decision = decide(demand, session, NOW, rules, **kwargs)
    assert decision.action == action
    assert said in decision.reason


@pytest.mark.parametrize("state", ["renting", "booting", "releasing"])
def test_a_session_on_its_way_up_or_down_is_held(state) -> None:
    assert decide(Demand(0), Session(state, "auto"), NOW, Rules()).action == HOLD


def test_release_now_also_stops_a_boot() -> None:
    assert decide(Demand(1), Session("booting", "auto"), NOW, Rules(), release_now=True).action == RELEASE


def test_a_closed_session_counts_as_none() -> None:
    assert decide(Demand(1), Session("ended", "auto"), NOW, Rules()).action == RENT


def test_idle_counts_from_ready_when_nothing_ran_yet() -> None:
    session = Session("ready", "auto", contract_at=NOW - minutes(25), ready_at=NOW - minutes(11))
    assert decide(Demand(0), session, NOW, Rules()).action == RELEASE


@pytest.mark.parametrize(
    ("demand", "kwargs", "action", "said"),
    [
        # Held jobs alone never rent, and the reason says what would
        (Demand(3, held=3), {}, COLLECT, "3 job(s) held since Release now"),
        # New work rents, and the held jobs run on that GPU too
        (Demand(4, held=3), {}, RENT, "1 of 1 waiting; 3 held since Release now"),
        (Demand(3, held=3), {"run_now": True}, RENT, "Run now"),
    ],
)
def test_held_jobs_wait_for_a_manual_rental_or_new_work(demand, kwargs, action, said) -> None:
    decision = decide(demand, None, NOW, Rules(), **kwargs)
    assert decision.action == action and said in decision.reason


def test_a_held_jobs_long_wait_does_not_rent_either() -> None:
    # oldest_wait leaves held tasks out (read_demand), so only fresh work can trip it
    demand = Demand(2, held=2, oldest_wait=None)
    assert decide(demand, None, NOW, Rules(batch_max_wait_minutes=1)).action == COLLECT
