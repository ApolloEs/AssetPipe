"""Costs: API prices, and the arithmetic that shares a GPU session among its jobs."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from uuid import UUID, uuid4

import pytest

from assetpipe.config import PROJECT_ROOT
from assetpipe.costs.prices import PricesError, TokenPrice, api_call_cost, parse_prices
from assetpipe.costs.report import Cost, Event, event_cost, make_session_cost, split_to_assets

T0 = datetime(2026, 10, 29, 12, 0, tzinfo=UTC)


# --- prices ------------------------------------------------------------------------


def test_a_listed_model_is_priced_per_million_tokens() -> None:
    prices = {"m": TokenPrice(0.10, 0.50)}
    cost, detail = api_call_cost("m", 2_000_000, 1_000_000, prices)
    assert cost == pytest.approx(0.70)
    assert detail == {"model": "m", "input_tokens": 2_000_000, "output_tokens": 1_000_000,
                      "in_per_mtok": 0.10, "out_per_mtok": 0.50}


def test_an_unlisted_model_is_unpriced_never_guessed() -> None:
    cost, detail = api_call_cost("unknown", 500, 40, {})
    assert cost is None
    assert detail == {"model": "unknown", "input_tokens": 500, "output_tokens": 40}


@pytest.mark.parametrize("raw", ["- a list", "m: {input_per_mtok: 1}", "m: {input_per_mtok: x, output_per_mtok: 1}",
                                 "m: {input_per_mtok: -1, output_per_mtok: 1}"])
def test_a_malformed_prices_file_is_refused(raw: str) -> None:
    with pytest.raises(PricesError):
        parse_prices(raw)


def test_the_shipped_prices_file_reads() -> None:
    prices = parse_prices((PROJECT_ROOT / "prices.yaml").read_text(encoding="utf-8"))
    assert prices["claude-haiku-5-5"] == TokenPrice(0.10, 0.50)


# --- sessions ----------------------------------------------------------------------


def session(**values) -> dict:
    row = {"id": uuid4(), "gpu_name": "RTX A6000", "dph": 0.36, "started_by": "auto", "state": "ended",
           "end_reason": "idle", "requested_at": T0, "contract_at": T0, "ended_at": T0 + timedelta(hours=1),
           "credit_before": 7.00, "credit_after": 6.60, "now": T0 + timedelta(hours=2),
           "direct": 0.10, "gpu_seconds": 1000, "jobs": 2}
    return row | values


def test_an_ended_session_is_charged_what_vast_ai_took() -> None:
    s = make_session_cost(session())
    assert s.estimated == pytest.approx(0.36)
    assert (s.credit_charged, s.charged) == (pytest.approx(0.40), pytest.approx(0.40))
    assert s.overhead == pytest.approx(0.30)


@pytest.mark.parametrize("values", [
    {"credit_after": None},                          # the credit could not be read
    {"credit_after": 9.0},                           # topped up during it
    {"state": "ready", "ended_at": None},            # still open: no final figure yet
])
def test_without_a_final_credit_the_charge_is_the_estimate(values: dict) -> None:
    s = make_session_cost(session(**values))
    assert s.credit_charged is None
    assert s.charged == s.estimated


def test_an_open_session_is_estimated_up_to_now() -> None:
    s = make_session_cost(session(state="ready", ended_at=None))
    assert s.up == timedelta(hours=2)
    assert s.estimated == pytest.approx(0.72)


def test_a_session_that_served_no_gpu_time_is_unattributed() -> None:
    s = make_session_cost(session(direct=None, gpu_seconds=None, jobs=0))
    assert not s.attributed
    assert s.unattributed == pytest.approx(0.40)
    assert make_session_cost(session()).unattributed == 0


# --- sharing -----------------------------------------------------------------------


def gpu_event(job: UUID, seconds: float, dollars: float, session_id: UUID | None, part: UUID | None = None) -> Event:
    return Event(job, part, "gpu_seconds", session_id, seconds, dollars, False)


def test_overhead_is_shared_by_gpu_seconds_and_the_jobs_add_up_to_the_charge() -> None:
    s = make_session_cost(session(direct=0.10, gpu_seconds=1000))
    sessions = {s.id: s}
    a, b = uuid4(), uuid4()
    cost_a = event_cost(gpu_event(a, 750, 0.075, s.id), sessions)
    cost_b = event_cost(gpu_event(b, 250, 0.025, s.id), sessions)
    assert cost_a.overhead == pytest.approx(0.225)  # three quarters of 0.30
    assert cost_b.overhead == pytest.approx(0.075)
    assert cost_a.total + cost_b.total == pytest.approx(s.charged)
    assert cost_a.sessions == frozenset({s.id})


def test_gpu_time_with_no_session_has_no_overhead_and_unknown_dollars_are_flagged() -> None:
    event = Event(uuid4(), None, "gpu_seconds", None, 90, None, True)
    cost = event_cost(event, {})
    assert (cost.gpu_direct, cost.overhead, cost.unpriced, cost.known) == (0, 0, True, False)


def test_api_calls_and_image_counts() -> None:
    job = uuid4()
    assert event_cost(Event(job, None, "api_call", None, 1, 0.00007, False), {}).api == pytest.approx(0.00007)
    assert event_cost(Event(job, None, "image_generation", None, 4, None, True), {}) == Cost()


def test_an_asset_carries_its_part_and_a_share_of_the_rest() -> None:
    kept, other, rejected = uuid4(), uuid4(), uuid4()
    by_part = {
        None: Cost(gpu_direct=0.04, api=0.0001),   # concepts and classifying
        kept: Cost(gpu_direct=0.10),
        other: Cost(gpu_direct=0.06),
        rejected: Cost(gpu_direct=0.02),
    }
    assets = split_to_assets(by_part, [kept, other])
    assert assets[kept].total == pytest.approx(0.10 + (0.04 + 0.0001 + 0.02) / 2)
    assert sum(c.total for c in assets.values()) == pytest.approx(sum(c.total for c in by_part.values()))
    assert split_to_assets(by_part, []) == {}
