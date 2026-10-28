"""The classify stage through the real worker, and the rules migration 0006 adds.

The classifiers are the real keyword one and small fakes: nothing here
reaches the network.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Sequence
from uuid import UUID

import pytest
from sqlalchemy import Engine, text
from sqlalchemy.exc import IntegrityError

from assetpipe.classifier.base import ClassifierError, Suggestion, Usage
from assetpipe.classifier.keywords import KeywordClassifier
from assetpipe.config import Settings
from assetpipe.contract.profile import Profile
from assetpipe.queue.tasks import NewTask, Outcome, enqueue, register_worker
from assetpipe.stages.classify import make_classify_stage
from assetpipe.worker.stage import StageContext
from assetpipe.worker.worker import run_once


@pytest.fixture(autouse=True)
def worker(engine: Engine, settings: Settings) -> None:
    with engine.begin() as conn:
        register_worker(conn, settings.worker_id, "test-host", 1)


class Paid:
    """A paid classifier that answers, or fails after being charged."""

    version = "paid-1"
    billed_as = "anthropic"

    def __init__(self, error: ClassifierError | None = None) -> None:
        self.error = error
        self.calls = 0

    def classify(self, prompt: str, profiles: Sequence[Profile]) -> Suggestion:
        self.calls += 1
        if self.error:
            raise self.error
        return Suggestion("single", "prop", "a crate is a prop")


def classify_task(engine: Engine, job_id: UUID, *, max_attempts: int = 3) -> UUID:
    with engine.begin() as conn:
        task_id = enqueue(conn, NewTask("classify", job_id))
        conn.execute(
            text("UPDATE tasks SET max_attempts = :n WHERE id = :id"),
            {"n": max_attempts, "id": task_id},
        )
    return task_id


def run_classify(engine: Engine, settings: Settings, classifier) -> None:
    assert run_once(engine, settings, {"classify": make_classify_stage(classifier)}) is True


def job_row(engine: Engine, job_id: UUID):
    with engine.connect() as conn:
        return conn.execute(
            text(
                """
                SELECT status, classifier_status, classifier_version, suggested_mode,
                       suggested_profile, suggestion_reason
                FROM jobs WHERE id = :id
                """
            ),
            {"id": job_id},
        ).one()


def api_calls(engine: Engine, job_id: UUID) -> list:
    with engine.connect() as conn:
        return conn.execute(
            text("SELECT provider, quantity FROM cost_events WHERE job_id = :id AND kind = 'api_call'"),
            {"id": job_id},
        ).all()


def set_job(engine: Engine, job_id: UUID, **values: object) -> None:
    assignments = ", ".join(f"{k} = :{k}" for k in values)
    with engine.begin() as conn:
        conn.execute(text(f"UPDATE jobs SET {assignments} WHERE id = :id"), {**values, "id": job_id})


def test_a_suggestion_is_recorded_with_its_version(
    engine: Engine, settings: Settings, job_id: UUID
) -> None:
    classify_task(engine, job_id)
    run_classify(engine, settings, KeywordClassifier())

    job = job_row(engine, job_id)
    assert (job.classifier_status, job.classifier_version) == ("ok", "keywords-1")
    assert (job.suggested_mode, job.suggested_profile) == ("single", "prop")
    assert job.suggestion_reason == "crate → prop; no kit words → single"
    assert job.status == "QUEUED"  # classifying never moves the job
    assert api_calls(engine, job_id) == []  # the keyword classifier is free


def test_a_paid_suggestion_records_its_call(
    engine: Engine, settings: Settings, job_id: UUID
) -> None:
    classify_task(engine, job_id)
    run_classify(engine, settings, Paid())
    assert job_row(engine, job_id).classifier_status == "ok"
    assert api_calls(engine, job_id) == [("anthropic", 1)]


class Metered(Paid):
    def __init__(self, model: str, error: ClassifierError | None = None) -> None:
        super().__init__(error)
        self.usage = Usage(model, 500, 40)

    def classify(self, prompt: str, profiles: Sequence[Profile]) -> Suggestion:
        if self.error:
            self.error.usage = self.usage
        return dataclasses.replace(super().classify(prompt, profiles), usage=self.usage)


def priced_call(engine: Engine, job_id: UUID):
    with engine.connect() as conn:
        return conn.execute(
            text("SELECT cost_usd, detail FROM cost_events WHERE job_id = :id AND kind = 'api_call'"),
            {"id": job_id},
        ).one()


@pytest.mark.parametrize("error", [None, ClassifierError("the reply is not JSON", billed=True)])
def test_a_call_is_priced_from_its_tokens(
    engine: Engine, settings: Settings, job_id: UUID, error: ClassifierError | None
) -> None:
    classify_task(engine, job_id)
    run_classify(engine, settings, Metered("claude-haiku-5-5", error))
    call = priced_call(engine, job_id)
    assert float(call.cost_usd) == pytest.approx((500 * 0.10 + 40 * 0.50) / 1e6)
    assert call.detail == {"model": "claude-haiku-5-5", "input_tokens": 500, "output_tokens": 40,
                           "in_per_mtok": 0.10, "out_per_mtok": 0.50}


def test_a_model_without_a_price_is_recorded_unpriced(
    engine: Engine, settings: Settings, job_id: UUID
) -> None:
    classify_task(engine, job_id)
    run_classify(engine, settings, Metered("claude-unlisted"))
    call = priced_call(engine, job_id)
    assert call.cost_usd is None and call.detail["input_tokens"] == 500


@pytest.mark.parametrize(("billed", "calls"), [(True, [("anthropic", 1)]), (False, [])])
def test_a_classifier_error_records_failed_and_the_task_succeeds(
    engine: Engine, settings: Settings, job_id: UUID, billed: bool, calls: list
) -> None:
    task_id = classify_task(engine, job_id)
    run_classify(engine, settings, Paid(ClassifierError("the reply is not JSON", billed=billed)))

    job = job_row(engine, job_id)
    assert (job.classifier_status, job.classifier_version) == ("failed", "paid-1")
    assert job.suggested_mode is None and job.suggested_profile is None
    assert job.status == "QUEUED"
    with engine.connect() as conn:
        status = conn.execute(text("SELECT status FROM tasks WHERE id = :id"), {"id": task_id}).scalar_one()
    assert status == "succeeded"  # no retry: the answer was recorded
    assert api_calls(engine, job_id) == calls


@pytest.mark.parametrize("status", ["IN_PROGRESS", "KILLED"])
def test_a_suggestion_after_the_gate_is_dropped(
    engine: Engine, settings: Settings, job_id: UUID, status: str
) -> None:
    set_job(engine, job_id, status=status, confirmed_mode="single")
    classify_task(engine, job_id)
    run_classify(engine, settings, Paid())

    job = job_row(engine, job_id)
    assert job.classifier_status == "not_run"
    assert job.suggested_mode is None
    assert api_calls(engine, job_id) == [("anthropic", 1)]  # but the call was paid for


def test_a_retry_never_classifies_twice(engine: Engine, settings: Settings, job_id: UUID) -> None:
    classify_task(engine, job_id)
    run_classify(engine, settings, KeywordClassifier())

    again = Paid()
    classify_task(engine, job_id)
    run_classify(engine, settings, again)
    assert again.calls == 0
    assert job_row(engine, job_id).classifier_version == "keywords-1"


def test_a_dead_classify_task_leaves_the_job_alive(
    engine: Engine, settings: Settings, job_id: UUID
) -> None:
    def broken(ctx: StageContext) -> Outcome:
        raise RuntimeError("the profiles folder is unreadable")

    classify_task(engine, job_id, max_attempts=1)
    assert run_once(engine, settings, {"classify": broken}) is True

    job = job_row(engine, job_id)
    assert job.classifier_status == "failed"
    assert job.status == "QUEUED"  # the concept stage carries on


# --- migration 0006 ---------------------------------------------------------------


def test_a_job_past_the_gate_needs_a_confirmed_profile(engine: Engine, job_id: UUID) -> None:
    set_job(engine, job_id, profile=None, requested_profile=None)  # fine before the gate
    with pytest.raises(IntegrityError, match="ck_jobs_profile_after_gate"):
        set_job(engine, job_id, status="IN_PROGRESS", confirmed_mode="single")


def test_a_suggested_profile_exists_exactly_when_the_classifier_succeeded(
    engine: Engine, job_id: UUID
) -> None:
    with pytest.raises(IntegrityError, match="ck_jobs_profile_suggestion_iff_ok"):
        set_job(engine, job_id, classifier_status="ok", classifier_version="v",
                suggested_mode="single")
    with pytest.raises(IntegrityError, match="ck_jobs_profile_suggestion_iff_ok"):
        set_job(engine, job_id, suggested_profile="prop")


def test_classify_is_a_job_level_stage(engine: Engine, job_id: UUID, part_job_id: UUID) -> None:
    with pytest.raises(IntegrityError, match="ck_tasks_job_level_stages"):
        with engine.begin() as conn:
            enqueue(conn, NewTask("classify", job_id, part_job_id))
