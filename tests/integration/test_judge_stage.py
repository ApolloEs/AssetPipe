"""The judge stage through the real worker, and what migration 0013 adds.

The judge is a fake returning prepared judgements: nothing reaches the network.
The gates service does the deciding, exactly as for a person.
"""

from __future__ import annotations

import dataclasses
import json
from uuid import UUID

import pytest
from sqlalchemy import Engine, text

from assetpipe.classifier.keywords import KeywordClassifier
from assetpipe.config import Settings
from assetpipe.judge import stage as judge_stage_module
from assetpipe.judge.core import JudgeError, Judgement
from assetpipe.judge.stage import make_judge_stage
from assetpipe.llm.backends import Usage
from assetpipe.llm.config import load_models
from assetpipe.queue.tasks import NewTask, enqueue, register_worker
from assetpipe.stages.classify import make_classify_stage
from assetpipe.stages.concept import make_concept_stage
from assetpipe.worker.worker import run_once

USAGE = Usage("claude-haiku-5-5", 5000, 200)
CANDIDATES = [{"path": "tasks/c/1/concept-0.png", "seed": 1}, {"path": "tasks/c/1/concept-1.png", "seed": 2}]


@pytest.fixture(autouse=True)
def worker(engine: Engine, settings: Settings) -> None:
    with engine.begin() as conn:
        register_worker(conn, settings.worker_id, "test-host", 1)


class FakeJudge:
    version = "haiku@claude-haiku-5-5+concept_judge.md@test"
    model = "claude-haiku-5-5"
    billed_as = "anthropic"

    def __init__(self, answer: Judgement | JudgeError, on_call=None) -> None:
        self.answer, self.on_call, self.calls = answer, on_call, 0

    def _reply(self, case) -> Judgement:
        self.calls += 1
        if self.on_call:
            self.on_call()
        if isinstance(self.answer, JudgeError):
            raise self.answer
        return self.answer

    concept = _reply
    asset = _reply


def judgement(**values) -> Judgement:
    return Judgement(**{"decision": "accept", "chosen": CANDIDATES[1]["path"], "confidence": 0.95, "flags": (),
                        "reason": "the second shows the whole crate",
                        "scores": {c["path"]: 7.0 for c in CANDIDATES}, "usage": USAGE, **values})


@pytest.fixture
def auto_on(monkeypatch):
    """models.yaml with auto switched on for both judges."""
    models = load_models()
    roles = {name: dataclasses.replace(role, auto=True) for name, role in models.roles.items()
             if name != "classifier"}
    patched = dataclasses.replace(models, roles={**models.roles, **roles})
    monkeypatch.setattr(judge_stage_module, "load_models", lambda: patched)


def at_concept_gate(engine: Engine, job_id: UUID, gate_mode: str, **values) -> None:
    columns = {"status": "CONCEPT_REVIEW", "concept_paths": json.dumps(CANDIDATES), "gate_mode": gate_mode,
               "requested_mode": "single", "requested_profile": "prop", **values}
    sets = ", ".join(f"{k} = CAST(:{k} AS jsonb)" if k == "concept_paths" else f"{k} = :{k}" for k in columns)
    with engine.begin() as conn:
        conn.execute(text(f"UPDATE jobs SET {sets} WHERE id = :id"), {**columns, "id": job_id})


def run_judge(engine: Engine, settings: Settings, judge, provider, job_id: UUID, part_id: UUID | None = None):
    with engine.begin() as conn:
        enqueue(conn, NewTask("judge", job_id, part_id))
    judges = {"concept_judge": judge, "asset_judge": judge}
    assert run_once(engine, settings, {"judge": make_judge_stage(judges, {"fixture": provider})}) is True


def judgements(engine: Engine, job_id: UUID) -> list:
    with engine.connect() as conn:
        return conn.execute(
            text("SELECT outcome, waiting_reason, decision, chosen, gate_decision_id, status, cost_usd "
                 "FROM judgements WHERE job_id = :id ORDER BY created_at"),
            {"id": job_id},
        ).all()


def scalar(engine: Engine, sql: str, **params):
    with engine.connect() as conn:
        return conn.execute(text(sql), params).scalar_one()


# --- concept gate -----------------------------------------------------------------


def test_suggest_records_the_judgement_and_leaves_the_gate_to_you(
    engine: Engine, settings: Settings, job_id: UUID, fake_fixture_provider,
) -> None:
    at_concept_gate(engine, job_id, "suggest")
    run_judge(engine, settings, FakeJudge(judgement()), fake_fixture_provider, job_id)
    (row,) = judgements(engine, job_id)
    assert (row.outcome, row.decision, row.chosen) == ("suggested", "accept", CANDIDATES[1]["path"])
    assert float(row.cost_usd) == pytest.approx((5000 * 0.10 + 200 * 0.50) / 1e6)
    assert scalar(engine, "SELECT status FROM jobs WHERE id = :id", id=job_id) == "CONCEPT_REVIEW"
    assert scalar(engine, "SELECT count(*) FROM cost_events WHERE kind = 'api_call'") == 1


def test_auto_accepts_through_the_gate_as_the_judge(
    engine: Engine, settings: Settings, job_id: UUID, fake_fixture_provider, auto_on,
) -> None:
    at_concept_gate(engine, job_id, "auto")
    run_judge(engine, settings, FakeJudge(judgement()), fake_fixture_provider, job_id)
    (row,) = judgements(engine, job_id)
    assert row.outcome == "applied"
    with engine.connect() as conn:
        decision = conn.execute(text("SELECT decided_by, decision, reason, subject FROM gate_decisions "
                                     "WHERE id = :id"), {"id": row.gate_decision_id}).one()
        job = conn.execute(text("SELECT status, profile, selected_concept_path FROM jobs WHERE id = :id"),
                           {"id": job_id}).one()
    assert decision.decided_by == f"judge:{FakeJudge.version}"
    assert (decision.decision, decision.reason) == ("accept", "the second shows the whole crate")
    assert (job.status, job.profile, job.selected_concept_path) == ("IN_PROGRESS", "prop", CANDIDATES[1]["path"])
    assert scalar(engine, "SELECT count(*) FROM tasks WHERE stage = 'mesh'") == 1


@pytest.mark.parametrize(
    ("answer", "job_values", "reason"),
    [
        (judgement(flags=("cropped",)), {}, "flagged: cropped"),
        (judgement(confidence=0.5), {}, "below 0.8"),
        (judgement(), {"requested_mode": "unspecified"}, "mode is not known"),
        (judgement(), {"requested_profile": None}, "profile is not known"),
        (JudgeError("the API is unreachable"), {}, "the judge failed: the API is unreachable"),
    ],
)
def test_auto_waits_for_a_person_when_in_doubt(
    engine: Engine, settings: Settings, job_id: UUID, fake_fixture_provider, auto_on, answer, job_values, reason,
) -> None:
    at_concept_gate(engine, job_id, "auto", **job_values)
    run_judge(engine, settings, FakeJudge(answer), fake_fixture_provider, job_id)
    (row,) = judgements(engine, job_id)
    assert row.outcome == "waiting" and reason in row.waiting_reason
    assert scalar(engine, "SELECT status FROM jobs WHERE id = :id", id=job_id) == "CONCEPT_REVIEW"


def test_auto_waits_until_switched_on_in_models_yaml(
    engine: Engine, settings: Settings, job_id: UUID, fake_fixture_provider,
) -> None:
    at_concept_gate(engine, job_id, "auto")
    run_judge(engine, settings, FakeJudge(judgement()), fake_fixture_provider, job_id)
    assert "not switched on" in judgements(engine, job_id)[0].waiting_reason


def test_the_judge_regenerates_at_most_its_cap(
    engine: Engine, settings: Settings, job_id: UUID, fake_fixture_provider, auto_on,
) -> None:
    regenerate = judgement(decision="regenerate", chosen=None, reason="nothing matches the prompt")
    at_concept_gate(engine, job_id, "auto")
    run_judge(engine, settings, FakeJudge(regenerate), fake_fixture_provider, job_id)
    assert judgements(engine, job_id)[0].outcome == "applied"
    assert scalar(engine, "SELECT status FROM jobs WHERE id = :id", id=job_id) == "QUEUED"

    at_concept_gate(engine, job_id, "auto", concept_paths=json.dumps(CANDIDATES[::-1]))  # the next round
    run_judge(engine, settings, FakeJudge(regenerate), fake_fixture_provider, job_id)
    second = judgements(engine, job_id)[1]
    assert second.outcome == "waiting" and "JUDGE_MAX_REGENERATES = 1" in second.waiting_reason


def test_a_round_that_moved_on_records_the_judgement_as_stale(
    engine: Engine, settings: Settings, job_id: UUID, fake_fixture_provider, auto_on,
) -> None:
    at_concept_gate(engine, job_id, "auto")

    def a_person_decides_meanwhile() -> None:
        with engine.begin() as conn:
            conn.execute(text("UPDATE jobs SET status = 'KILLED' WHERE id = :id"), {"id": job_id})

    run_judge(engine, settings, FakeJudge(judgement(), a_person_decides_meanwhile), fake_fixture_provider, job_id)
    assert judgements(engine, job_id)[0].outcome == "stale"
    assert scalar(engine, "SELECT count(*) FROM gate_decisions") == 0


def test_a_manual_job_is_never_judged(engine: Engine, settings: Settings, job_id: UUID, fake_fixture_provider):
    at_concept_gate(engine, job_id, "manual")
    judge = FakeJudge(judgement())
    run_judge(engine, settings, judge, fake_fixture_provider, job_id)
    assert judge.calls == 0 and judgements(engine, job_id) == []


# --- asset gate -------------------------------------------------------------------


def at_asset_gate(engine: Engine, job_id: UUID, part_id: UUID, gate_mode: str, up_axis: str | None = "+Y"):
    with engine.begin() as conn:
        conn.execute(text("UPDATE jobs SET status = 'IN_PROGRESS', gate_mode = :mode WHERE id = :id"),
                     {"mode": gate_mode, "id": job_id})
        conn.execute(
            text("UPDATE part_jobs SET status = 'ASSET_REVIEW', raw_mesh_path = 'tasks/m/1/raw.glb', "
                 "raw_tri_count = 100, raw_up_axis = :up, preview_paths = CAST(:views AS jsonb) WHERE id = :id"),
            {"up": up_axis, "views": json.dumps([f"tasks/p/1/preview_{v}.png" for v in range(4)]), "id": part_id},
        )


def test_auto_accepts_a_mesh_with_the_generators_up(
    engine: Engine, settings: Settings, job_id: UUID, part_job_id: UUID, fake_fixture_provider, auto_on,
) -> None:
    at_asset_gate(engine, job_id, part_job_id, "auto")
    run_judge(engine, settings, FakeJudge(judgement(chosen=None, scores={})), fake_fixture_provider,
              job_id, part_job_id)
    assert judgements(engine, job_id)[0].outcome == "applied"
    with engine.connect() as conn:
        part = conn.execute(text("SELECT status, raw_up_axis FROM part_jobs WHERE id = :id"),
                            {"id": part_job_id}).one()
    assert (part.status, part.raw_up_axis) == ("PROCESSING", "+Y")
    assert scalar(engine, "SELECT count(*) FROM tasks WHERE stage = 'normalize'") == 1


def test_auto_waits_when_nobody_knows_which_way_is_up(
    engine: Engine, settings: Settings, job_id: UUID, part_job_id: UUID, fake_fixture_provider, auto_on,
) -> None:
    at_asset_gate(engine, job_id, part_job_id, "auto", up_axis=None)
    run_judge(engine, settings, FakeJudge(judgement(chosen=None, scores={})), fake_fixture_provider,
              job_id, part_job_id)
    assert "which way is up" in judgements(engine, job_id)[0].waiting_reason


def test_auto_applies_the_judges_front(
    engine: Engine, settings: Settings, job_id: UUID, part_job_id: UUID, fake_fixture_provider, auto_on,
) -> None:
    at_asset_gate(engine, job_id, part_job_id, "auto")
    with engine.begin() as conn:
        conn.execute(text("UPDATE jobs SET profile = 'vehicle' WHERE id = :id"), {"id": job_id})
    run_judge(engine, settings, FakeJudge(judgement(chosen=None, scores={}, front="left")), fake_fixture_provider,
              job_id, part_job_id)
    assert judgements(engine, job_id)[0].outcome == "applied"
    assert scalar(engine, "SELECT front FROM judgements WHERE job_id = :id", id=job_id) == "left"
    assert scalar(engine, "SELECT raw_front FROM part_jobs WHERE id = :id", id=part_job_id) == "left"


def test_auto_waits_when_a_vehicles_front_is_unknown(
    engine: Engine, settings: Settings, job_id: UUID, part_job_id: UUID, fake_fixture_provider, auto_on,
) -> None:
    at_asset_gate(engine, job_id, part_job_id, "auto")
    with engine.begin() as conn:
        conn.execute(text("UPDATE jobs SET profile = 'vehicle' WHERE id = :id"), {"id": job_id})
    run_judge(engine, settings, FakeJudge(judgement(chosen=None, scores={})), fake_fixture_provider,
              job_id, part_job_id)
    (row,) = judgements(engine, job_id)
    assert (row.outcome, row.waiting_reason) == ("waiting", "the judge could not tell which side is the front")
    assert scalar(engine, "SELECT status FROM part_jobs WHERE id = :id", id=part_job_id) == "ASSET_REVIEW"


# --- when the judge is enqueued ---------------------------------------------------


@pytest.mark.parametrize("concept_first", [True, False])
def test_the_concept_judge_is_enqueued_once_both_halves_are_in(
    engine: Engine, settings: Settings, job_id: UUID, fake_fixture_provider, concept_first: bool,
) -> None:
    with engine.begin() as conn:
        conn.execute(text("UPDATE jobs SET prompt = 'a mobile cannon', gate_mode = 'suggest' WHERE id = :id"),
                     {"id": job_id})
        enqueue(conn, NewTask("concept", job_id))
        enqueue(conn, NewTask("classify", job_id))
    concept = {"concept": make_concept_stage({"fixture": fake_fixture_provider})}
    classify = {"classify": make_classify_stage(KeywordClassifier())}
    for stages in ([concept, classify] if concept_first else [classify, concept]):
        assert run_once(engine, settings, stages) is True
        if stages is (concept if concept_first else classify):
            assert scalar(engine, "SELECT count(*) FROM tasks WHERE stage = 'judge'") == 0
    assert scalar(engine, "SELECT count(*) FROM tasks WHERE stage = 'judge'") == 1


def test_a_manual_job_enqueues_no_judge(
    engine: Engine, settings: Settings, job_id: UUID, fake_fixture_provider,
) -> None:
    with engine.begin() as conn:
        conn.execute(text("UPDATE jobs SET prompt = 'a mobile cannon' WHERE id = :id"), {"id": job_id})
        enqueue(conn, NewTask("classify", job_id))
        enqueue(conn, NewTask("concept", job_id))
    for stages in ({"classify": make_classify_stage(KeywordClassifier())},
                   {"concept": make_concept_stage({"fixture": fake_fixture_provider})}):
        assert run_once(engine, settings, stages) is True
    assert scalar(engine, "SELECT count(*) FROM tasks WHERE stage = 'judge'") == 0


# --- suggest mode's timeout -------------------------------------------------------


def test_the_timeout_applies_a_confident_suggestion_on_a_gpu_job(
    engine: Engine, settings: Settings, job_id: UUID, fake_fixture_provider,
) -> None:
    from assetpipe.gates.service import Gates
    from assetpipe.judge.timeout import apply_due, due

    at_concept_gate(engine, job_id, "suggest", provider="trellis2")
    run_judge(engine, settings, FakeJudge(judgement()), fake_fixture_provider, job_id)
    gates = Gates({"fixture": fake_fixture_provider}, settings.profiles_dir)
    with engine.connect() as conn:
        assert due(conn, max_regenerates=1, profiles_dir=settings.profiles_dir) == 1
    with engine.begin() as conn:
        assert apply_due(conn, gates, max_regenerates=1) == 1
    (row,) = judgements(engine, job_id)
    assert row.outcome == "timeout_applied"
    reason = scalar(engine, "SELECT reason FROM gate_decisions WHERE id = :id", id=row.gate_decision_id)
    assert reason == "timeout: the second shows the whole crate"
    assert scalar(engine, "SELECT status FROM jobs WHERE id = :id", id=job_id) == "IN_PROGRESS"


def test_a_doubtful_suggestion_is_never_applied_by_the_timeout(
    engine: Engine, settings: Settings, job_id: UUID, fake_fixture_provider,
) -> None:
    from assetpipe.gates.service import Gates
    from assetpipe.judge.timeout import apply_due, due

    at_concept_gate(engine, job_id, "suggest", provider="trellis2")
    run_judge(engine, settings, FakeJudge(judgement(flags=("cropped",))), fake_fixture_provider, job_id)
    with engine.connect() as conn:
        assert due(conn, max_regenerates=1, profiles_dir=settings.profiles_dir) == 0
    with engine.begin() as conn:
        assert apply_due(conn, Gates({"fixture": fake_fixture_provider}, settings.profiles_dir), 1) == 0
    (row,) = judgements(engine, job_id)
    assert row.outcome == "waiting" and "flagged: cropped" in row.waiting_reason  # never due again
    assert scalar(engine, "SELECT status FROM jobs WHERE id = :id", id=job_id) == "CONCEPT_REVIEW"


# --- in the browser ---------------------------------------------------------------


def test_the_gate_preselects_the_judges_pick_and_the_dashboard_counts_your_agreement(
    engine: Engine, settings: Settings, job_id: UUID, fake_fixture_provider, client,
) -> None:
    at_concept_gate(engine, job_id, "suggest")
    run_judge(engine, settings, FakeJudge(judgement()), fake_fixture_provider, job_id)
    page = client.get("/gates/concept").get_data(as_text=True)
    assert 'name="chosen" value="1" checked' in page  # the second candidate, as judged
    assert "the second shows the whole crate" in page and "Suggested: pre-selected" in page

    response = client.post(f"/gates/concept/{job_id}",
                           data={"decision": "accept", "chosen": "1", "mode": "single", "profile": "prop"})
    assert response.status_code == 303
    dashboard = client.get("/dashboard").get_data(as_text=True)
    assert "Judge agreement" in dashboard and "concept gate: accept or not 1 of 1" in dashboard


def test_your_decision_still_counts_after_the_timeout_sweeps_the_suggestion_as_stale(
    engine: Engine, settings: Settings, job_id: UUID, fake_fixture_provider, client,
) -> None:
    """Found in the live check: the rounds you confirmed dropped out of the agreement count."""
    from assetpipe.gates.service import Gates
    from assetpipe.judge.timeout import apply_due

    at_concept_gate(engine, job_id, "suggest", provider="trellis2")
    run_judge(engine, settings, FakeJudge(judgement()), fake_fixture_provider, job_id)
    client.post(f"/gates/concept/{job_id}", data={"decision": "accept", "chosen": "1", "mode": "single",
                                                   "profile": "prop"})
    with engine.begin() as conn:
        apply_due(conn, Gates({"fixture": fake_fixture_provider}, settings.profiles_dir), 1)
    assert judgements(engine, job_id)[0].outcome == "stale"
    assert "concept gate: accept or not 1 of 1" in client.get("/dashboard").get_data(as_text=True)
