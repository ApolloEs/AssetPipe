"""From Kit at the concept gate to the plan gate: the stage, the table and each decision,
through Flask's test client and a real Postgres. The planner is a fake."""

from __future__ import annotations

import json
from pathlib import Path
from uuid import UUID

import pytest
from sqlalchemy import Engine, text

from assetpipe.config import Settings
from assetpipe.gates.service import ConceptDecision, Gates, Refused
from assetpipe.kits.plan import FLOOR_PIVOT
from assetpipe.kits.planner import KitPlanner
from assetpipe.llm.backends import LlmError, Reply, Usage
from assetpipe.llm.config import ModelSpec
from assetpipe.queue.tasks import register_worker
from assetpipe.stages.kit_plan import NO_PLANNER, make_kit_plan_stage
from assetpipe.worker.worker import run_once

ANCHOR = "tasks/c/1/concept-0.png"
PART = {"name": "Thruster", "prompt": "a single thruster", "size_m": 0.8, "box_m": None, "profile": "prop",
        "count": 4, "pivot": FLOOR_PIVOT, "placements": []}
GOOD_REPLY = {"style": "white panels", "grid_m": None, "parts": [PART]}


class FakeBackend:
    spec = ModelSpec(key="m", backend="anthropic", model="claude-haiku-5-5")

    def __init__(self, reply: dict | Exception = GOOD_REPLY) -> None:
        self.reply = reply

    def complete(self, system, content, schema, *, max_tokens, timeout) -> Reply:
        if isinstance(self.reply, Exception):
            raise self.reply
        return Reply(self.reply, Usage("claude-haiku-5-5", 1000, 200))


def one(engine: Engine, sql: str, **params):
    with engine.connect() as conn:
        return conn.execute(text(sql), params).one()


def rows(engine: Engine, sql: str, **params):
    with engine.connect() as conn:
        return conn.execute(text(sql), params).all()


def run_planner(engine: Engine, settings: Settings, backend: FakeBackend | None) -> None:
    planner = KitPlanner(backend, "split it: {profiles}", "m@claude-haiku-5-5+kit_planner.md@test") if backend else None
    with engine.begin() as conn:
        register_worker(conn, settings.worker_id, "test", 1)
    assert run_once(engine, settings, {"kit_plan": make_kit_plan_stage(planner)})


@pytest.fixture
def concept_job(engine: Engine, settings: Settings, job_id: UUID) -> UUID:
    path = settings.storage_dir / ANCHOR
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"x")
    with engine.begin() as conn:
        conn.execute(
            text("UPDATE jobs SET status = 'CONCEPT_REVIEW', concept_paths = CAST(:c AS jsonb) WHERE id = :id"),
            {"c": json.dumps([{"path": ANCHOR, "seed": 42}]), "id": job_id},
        )
    return job_id


@pytest.fixture
def planning_job(client, concept_job: UUID) -> UUID:
    response = client.post(f"/gates/concept/{concept_job}", data={"decision": "accept", "chosen": "0", "mode": "kit"})
    assert response.status_code == 303
    return concept_job


@pytest.fixture
def plan_job(engine: Engine, settings: Settings, planning_job: UUID) -> UUID:
    run_planner(engine, settings, FakeBackend())
    return planning_job


def table(**values: str) -> dict[str, str]:
    fields = {"style": "white panels", "grid_m": "", "part-0-name": "Thruster", "part-0-prompt": "one thruster",
              "part-0-size": "0.8", "part-0-profile": "prop", "part-0-count": "4", "part-0-pivot-x": "mid",
              "part-0-pivot-y": "min", "part-0-pivot-z": "mid", "part-0-width": "", "part-0-height": "",
              "part-0-depth": "", "part-0-placements": ""}
    return {**fields, **values}


# --- concept gate -----------------------------------------------------------------


def test_kit_at_the_concept_gate_makes_the_image_the_anchor_and_asks_for_a_plan(
    engine: Engine, planning_job: UUID
) -> None:
    job = one(engine, "SELECT status, confirmed_mode, selected_concept_path FROM jobs WHERE id = :id", id=planning_job)
    assert (job.status, job.confirmed_mode, job.selected_concept_path) == ("PLANNING", "kit", ANCHOR)
    decision = one(engine, "SELECT gate, decision, confirmed_mode FROM gate_decisions")
    assert tuple(decision) == ("concept", "accept", "kit")
    assert [tuple(t) for t in rows(engine, "SELECT stage, part_job_id FROM tasks")] == [("kit_plan", None)]
    assert rows(engine, "SELECT 1 FROM part_jobs") == []  # the plan makes the parts


def test_only_a_person_confirms_a_kit(engine: Engine, settings: Settings, concept_job: UUID) -> None:
    gates = Gates({}, settings.profiles_dir)
    with engine.begin() as conn, pytest.raises(Refused, match="a person confirms a kit"):
        gates.decide_concept(conn, concept_job, ConceptDecision("accept", chosen="0", mode="kit"),
                             decided_by="judge:v1")


def test_the_concept_gate_offers_kit_and_preselects_a_kit_suggestion(client, engine: Engine, concept_job: UUID) -> None:
    with engine.begin() as conn:
        conn.execute(
            text("UPDATE jobs SET requested_mode = 'unspecified', classifier_status = 'ok', classifier_version = 'v', "
                 "suggested_mode = 'kit', suggested_profile = 'prop', suggestion_reason = 'r' WHERE id = :id"),
            {"id": concept_job},
        )
    page = client.get("/gates/concept").text
    assert 'value="kit"\n             checked' in page
    assert "not available" not in page


def test_a_part_left_by_back_to_the_concept_gate_stops_when_the_job_becomes_a_kit(
    client, engine: Engine, concept_job: UUID, part_job_id: UUID
) -> None:
    client.post(f"/gates/concept/{concept_job}", data={"decision": "accept", "chosen": "0", "mode": "kit"})
    assert one(engine, "SELECT status FROM part_jobs WHERE id = :id", id=part_job_id).status == "REJECTED"


# --- the stage --------------------------------------------------------------------


def test_the_planner_drafts_the_plan_and_its_cost_is_recorded(
    engine: Engine, settings: Settings, planning_job: UUID
) -> None:
    run_planner(engine, settings, FakeBackend())
    assert one(engine, "SELECT status FROM jobs WHERE id = :id", id=planning_job).status == "PLAN_REVIEW"
    manifest = one(engine, "SELECT manifest, planner_version, plan_error FROM kit_manifests")
    assert manifest.manifest["style"] == "white panels"
    assert manifest.manifest["parts"][0]["key"] == "thruster"
    assert manifest.planner_version.startswith("m@")
    assert manifest.plan_error is None
    cost = one(engine, "SELECT kind, provider, cost_usd FROM cost_events")
    assert (cost.kind, cost.provider) == ("api_call", "anthropic")
    assert float(cost.cost_usd) > 0


@pytest.mark.parametrize(
    ("backend", "why", "billed"),
    [
        (None, NO_PLANNER, False),
        (FakeBackend(LlmError("down")), "down", False),
        (FakeBackend({"style": "", "grid_m": None, "parts": [PART]}), "unusable draft", True),
    ],
)
def test_without_a_draft_the_gate_opens_with_one_row_and_says_why(
    client, engine: Engine, settings: Settings, planning_job: UUID, backend, why: str, billed: bool
) -> None:
    run_planner(engine, settings, backend)
    assert one(engine, "SELECT status FROM jobs WHERE id = :id", id=planning_job).status == "PLAN_REVIEW"
    manifest = one(engine, "SELECT manifest, plan_error FROM kit_manifests")
    assert why in manifest.plan_error
    assert manifest.manifest["parts"][0]["prompt"] == "a wooden crate"
    assert bool(rows(engine, "SELECT 1 FROM cost_events")) is billed
    assert why in client.get("/gates/plan").text


def test_a_job_killed_while_planning_stays_killed(engine: Engine, settings: Settings, planning_job: UUID) -> None:
    with engine.begin() as conn:
        conn.execute(text("UPDATE jobs SET status = 'KILLED' WHERE id = :id"), {"id": planning_job})
    run_planner(engine, settings, FakeBackend())
    assert one(engine, "SELECT status FROM jobs WHERE id = :id", id=planning_job).status == "KILLED"
    assert rows(engine, "SELECT 1 FROM kit_manifests") == []


# --- the gate ---------------------------------------------------------------------


def test_the_gate_shows_the_table_and_the_anchor(client, plan_job: UUID) -> None:
    page = client.get("/gates/plan").text
    assert 'value="Thruster"' in page
    assert ANCHOR in page
    assert 'name="style"' in page
    assert 'name="part-3-name"' in page  # the spare parts, under Add parts
    assert ">bottom</option>" in page  # the origin in words, not min / mid / max


def test_remove_drops_a_part(client, engine: Engine, plan_job: UUID) -> None:
    form = table(decision="save", **{"part-1-name": "Fin", "part-1-prompt": "a fin", "part-1-size": "0.5",
                                     "part-1-profile": "prop", "part-1-count": "1", "part-1-pivot-x": "mid",
                                     "part-1-pivot-y": "min", "part-1-pivot-z": "mid", "part-0-remove": "1"})
    assert client.post(f"/gates/plan/{plan_job}", data=form).status_code == 303
    assert [p["name"] for p in one(engine, "SELECT manifest FROM kit_manifests").manifest["parts"]] == ["Fin"]


def test_the_gate_is_empty_once_nothing_waits(client, concept_job: UUID) -> None:
    assert "No kits are waiting at the plan gate" in client.get("/gates/plan").text


def test_save_keeps_a_valid_edit_and_decides_nothing(client, engine: Engine, plan_job: UUID) -> None:
    response = client.post(f"/gates/plan/{plan_job}", data=table(**{"part-0-count": "6", "decision": "save"}))
    assert response.status_code == 303
    manifest = one(engine, "SELECT manifest FROM kit_manifests").manifest
    assert manifest["parts"][0]["count"] == 6
    assert manifest["parts"][0]["prompt"] == "one thruster"
    assert one(engine, "SELECT status FROM jobs WHERE id = :id", id=plan_job).status == "PLAN_REVIEW"
    assert [d.gate for d in rows(engine, "SELECT gate FROM gate_decisions")] == ["concept"]


def test_a_bad_edit_is_named_and_the_table_comes_back_as_typed(client, engine: Engine, plan_job: UUID) -> None:
    response = client.post(f"/gates/plan/{plan_job}", data=table(**{"part-0-size": "huge", "decision": "save"}))
    assert response.status_code == 422
    assert "size must be a positive number" in response.text
    assert 'value="huge"' in response.text
    assert ">one thruster</textarea>" in response.text
    assert one(engine, "SELECT manifest FROM kit_manifests").manifest["parts"][0]["prompt"] == "a single thruster"


def test_a_grid_box_unlike_what_gets_drawn_is_warned_about(client, plan_job: UUID) -> None:
    form = table(grid_m="0.5", decision="save", **{"part-0-width": "2", "part-0-height": "3", "part-0-depth": "0.25"})
    assert client.post(f"/gates/plan/{plan_job}", data=form).status_code == 303
    assert "outside what gets drawn" in client.get("/gates/plan").text


def test_plan_again_keeps_what_was_turned_down_and_asks_again(
    client, engine: Engine, settings: Settings, plan_job: UUID
) -> None:
    client.post(f"/gates/plan/{plan_job}", data=table(decision="regenerate", reason="too few parts"))
    assert one(engine, "SELECT status FROM jobs WHERE id = :id", id=plan_job).status == "PLANNING"
    decision = one(engine, "SELECT decision, reason, subject FROM gate_decisions WHERE gate = 'plan'")
    assert decision.decision == "regenerate"
    assert decision.reason == "too few parts"
    assert decision.subject["plan"]["parts"][0]["name"] == "Thruster"

    new = {**GOOD_REPLY, "style": "red panels"}
    run_planner(engine, settings, FakeBackend(new))
    assert one(engine, "SELECT manifest FROM kit_manifests").manifest["style"] == "red panels"
    assert len(rows(engine, "SELECT 1 FROM kit_manifests")) == 1


def test_kill_stops_the_job(client, engine: Engine, plan_job: UUID) -> None:
    client.post(f"/gates/plan/{plan_job}", data=table(decision="kill", reason="not worth it"))
    assert one(engine, "SELECT status FROM jobs WHERE id = :id", id=plan_job).status == "KILLED"
    assert one(engine, "SELECT decision FROM gate_decisions WHERE gate = 'plan'").decision == "kill"


@pytest.mark.parametrize("decision", ["regenerate", "kill"])
def test_sending_back_needs_a_reason(client, engine: Engine, plan_job: UUID, decision: str) -> None:
    page = client.post(f"/gates/plan/{plan_job}", data=table(decision=decision, reason=" "), follow_redirects=True).text
    assert f"say why you chose {decision}" in page
    assert one(engine, "SELECT status FROM jobs WHERE id = :id", id=plan_job).status == "PLAN_REVIEW"


def test_a_decided_plan_cannot_be_decided_again(client, plan_job: UUID) -> None:
    client.post(f"/gates/plan/{plan_job}", data=table(decision="kill", reason="r"))
    page = client.post(f"/gates/plan/{plan_job}", data=table(decision="save"), follow_redirects=True).text
    assert "this plan was already decided" in page


def test_no_such_job_is_a_404(client) -> None:
    assert client.post(f"/gates/plan/{UUID(int=1)}", data=table(decision="save")).status_code == 404


def test_cancelling_works_while_planning_and_at_the_plan_gate(engine: Engine, plan_job: UUID) -> None:
    from assetpipe.cancel import cancel_job

    with engine.begin() as conn:
        cancel_job(conn, plan_job, "changed my mind")
    assert one(engine, "SELECT status FROM jobs WHERE id = :id", id=plan_job).status == "KILLED"


def test_a_dead_plan_task_fails_the_job(engine: Engine, settings: Settings, planning_job: UUID, tmp_path: Path) -> None:
    def boom(ctx):
        raise RuntimeError("no image")

    with engine.begin() as conn:
        register_worker(conn, settings.worker_id, "test", 1)
        conn.execute(text("UPDATE tasks SET max_attempts = 1 WHERE job_id = :id"), {"id": planning_job})
    assert run_once(engine, settings, {"kit_plan": boom})
    assert one(engine, "SELECT status FROM jobs WHERE id = :id", id=planning_job).status == "FAILED"
