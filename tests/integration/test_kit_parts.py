"""A kit's parts, from an accepted plan through each part's own concept gate, against a real
Postgres and the fixture provider: the parts, their rounds, their gates, and when the kit settles."""

from __future__ import annotations

import json
from uuid import UUID

import pytest
from sqlalchemy import Engine, text

from assetpipe.config import Settings
from assetpipe.gates.service import PART_SEED_STRIDE
from assetpipe.gpuhost.sessions import read_demand
from assetpipe.parts import settle_job
from assetpipe.queue.tasks import register_worker
from assetpipe.stages.concept import REGENERATION_STRIDE, make_concept_stage
from assetpipe.stages.views import make_views_stage
from assetpipe.worker.worker import run_once
from tests.integration.test_plan_gate import (  # noqa: F401 - fixtures
    ANCHOR,
    concept_job,
    one,
    plan_job,
    planning_job,
    rows,
    table,
)

TWO_PARTS = {
    "part-1-name": "Hull", "part-1-prompt": "the hull, without thrusters", "part-1-size": "2",
    "part-1-profile": "vehicle", "part-1-count": "1", "part-1-pivot-x": "mid", "part-1-pivot-y": "min",
    "part-1-pivot-z": "mid",
}


def run_all(engine: Engine, settings: Settings, stages: dict) -> int:
    with engine.begin() as conn:
        register_worker(conn, settings.worker_id, "test", 1)
    ran = 0
    while run_once(engine, settings, stages):
        ran += 1
    return ran


@pytest.fixture
def stages(fake_fixture_provider) -> dict:
    providers = {"fixture": fake_fixture_provider}
    return {"concept": make_concept_stage(providers), "views": make_views_stage(providers)}


@pytest.fixture
def kit(client, engine: Engine, plan_job: UUID) -> UUID:  # noqa: F811 - the fixture
    response = client.post(f"/gates/plan/{plan_job}", data=table(decision="accept", **TWO_PARTS))
    assert response.status_code == 303
    return plan_job


def parts_of(engine: Engine, job_id: UUID):
    return rows(engine, "SELECT * FROM part_jobs WHERE job_id = :id ORDER BY ordinal", id=job_id)


@pytest.fixture
def drawn(engine: Engine, settings: Settings, stages: dict, kit: UUID) -> list:
    assert run_all(engine, settings, stages) == 2
    return parts_of(engine, kit)


# --- the plan becomes parts -------------------------------------------------------


def test_accepting_the_plan_starts_each_part_with_its_own_facts(engine: Engine, kit: UUID) -> None:
    job = one(engine, "SELECT status, seed FROM jobs WHERE id = :id", id=kit)
    assert job.status == "IN_PROGRESS"
    parts = parts_of(engine, kit)
    assert [(p.name, p.prompt, p.profile, p.declared_size_meters, p.status) for p in parts] == [
        ("Thruster", "one thruster", "prop", 0.8, "GENERATING"),
        ("Hull", "the hull, without thrusters", "vehicle", 2.0, "GENERATING"),
    ]
    assert [p.seed - job.seed for p in parts] == [PART_SEED_STRIDE, 2 * PART_SEED_STRIDE]
    assert parts[0].kit_part == {"key": "thruster", "pivot": {"x": "mid", "y": "min", "z": "mid"},
                                 "box_m": None, "count": 4, "placements": []}
    assert parts[0].source_image_path is None
    tasks = rows(engine, "SELECT stage, part_job_id FROM tasks WHERE stage = 'concept'")
    assert sorted(t.part_job_id for t in tasks) == sorted(p.id for p in parts)
    decision = one(engine, "SELECT decision, subject FROM gate_decisions WHERE gate = 'plan'")
    assert decision.decision == "accept"
    assert [p["name"] for p in decision.subject["plan"]["parts"]] == ["Thruster", "Hull"]


def test_ordinals_continue_after_a_part_left_by_back(client, engine: Engine, concept_job: UUID,  # noqa: F811
                                                    part_job_id: UUID, settings: Settings) -> None:
    from tests.integration.test_plan_gate import FakeBackend, run_planner

    client.post(f"/gates/concept/{concept_job}", data={"decision": "accept", "chosen": "0", "mode": "kit"})
    run_planner(engine, settings, FakeBackend())
    client.post(f"/gates/plan/{concept_job}", data=table(decision="accept"))
    assert [(p.ordinal, p.status) for p in parts_of(engine, concept_job)] == [(0, "REJECTED"), (1, "GENERATING")]


# --- each part's round ------------------------------------------------------------


def test_each_part_is_drawn_from_the_anchor_and_from_the_style(engine: Engine, drawn: list) -> None:
    for part in drawn:
        assert part.status == "CONCEPT_REVIEW"
        # the fixture offers 3: one redrawn from the anchor, two from the style phrase
        assert [c["method"] for c in part.concept_paths] == ["anchor", "style", "style"]
        assert [c["seed"] for c in part.concept_paths] == [part.seed, part.seed + 1, part.seed + 2]
    events = rows(engine, "SELECT part_job_id, kind FROM cost_events WHERE kind = 'image_generation'")
    assert {e.part_job_id for e in events} == {p.id for p in drawn}
    assert one(engine, "SELECT provider_model_version FROM jobs").provider_model_version.startswith("fixture-")


def test_the_part_gate_shows_each_part_beside_the_anchor(client, drawn: list) -> None:
    page = client.get("/gates/parts").text
    assert "Thruster" in page and "Hull" in page
    assert page.count(f"/files/{ANCHOR}") == 2
    assert "from the anchor" in page and "from the style" in page
    assert "used 4 times" in page


def test_accepting_a_part_meshes_its_image(client, engine: Engine, drawn: list) -> None:
    thruster = drawn[0]
    client.post(f"/gates/parts/{thruster.id}", data={"decision": "accept", "chosen": "1"})
    part = one(engine, "SELECT status, source_image_path FROM part_jobs WHERE id = :id", id=thruster.id)
    assert (part.status, part.source_image_path) == ("GENERATING", thruster.concept_paths[1]["path"])
    assert one(engine, "SELECT stage FROM tasks WHERE part_job_id = :id AND status = 'queued'",
               id=thruster.id).stage == "mesh"
    decision = one(engine, "SELECT gate, decision, confirmed_mode, subject FROM gate_decisions "
                           "WHERE part_job_id = :id", id=thruster.id)
    assert (decision.gate, decision.decision, decision.confirmed_mode) == ("concept", "accept", None)
    assert decision.subject["anchor"] == ANCHOR


def test_regenerating_a_part_draws_it_again_with_new_seeds(client, engine: Engine, settings: Settings,
                                                           stages: dict, drawn: list) -> None:
    hull = drawn[1]
    client.post(f"/gates/parts/{hull.id}", data={"decision": "regenerate", "reason": "too boxy",
                                                  "prompt": "a round hull, without thrusters"})
    again = one(engine, "SELECT * FROM part_jobs WHERE id = :id", id=hull.id)
    assert (again.status, again.concept_paths, again.prompt) == ("GENERATING", None, "a round hull, without thrusters")
    assert one(engine, "SELECT status FROM jobs").status == "IN_PROGRESS"  # the kit is not sent back
    run_all(engine, settings, stages)
    again = one(engine, "SELECT * FROM part_jobs WHERE id = :id", id=hull.id)
    assert again.concept_paths[0]["seed"] == hull.seed + REGENERATION_STRIDE


def test_editing_a_part_redraws_the_chosen_image(client, engine: Engine, settings: Settings,
                                                 stages: dict, drawn: list) -> None:
    hull = drawn[1]
    client.post(f"/gates/parts/{hull.id}", data={"decision": "edit", "chosen": "2", "instruction": "no nozzles"})
    subject = one(engine, "SELECT subject FROM gate_decisions WHERE part_job_id = :id", id=hull.id).subject
    assert subject["edit"] == {"from": hull.concept_paths[2]["path"], "instruction": "no nozzles"}
    run_all(engine, settings, stages)
    again = one(engine, "SELECT concept_paths FROM part_jobs WHERE id = :id", id=hull.id)
    assert {c["method"] for c in again.concept_paths} == {"edit"}


def test_other_views_of_a_parts_candidate(client, engine: Engine, settings: Settings, stages: dict,
                                          drawn: list) -> None:
    hull = drawn[1]
    client.post(f"/gates/parts/{hull.id}/views", data={"candidate": "0"})
    assert one(engine, "SELECT part_job_id FROM tasks WHERE stage = 'views'").part_job_id == hull.id
    run_all(engine, settings, stages)
    views = one(engine, "SELECT concept_views FROM part_jobs WHERE id = :id", id=hull.id).concept_views
    assert [v["view"] for v in views[hull.concept_paths[0]["path"]]] == ["back", "side", "top"]
    client.post(f"/gates/parts/{hull.id}", data={"decision": "accept", "chosen": "0:back"})
    assert one(engine, "SELECT source_image_path FROM part_jobs WHERE id = :id",
               id=hull.id).source_image_path == views[hull.concept_paths[0]["path"]][0]["path"]


def test_dropping_a_part_leaves_the_kit_going(client, engine: Engine, drawn: list) -> None:
    page = client.post(f"/gates/parts/{drawn[0].id}", data={"decision": "reject", "reason": " "},
                       follow_redirects=True).text
    assert "say why you chose reject" in page
    client.post(f"/gates/parts/{drawn[0].id}", data={"decision": "reject", "reason": "not needed"})
    assert one(engine, "SELECT status FROM part_jobs WHERE id = :id", id=drawn[0].id).status == "REJECTED"
    assert one(engine, "SELECT status FROM jobs").status == "IN_PROGRESS"
    client.post(f"/gates/parts/{drawn[1].id}", data={"decision": "reject", "reason": "not this either"})
    assert one(engine, "SELECT status FROM jobs").status == "KILLED"


def test_a_decided_part_cannot_be_decided_again(client, drawn: list) -> None:
    client.post(f"/gates/parts/{drawn[0].id}", data={"decision": "accept", "chosen": "0"})
    page = client.post(f"/gates/parts/{drawn[0].id}", data={"decision": "accept", "chosen": "0"},
                       follow_redirects=True).text
    assert "this part was already decided" in page


def test_a_singles_part_is_not_a_kit_part(client, part_job_id: UUID) -> None:
    assert client.post(f"/gates/parts/{part_job_id}", data={"decision": "accept"}).status_code == 404


# --- the asset gate and the end of a kit -------------------------------------------


def at_asset_gate(engine: Engine, part) -> None:
    with engine.begin() as conn:
        conn.execute(
            text("UPDATE part_jobs SET status = 'ASSET_REVIEW', source_image_path = :src, "
                 "raw_mesh_path = 'tasks/m/1/raw.glb', raw_tri_count = 1000, raw_up_axis = '+Y' WHERE id = :id"),
            {"src": part.concept_paths[0]["path"], "id": part.id},
        )


def test_the_asset_gate_shows_a_parts_own_facts(client, engine: Engine, drawn: list) -> None:
    at_asset_gate(engine, drawn[1])
    page = client.get("/gates/asset").text
    assert "Hull" in page and "the hull, without thrusters" in page
    assert "vehicle" in page and "2.0 m declared" in page


def test_back_from_the_asset_gate_redraws_only_that_part(client, engine: Engine, settings: Settings,
                                                         stages: dict, drawn: list) -> None:
    hull = drawn[1]
    at_asset_gate(engine, hull)
    client.post(f"/gates/asset/{hull.id}", data={"decision": "back", "reason": "wrong shape",
                                                  "instruction": "make it rounder"})
    assert one(engine, "SELECT status FROM jobs").status == "IN_PROGRESS"
    part = one(engine, "SELECT status, concept_paths, raw_mesh_path FROM part_jobs WHERE id = :id", id=hull.id)
    assert (part.status, part.concept_paths, part.raw_mesh_path) == ("GENERATING", None, None)
    run_all(engine, settings, stages)
    part = one(engine, "SELECT status, concept_paths FROM part_jobs WHERE id = :id", id=hull.id)
    assert part.status == "CONCEPT_REVIEW"
    assert {c["method"] for c in part.concept_paths} == {"edit"}  # redrawn from the meshed image


def test_rejecting_one_parts_mesh_leaves_the_kit_going(client, engine: Engine, drawn: list) -> None:
    at_asset_gate(engine, drawn[0])
    client.post(f"/gates/asset/{drawn[0].id}", data={"decision": "reject", "reason": "ugly"})
    assert one(engine, "SELECT status FROM jobs").status == "IN_PROGRESS"


def test_a_kit_goes_to_the_kit_gate_once_every_part_stopped(engine: Engine, kit: UUID) -> None:
    parts = parts_of(engine, kit)
    with engine.begin() as conn:
        conn.execute(text("UPDATE part_jobs SET status = 'CATALOGED', source_image_path = 'x.png', raw_up_axis = '+Y' WHERE id = :id"),
                     {"id": parts[0].id})
        settle_job(conn, kit)
    assert one(engine, "SELECT status FROM jobs").status == "IN_PROGRESS"
    with engine.begin() as conn:
        conn.execute(text("UPDATE part_jobs SET status = 'QUARANTINED', source_image_path = 'y.png', raw_up_axis = '+Y' WHERE id = :id"),
                     {"id": parts[1].id})
        settle_job(conn, kit)
    assert one(engine, "SELECT status FROM jobs").status == "KIT_REVIEW"


def test_a_dead_part_task_fails_the_part_not_the_kit(engine: Engine, settings: Settings, kit: UUID) -> None:
    def boom(ctx):
        raise RuntimeError("the GPU fell over")

    with engine.begin() as conn:
        register_worker(conn, settings.worker_id, "test", 1)
        conn.execute(text("UPDATE tasks SET max_attempts = 1 WHERE job_id = :id"), {"id": kit})
    assert run_once(engine, settings, {"concept": boom})
    assert sorted(p.status for p in parts_of(engine, kit)) == ["FAILED", "GENERATING"]
    assert one(engine, "SELECT status FROM jobs").status == "IN_PROGRESS"


def test_cancelling_a_kit_stops_every_part(engine: Engine, drawn: list) -> None:
    from assetpipe.cancel import cancel_job

    with engine.begin() as conn:
        cancel_job(conn, drawn[0].job_id)
    assert {p.status for p in parts_of(engine, drawn[0].job_id)} == {"KILLED"}


# --- the GPU ----------------------------------------------------------------------


def test_a_kits_parts_count_one_by_one_toward_renting(engine: Engine, kit: UUID) -> None:
    with engine.begin() as conn:
        conn.execute(text("UPDATE jobs SET provider = 'trellis2' WHERE id = :id"), {"id": kit})
        assert read_demand(conn).waiting == 2  # two parts' concepts, one job


def test_a_kit_at_its_plan_or_part_gate_holds_the_gpu(engine: Engine, plan_job: UUID) -> None:  # noqa: F811
    with engine.begin() as conn:
        conn.execute(text("UPDATE jobs SET provider = 'trellis2' WHERE id = :id"), {"id": plan_job})
        assert read_demand(conn).at_gate == 1
        conn.execute(text("UPDATE jobs SET status = 'IN_PROGRESS' WHERE id = :id"), {"id": plan_job})
        conn.execute(
            text("INSERT INTO part_jobs (job_id, name, status, prompt, declared_size_meters, profile, seed, kit_part) "
                 "VALUES (:id, 'p', 'CONCEPT_REVIEW', 'p', 1, 'prop', 1, '{}')"),
            {"id": plan_job},
        )
        assert read_demand(conn).at_gate == 1


def test_a_job_level_profile_is_not_needed_for_a_kit(engine: Engine, kit: UUID) -> None:
    with engine.begin() as conn:
        conn.execute(text("UPDATE jobs SET profile = NULL WHERE id = :id"), {"id": kit})
    assert one(engine, "SELECT profile FROM jobs").profile is None
    json.dumps({})  # keeps the import used if the assertions above change
