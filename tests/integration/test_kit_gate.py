"""The kit gate against a real Postgres: a kit put together once its parts stop, then shipped,
redone in part, or stopped. Through Flask's test client; kit.glb itself is
tests/blender/test_assemble_kit.py's and test_kit_assemble_stage.py's."""

from __future__ import annotations

import json
from uuid import UUID

import pytest
from sqlalchemy import Engine, text

from assetpipe.contract import CONTRACT_VERSION
from assetpipe.parts import settle_job
from assetpipe.queue.tasks import register_worker
from assetpipe.stages.kit_assemble import kit_assemble
from assetpipe.worker.worker import run_once
from tests.integration.test_kit_parts import TWO_PARTS, parts_of
from tests.integration.test_plan_gate import (  # noqa: F401 - fixtures
    concept_job,
    one,
    plan_job,
    planning_job,
    rows,
    table,
)


def ship(engine: Engine, part_id: UUID, status: str = "CATALOGED") -> None:
    """A part as the catalog stage leaves it, or stopped another way."""
    with engine.begin() as conn:
        conn.execute(text("UPDATE part_jobs SET status = :s, source_image_path = 'x.png', raw_up_axis = '+Y' "
                          "WHERE id = :id"), {"s": status, "id": part_id})
        if status == "CATALOGED":
            conn.execute(
                text("INSERT INTO assets (part_job_id, glb_path, thumbnail_path, tris_before, tris_after, "
                     "bytes_before, bytes_after, output_licence) "
                     "VALUES (:id, :glb, :thumb, 100, 50, 1000, 500, 'MIT')"),
                {"id": part_id, "glb": f"tasks/{part_id}/asset.glb", "thumb": f"tasks/{part_id}/turntable.png"},
            )


@pytest.fixture
def kit(client, engine: Engine, plan_job: UUID) -> UUID:  # noqa: F811 - the fixture
    assert client.post(f"/gates/plan/{plan_job}", data=table(decision="accept", **TWO_PARTS)).status_code == 303
    return plan_job


def settle(engine: Engine, job_id: UUID) -> None:
    with engine.begin() as conn:
        settle_job(conn, job_id)


@pytest.fixture
def at_gate(engine: Engine, kit: UUID) -> UUID:
    """Every part shipped: the kit at the gate, waiting to be put together."""
    for part in parts_of(engine, kit):
        ship(engine, part.id)
    settle(engine, kit)
    return kit


def assembled(engine: Engine, job_id: UUID, missing: tuple[str, ...] = ()) -> None:
    """As the kit_assemble stage leaves the manifest."""
    checks = [{"clause": "K5", "title": "every planned part shipped", "severity": "hard",
               "passed": not missing, "detail": {"missing": list(missing)}}]
    with engine.begin() as conn:
        conn.execute(
            text("UPDATE kit_manifests SET assembled_glb_path = 'tasks/k/kit.glb', thumbnail_path = 'tasks/k/t.png', "
                 "manifest_path = 'tasks/k/kit.json', layout = 'line', checks = CAST(:c AS jsonb), "
                 "contract_version = :v WHERE job_id = :id"),
            {"c": json.dumps(checks), "v": CONTRACT_VERSION, "id": job_id},
        )


def decisions(engine: Engine, job_id: UUID):
    return rows(engine, "SELECT decision, reason, subject FROM gate_decisions WHERE job_id = :id AND gate = 'kit' "
                        "ORDER BY decided_at", id=job_id)


# --- reaching the gate ------------------------------------------------------------


def test_a_kit_whose_parts_stopped_is_put_together_before_it_can_ship(client, engine: Engine, at_gate: UUID) -> None:
    assert one(engine, "SELECT status FROM jobs").status == "KIT_REVIEW"
    tasks = rows(engine, "SELECT stage, status, part_job_id FROM tasks WHERE stage = 'kit_assemble'")
    assert [(t.status, t.part_job_id) for t in tasks] == [("queued", None)]

    page = client.get("/gates/kit").get_data(as_text=True)
    assert "Putting the parts together" in page and "2</strong> of 2 parts shipped" in page
    assert "disabled" in page  # no Ship button yet
    response = client.post(f"/gates/kit/{at_gate}", data={"decision": "accept"})
    assert response.status_code == 303
    assert one(engine, "SELECT status FROM jobs").status == "KIT_REVIEW"


def test_the_nav_counts_kits_waiting(client, at_gate: UUID) -> None:
    assert 'aria-label="1 waiting">1</span></a>' in client.get("/gates/kit").get_data(as_text=True)


def test_the_stage_leaves_a_kit_sent_back_meanwhile(engine: Engine, settings, at_gate: UUID) -> None:
    with engine.begin() as conn:
        register_worker(conn, settings.worker_id, "test", 1)
        conn.execute(text("UPDATE jobs SET status = 'IN_PROGRESS' WHERE id = :id"), {"id": at_gate})
    assert run_once(engine, settings, {"kit_assemble": kit_assemble})
    assert one(engine, "SELECT assembled_glb_path FROM kit_manifests").assembled_glb_path is None


# --- ship ---------------------------------------------------------------------------


def test_shipping_a_whole_kit_finishes_the_job_and_lists_it_in_the_catalog(client, engine: Engine,
                                                                            at_gate: UUID) -> None:
    assembled(engine, at_gate)
    page = client.get("/gates/kit").get_data(as_text=True)
    assert "tasks/k/kit.glb" in page and "K5" in page

    assert client.post(f"/gates/kit/{at_gate}", data={"decision": "accept"}).status_code == 303
    assert one(engine, "SELECT status FROM jobs").status == "DONE"
    (d,) = decisions(engine, at_gate)
    assert d.decision == "accept" and d.subject["left_out"] == []
    assert d.subject["kit"]["glb"] == "tasks/k/kit.glb" and len(d.subject["kit"]["parts"]) == 2

    catalog = client.get("/catalog").get_data(as_text=True)
    assert "<h2>Kits</h2>" in catalog and "tasks/k/kit.json" in catalog and "kit part" in catalog
    job_page = client.get(f"/jobs/{at_gate}").get_data(as_text=True)
    assert 'id="kit-h"' in job_page and "The whole kit, every attempt included" in job_page


def test_a_missing_part_blocks_shipping_until_it_is_left_out(client, engine: Engine, kit: UUID) -> None:
    thruster, hull = parts_of(engine, kit)
    ship(engine, hull.id)
    ship(engine, thruster.id, "QUARANTINED")
    settle(engine, kit)
    assembled(engine, kit, missing=("thruster",))

    page = client.get("/gates/kit").get_data(as_text=True)
    assert "Ship without them: Thruster" in page
    client.post(f"/gates/kit/{kit}", data={"decision": "accept"})
    assert one(engine, "SELECT status FROM jobs").status == "KIT_REVIEW"

    client.post(f"/gates/kit/{kit}", data={"decision": "accept", "leave_out": "1"})
    assert one(engine, "SELECT status FROM jobs").status == "DONE"
    assert decisions(engine, kit)[-1].subject["left_out"] == ["thruster"]
    assert "Shipped without: thruster" in client.get(f"/jobs/{kit}").get_data(as_text=True)


# --- redo ---------------------------------------------------------------------------


def test_redo_adds_a_row_per_part_and_rejects_the_shipped_one(client, engine: Engine, at_gate: UUID) -> None:
    assembled(engine, at_gate)
    thruster, hull = parts_of(engine, at_gate)
    response = client.post(f"/gates/kit/{at_gate}", data={
        "decision": "regenerate", "reason": "the hull is too boxy", "redo": str(hull.id),
        f"prompt-{hull.id}": "a sleek hull, without thrusters", f"prompt-{thruster.id}": "one thruster",
    })
    assert response.status_code == 303

    assert one(engine, "SELECT status FROM jobs").status == "IN_PROGRESS"
    after = parts_of(engine, at_gate)
    assert [(p.name, p.status) for p in after] == [("Thruster", "CATALOGED"), ("Hull", "REJECTED"),
                                                   ("Hull", "GENERATING")]
    new = after[2]
    assert new.prompt == "a sleek hull, without thrusters" and new.kit_part == hull.kit_part
    assert new.seed not in {p.seed for p in after[:2]}
    assert one(engine, "SELECT count(*) AS n FROM tasks WHERE stage = 'concept' AND part_job_id = :id "
                       "AND status = 'queued'", id=new.id).n == 1
    assert one(engine, "SELECT assembled_glb_path FROM kit_manifests").assembled_glb_path is None
    (d,) = decisions(engine, at_gate)
    assert d.subject["redo"][0]["new_part_id"] == str(new.id) and d.subject["redo"][0]["was"] == "CATALOGED"

    # The redone hull's asset is kept, but no longer in the catalog's list
    assert f"tasks/{hull.id}/asset.glb" not in client.get("/catalog").get_data(as_text=True)


def test_a_redone_kit_returns_to_the_gate_with_its_new_part(engine: Engine, at_gate: UUID) -> None:
    from assetpipe.gates.service import Gates, KitDecision, RedoPart

    thruster, hull = parts_of(engine, at_gate)
    with engine.begin() as conn:
        Gates({}, settings_profiles()).decide_kit(conn, at_gate, KitDecision(
            "regenerate", reason="again", redo=(RedoPart(thruster.id),)))
    new = parts_of(engine, at_gate)[-1]
    ship(engine, new.id)
    settle(engine, at_gate)
    assert one(engine, "SELECT status FROM jobs").status == "KIT_REVIEW"
    assert one(engine, "SELECT count(*) AS n FROM tasks WHERE stage = 'kit_assemble' AND status = 'queued'").n == 2

    from assetpipe.parts import latest_kit_parts
    with engine.connect() as conn:
        latest = latest_kit_parts(conn, at_gate)
    assert [(p.name, p.id) for p in latest] == [("Thruster", new.id), ("Hull", hull.id)]  # plan order kept


@pytest.mark.parametrize("form", [{"reason": "x"}, {"redo": "not-a-part"}])
def test_redo_needs_a_ticked_part_and_a_reason(client, engine: Engine, at_gate: UUID, form: dict) -> None:
    data = {"decision": "regenerate", **form}
    if "redo" in form:
        data["redo"] = str(parts_of(engine, at_gate)[0].id)  # ticked, but no reason
    client.post(f"/gates/kit/{at_gate}", data=data)
    assert one(engine, "SELECT status FROM jobs").status == "KIT_REVIEW"
    assert len(parts_of(engine, at_gate)) == 2


def test_only_the_kits_own_newest_parts_can_be_redone(engine: Engine, at_gate: UUID) -> None:
    from assetpipe.gates.service import Gates, KitDecision, RedoPart, Refused

    thruster, _ = parts_of(engine, at_gate)
    for redo in ((RedoPart(UUID(int=7)),), (RedoPart(thruster.id), RedoPart(thruster.id))):
        with pytest.raises(Refused, match="parts of this kit"), engine.begin() as conn:
            Gates({}, settings_profiles()).decide_kit(conn, at_gate, KitDecision("regenerate", reason="x", redo=redo))


# --- stop, and assembling again ---------------------------------------------------------


def test_stopping_a_kit_cancels_its_assembly_and_keeps_its_assets(client, engine: Engine, at_gate: UUID) -> None:
    client.post(f"/gates/kit/{at_gate}", data={"decision": "kill", "reason": "does not hang together"})
    assert one(engine, "SELECT status FROM jobs").status == "KILLED"
    assert one(engine, "SELECT status FROM tasks WHERE stage = 'kit_assemble'").status == "cancelled"
    assert {p.status for p in parts_of(engine, at_gate)} == {"CATALOGED"}


def test_a_failed_assembly_can_be_tried_again(client, engine: Engine, at_gate: UUID) -> None:
    client.post(f"/gates/kit/{at_gate}/assemble")  # one is queued already: refused
    assert one(engine, "SELECT count(*) AS n FROM tasks WHERE stage = 'kit_assemble'").n == 1
    with engine.begin() as conn:
        conn.execute(text("UPDATE tasks SET status = 'dead', last_error = 'Blender crashed', finished_at = now() "
                          "WHERE stage = 'kit_assemble'"))
    assert "Blender crashed" in client.get("/gates/kit").get_data(as_text=True)
    client.post(f"/gates/kit/{at_gate}/assemble")
    assert [t.status for t in rows(engine, "SELECT status FROM tasks WHERE stage = 'kit_assemble' "
                                           "ORDER BY created_at")] == ["dead", "queued"]


def test_a_decided_kit_cannot_be_decided_again(client, engine: Engine, at_gate: UUID) -> None:
    assembled(engine, at_gate)
    client.post(f"/gates/kit/{at_gate}", data={"decision": "accept"})
    client.post(f"/gates/kit/{at_gate}", data={"decision": "kill", "reason": "x"})
    assert one(engine, "SELECT status FROM jobs").status == "DONE"
    assert client.post(f"/gates/kit/{UUID(int=1)}", data={"decision": "accept"}).status_code == 404


def settings_profiles():
    from assetpipe.config import PROJECT_ROOT

    return PROJECT_ROOT / "profiles"
