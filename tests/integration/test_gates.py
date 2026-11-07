"""The concept and asset gates, through Flask's test client and a real Postgres.

Each decision is checked for all three of its effects: the gate_decisions
row (with what was shown), the job or part status, and the next task.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from uuid import UUID

import pytest
from sqlalchemy import Engine, text

from assetpipe.config import Settings
from assetpipe.queue.tasks import register_worker
from assetpipe.stages.concept import make_concept_stage
from assetpipe.worker.worker import run_once

PROMPT = "a wooden crate"  # what the conftest job_id fixture stores


def put(settings: Settings, stored: str, content: bytes = b"x") -> str:
    path = settings.storage_dir / stored
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(content)
    return stored


@pytest.fixture
def candidates(settings: Settings) -> list[dict]:
    return [
        {"path": put(settings, f"tasks/c/1/concept-{i}.png", f"img{i}".encode()), "seed": 42 + i}
        for i in range(3)
    ]


@pytest.fixture
def concept_job(engine: Engine, job_id: UUID, candidates: list[dict]) -> UUID:
    """A job the concept stage has finished: waiting at the concept gate."""
    with engine.begin() as conn:
        conn.execute(
            text(
                "UPDATE jobs SET status = 'CONCEPT_REVIEW', concept_paths = CAST(:c AS jsonb) "
                "WHERE id = :id"
            ),
            {"c": json.dumps(candidates), "id": job_id},
        )
    return job_id


@pytest.fixture
def asset_part(engine: Engine, settings: Settings, job_id: UUID, part_job_id: UUID) -> UUID:
    """A part the mesh stage has finished: waiting at the asset gate."""
    concept = put(settings, "tasks/c/1/concept-0.png")
    mesh = put(settings, "tasks/m/1/raw.glb", b"glTF")
    with engine.begin() as conn:
        conn.execute(
            text(
                "UPDATE jobs SET status = 'IN_PROGRESS', confirmed_mode = 'single', "
                "selected_concept_path = :c WHERE id = :id"
            ),
            {"c": concept, "id": job_id},
        )
        conn.execute(
            text(
                "UPDATE part_jobs SET status = 'ASSET_REVIEW', source_image_path = :c, "
                "raw_mesh_path = :m, raw_tri_count = 121073, raw_up_axis = '+Z' WHERE id = :id"
            ),
            {"c": concept, "m": mesh, "id": part_job_id},
        )
    return part_job_id


def one(engine: Engine, sql: str, **params):
    with engine.connect() as conn:
        return conn.execute(text(sql), params).one()


def rows(engine: Engine, sql: str, **params):
    with engine.connect() as conn:
        return conn.execute(text(sql), params).all()


def decide(client, url: str, **form) -> str:
    """Post a decision and return the page it redirects to (flash message included)."""
    response = client.post(url, data=form)
    assert response.status_code == 303
    return client.get(response.headers["Location"]).get_data(as_text=True)


# --- concept gate ---------------------------------------------------------------------


def set_job(engine: Engine, job_id: UUID, **values) -> None:
    assignments = ", ".join(f"{k} = :{k}" for k in values)
    with engine.begin() as conn:
        conn.execute(text(f"UPDATE jobs SET {assignments} WHERE id = :id"), {**values, "id": job_id})


def suggest(engine: Engine, job_id: UUID, mode: str, profile: str) -> None:
    set_job(
        engine, job_id, classifier_status="ok", classifier_version="keywords-1",
        suggested_mode=mode, suggested_profile=profile, suggestion_reason="tree → foliage",
    )


def checked(page: str, name: str) -> list[str]:
    return re.findall(rf'name="{name}" value="(\w+)"\s*checked', page)


def test_concept_page_shows_candidates_and_never_preselects_unasked(
    client, engine: Engine, concept_job: UUID, candidates: list[dict]
) -> None:
    set_job(engine, concept_job, requested_mode="unspecified", requested_profile=None)
    page = client.get("/gates/concept").get_data(as_text=True)
    assert PROMPT in page
    for candidate in candidates:
        assert f"/files/{candidate['path']}" in page
    assert "checked" not in page  # nothing requested, nothing suggested: nothing pre-selected
    assert "Suggestion pending" in page
    assert 'value="kit" disabled' in page
    assert 'name="profile" value="foliage"' in page and 'name="profile" value="prop"' in page


def test_the_suggestion_preselects_what_was_not_requested(
    client, engine: Engine, concept_job: UUID
) -> None:
    set_job(engine, concept_job, requested_mode="unspecified", requested_profile=None)
    suggest(engine, concept_job, "single", "foliage")
    page = client.get("/gates/concept").get_data(as_text=True)
    assert checked(page, "mode") == ["single"]
    assert checked(page, "profile") == ["foliage"]
    assert "keywords-1" in page and "tree → foliage" in page


def test_what_was_requested_wins_over_the_suggestion(
    client, engine: Engine, concept_job: UUID
) -> None:
    set_job(engine, concept_job, requested_profile="prop")
    suggest(engine, concept_job, "single", "foliage")
    page = client.get("/gates/concept").get_data(as_text=True)
    assert checked(page, "profile") == ["prop"]


def test_a_failed_classifier_is_shown_and_the_gate_still_works(
    client, engine: Engine, concept_job: UUID
) -> None:
    set_job(engine, concept_job, classifier_status="failed", requested_profile=None)
    page = client.get("/gates/concept").get_data(as_text=True)
    assert "the classifier failed" in page
    assert checked(page, "profile") == []
    decide(client, f"/gates/concept/{concept_job}", decision="accept", chosen="0",
           mode="single", profile="prop")
    assert one(engine, "SELECT status FROM jobs WHERE id = :id", id=concept_job).status == "IN_PROGRESS"


def test_accept_creates_the_part_and_queues_its_mesh(
    client, engine: Engine, concept_job: UUID, candidates: list[dict]
) -> None:
    set_job(engine, concept_job, profile=None, requested_profile="prop")
    suggest(engine, concept_job, "single", "foliage")
    page = decide(
        client, f"/gates/concept/{concept_job}",
        decision="accept", chosen="1", mode="single", profile="foliage",  # a submitted profile changed
    )
    assert "accept: recorded" in page

    chosen = candidates[1]["path"]
    job = one(
        engine,
        "SELECT status, confirmed_mode, profile, selected_concept_path FROM jobs WHERE id = :id",
        id=concept_job,
    )
    assert tuple(job) == ("IN_PROGRESS", "single", "foliage", chosen)

    part = one(engine, "SELECT id, name, source_image_path, status FROM part_jobs WHERE job_id = :id", id=concept_job)
    assert (part.name, part.source_image_path, part.status) == ("whole", chosen, "GENERATING")
    task = one(engine, "SELECT stage, part_job_id FROM tasks WHERE job_id = :id", id=concept_job)
    assert tuple(task) == ("mesh", part.id)

    decision = one(engine, "SELECT decision, decided_by, confirmed_mode, subject FROM gate_decisions")
    assert (decision.decision, decision.decided_by, decision.confirmed_mode) == ("accept", "user", "single")
    assert decision.subject == {
        "prompt": PROMPT, "candidates": candidates, "views": {}, "chosen": chosen,
        "requested_mode": "single", "requested_profile": "prop",
        "suggestion": {
            "mode": "single", "profile": "foliage", "reason": "tree → foliage",
            "version": "keywords-1",
        },
        "chosen_profile": "foliage",
    }


def test_a_second_submit_is_refused_and_changes_nothing(
    client, engine: Engine, concept_job: UUID
) -> None:
    url = f"/gates/concept/{concept_job}"
    decide(client, url, decision="accept", chosen="0", mode="single", profile="prop")
    page = decide(client, url, decision="accept", chosen="2", mode="single", profile="prop")

    assert "already decided" in page
    assert len(rows(engine, "SELECT 1 FROM gate_decisions")) == 1
    assert len(rows(engine, "SELECT 1 FROM part_jobs WHERE job_id = :id", id=concept_job)) == 1


@pytest.mark.parametrize(
    ("form", "message"),
    [
        ({"chosen": "-1", "mode": "single"}, "choose one of the candidate images"),  # not the last one
        ({"chosen": "3", "mode": "single"}, "choose one of the candidate images"),
        ({"chosen": "first", "mode": "single"}, "choose one of the candidate images"),
        ({"mode": "single"}, "choose one of the candidate images"),
        ({"chosen": "0"}, "confirm the mode"),
        ({"chosen": "0", "mode": "kit"}, "kit mode is not available yet"),
        ({"chosen": "0", "mode": "single"}, "confirm the profile"),
        ({"chosen": "0", "mode": "single", "profile": "hero"}, "unknown profile &#39;hero&#39;"),
        ({"chosen": "0", "mode": "single", "profile": "../x"}, "unknown profile"),
    ],
)
def test_an_incomplete_accept_is_refused_and_writes_nothing(
    client, engine: Engine, concept_job: UUID, form: dict, message: str
) -> None:
    page = decide(client, f"/gates/concept/{concept_job}", decision="accept", **form)
    assert message in page
    assert rows(engine, "SELECT 1 FROM gate_decisions") == []
    assert one(engine, "SELECT status FROM jobs WHERE id = :id", id=concept_job).status == "CONCEPT_REVIEW"


@pytest.mark.parametrize("decision", ["regenerate", "kill"])
def test_anything_but_accept_needs_a_reason(client, engine: Engine, concept_job: UUID, decision: str) -> None:
    page = decide(client, f"/gates/concept/{concept_job}", decision=decision, reason="   ")
    assert f"say why you chose {decision}" in page
    assert rows(engine, "SELECT 1 FROM gate_decisions") == []


def test_regenerate_keeps_what_was_turned_down_and_requeues(
    client, engine: Engine, concept_job: UUID, candidates: list[dict]
) -> None:
    decide(
        client, f"/gates/concept/{concept_job}",
        decision="regenerate", reason="too modern", prompt="an old wooden crate, iron bands",
    )

    job = one(engine, "SELECT status, prompt, concept_paths FROM jobs WHERE id = :id", id=concept_job)
    assert (job.status, job.prompt, job.concept_paths) == ("QUEUED", "an old wooden crate, iron bands", None)
    stages = rows(engine, "SELECT stage FROM tasks WHERE job_id = :id ORDER BY stage", id=concept_job)
    assert [r.stage for r in stages] == ["classify", "concept"]  # a new prompt is classified again

    subject = one(engine, "SELECT subject FROM gate_decisions").subject
    # the old ones
    assert (subject["prompt"], subject["candidates"], subject["chosen"]) == (PROMPT, candidates, None)


def test_a_new_prompt_replaces_the_old_suggestion(
    client, engine: Engine, concept_job: UUID
) -> None:
    suggest(engine, concept_job, "single", "foliage")
    decide(client, f"/gates/concept/{concept_job}", decision="regenerate", reason="wrong",
           prompt="a crate")
    job = one(engine, "SELECT classifier_status, suggested_profile FROM jobs WHERE id = :id",
              id=concept_job)
    assert tuple(job) == ("not_run", None)
    # The suggestion that was shown stays on record with the decision
    assert one(engine, "SELECT subject FROM gate_decisions").subject["suggestion"]["profile"] == "foliage"


def test_regenerate_without_a_new_prompt_keeps_the_old_one(client, engine: Engine, concept_job: UUID) -> None:
    decide(client, f"/gates/concept/{concept_job}", decision="regenerate", reason="try again", prompt="  ")
    assert one(engine, "SELECT prompt FROM jobs WHERE id = :id", id=concept_job).prompt == PROMPT
    # Same prompt, so the suggestion still holds: only concepts are regenerated
    assert [r.stage for r in rows(engine, "SELECT stage FROM tasks")] == ["concept"]


def test_regenerated_concepts_really_arrive_with_new_seeds(
    client, engine: Engine, settings: Settings, fake_fixture_provider, concept_job: UUID
) -> None:
    """Gate and stage together: the regenerate rule (reset to QUEUED) holds end to end."""
    decide(client, f"/gates/concept/{concept_job}", decision="regenerate", reason="try again")
    with engine.begin() as conn:
        register_worker(conn, settings.worker_id, "test-host", 1)
    stage = make_concept_stage({"fixture": fake_fixture_provider})
    assert run_once(engine, settings, {"concept": stage}) is True

    job = one(engine, "SELECT status, seed, concept_paths FROM jobs WHERE id = :id", id=concept_job)
    assert job.status == "CONCEPT_REVIEW"
    assert job.concept_paths[0]["seed"] == job.seed + 1000


def test_kill_stops_the_job_and_queues_nothing(client, engine: Engine, concept_job: UUID) -> None:
    decide(client, f"/gates/concept/{concept_job}", decision="kill", reason="not needed any more")
    assert one(engine, "SELECT status FROM jobs WHERE id = :id", id=concept_job).status == "KILLED"
    assert rows(engine, "SELECT 1 FROM tasks") == []
    assert one(engine, "SELECT decision, reason FROM gate_decisions").reason == "not needed any more"


def test_unknown_job_is_404_and_unknown_decision_refused(client, concept_job: UUID) -> None:
    assert client.post("/gates/concept/00000000-0000-0000-0000-000000000000",
                       data={"decision": "accept"}).status_code == 404
    assert "unknown decision" in decide(client, f"/gates/concept/{concept_job}", decision="approve")


# --- asset gate -------------------------------------------------------------------------


def test_asset_page_shows_the_raw_mesh_in_model_viewer(client, asset_part: UUID) -> None:
    page = client.get("/gates/asset").get_data(as_text=True)
    assert '<model-viewer src="/files/tasks/m/1/raw.glb"' in page
    assert "121,073 triangles" in page
    assert "vendor/model-viewer-4.4.0/model-viewer.min.js" in page  # served locally, not a CDN


def test_vendored_model_viewer_is_served(client) -> None:
    response = client.get("/static/vendor/model-viewer-4.4.0/model-viewer.min.js")
    assert response.status_code == 200
    assert len(response.data) > 500_000


def test_asset_accept_queues_normalize(client, engine: Engine, job_id: UUID, asset_part: UUID) -> None:
    decide(client, f"/gates/asset/{asset_part}", decision="accept")

    assert one(engine, "SELECT status FROM part_jobs WHERE id = :id", id=asset_part).status == "PROCESSING"
    assert tuple(one(engine, "SELECT stage, part_job_id FROM tasks")) == ("normalize", asset_part)
    decision = one(engine, "SELECT gate, decision, part_job_id, subject FROM gate_decisions")
    assert (decision.gate, decision.decision, decision.part_job_id) == ("asset", "accept", asset_part)
    assert decision.subject == {
        "raw_mesh": "tasks/m/1/raw.glb",
        "raw_tri_count": 121073,
        "provider_up_axis": "+Z",
        "source": "tasks/c/1/concept-0.png",  # the image this mesh was made from
        "up_axis": "+Z",  # nothing chosen, so the provider's report stands
        "front": "front",  # nothing chosen, and a prop need not say: as generated
    }


# --- which way is up ------------------------------------------------------------------


def set_up_axis(engine: Engine, part_id: UUID, axis: str | None) -> None:
    with engine.begin() as conn:
        conn.execute(
            text("UPDATE part_jobs SET raw_up_axis = :a WHERE id = :id"), {"a": axis, "id": part_id}
        )


def test_the_reported_up_axis_is_preselected(client, asset_part: UUID) -> None:
    page = client.get("/gates/asset").get_data(as_text=True)
    assert re.search(r'value="\+Z"\s+checked', page)
    assert len(re.findall(r'name="up_axis" value="[^"]+"\s+checked', page)) == 1  # only the reported one
    assert "the generator reports +Z" in page


def test_an_unknown_up_axis_must_be_chosen_before_accepting(
    client, engine: Engine, asset_part: UUID
) -> None:
    set_up_axis(engine, asset_part, None)
    url = f"/gates/asset/{asset_part}"

    assert "choose which way is up" in decide(client, url, decision="accept")
    assert rows(engine, "SELECT 1 FROM gate_decisions") == []

    decide(client, url, decision="accept", up_axis="-Y")
    part = one(engine, "SELECT status, raw_up_axis FROM part_jobs WHERE id = :id", id=asset_part)
    assert tuple(part) == ("PROCESSING", "-Y")
    subject = one(engine, "SELECT subject FROM gate_decisions").subject
    assert (subject["provider_up_axis"], subject["up_axis"]) == (None, "-Y")


def test_the_reviewer_can_correct_the_provider(client, engine: Engine, asset_part: UUID) -> None:
    decide(client, f"/gates/asset/{asset_part}", decision="accept", up_axis="-X")
    assert one(engine, "SELECT raw_up_axis FROM part_jobs WHERE id = :id", id=asset_part).raw_up_axis == "-X"
    subject = one(engine, "SELECT subject FROM gate_decisions").subject
    assert (subject["provider_up_axis"], subject["up_axis"]) == ("+Z", "-X")  # both kept


def test_an_invalid_up_axis_is_refused(client, engine: Engine, asset_part: UUID) -> None:
    assert "unknown up direction" in decide(
        client, f"/gates/asset/{asset_part}", decision="accept", up_axis="+W"
    )
    assert rows(engine, "SELECT 1 FROM gate_decisions") == []


def test_regenerate_forgets_the_old_meshes_up_axis(client, engine: Engine, asset_part: UUID) -> None:
    decide(client, f"/gates/asset/{asset_part}", decision="regenerate", reason="lumpy")
    assert one(engine, "SELECT raw_up_axis FROM part_jobs WHERE id = :id", id=asset_part).raw_up_axis is None


def test_the_database_refuses_processing_without_an_up_axis(engine: Engine, asset_part: UUID) -> None:
    """Migration 0003's guarantee, independent of the gate code."""
    from sqlalchemy.exc import IntegrityError

    set_up_axis(engine, asset_part, None)
    with pytest.raises(IntegrityError, match="ck_part_jobs_up_known_after_review"):
        with engine.begin() as conn:
            conn.execute(
                text("UPDATE part_jobs SET status = 'PROCESSING' WHERE id = :id"), {"id": asset_part}
            )


def test_regenerate_then_reject_stops_the_job_and_keeps_both_meshes_on_record(
    client, engine: Engine, settings: Settings, job_id: UUID, asset_part: UUID
) -> None:
    """Your scenario: regenerate once, then give up on the second look."""
    decide(client, f"/gates/asset/{asset_part}", decision="regenerate", reason="hull is lumpy")

    part = one(engine, "SELECT status, raw_mesh_path FROM part_jobs WHERE id = :id", id=asset_part)
    assert (part.status, part.raw_mesh_path) == ("GENERATING", None)
    assert one(engine, "SELECT stage FROM tasks").stage == "mesh"

    # The mesh stage delivers a second mesh (simulated), back at the gate.
    second = put(settings, "tasks/m/2/raw.glb", b"glTF")
    with engine.begin() as conn:
        conn.execute(
            text("UPDATE part_jobs SET status = 'ASSET_REVIEW', raw_mesh_path = :m, raw_tri_count = 98000 WHERE id = :id"),
            {"m": second, "id": asset_part},
        )
    decide(client, f"/gates/asset/{asset_part}", decision="reject", reason="still wrong, abandoning")

    assert one(engine, "SELECT status FROM part_jobs WHERE id = :id", id=asset_part).status == "REJECTED"
    assert one(engine, "SELECT status FROM jobs WHERE id = :id", id=job_id).status == "KILLED"
    history = rows(engine, "SELECT decision, subject ->> 'raw_mesh' AS mesh FROM gate_decisions ORDER BY decided_at")
    assert [tuple(r) for r in history] == [
        ("regenerate", "tasks/m/1/raw.glb"),
        ("reject", "tasks/m/2/raw.glb"),
    ]


def test_asset_double_submit_and_missing_reason_are_refused(
    client, engine: Engine, asset_part: UUID
) -> None:
    url = f"/gates/asset/{asset_part}"
    assert "say why you chose reject" in decide(client, url, decision="reject")
    decide(client, url, decision="accept")
    assert "already decided" in decide(client, url, decision="accept")
    assert len(rows(engine, "SELECT 1 FROM gate_decisions")) == 1


# --- which side is the front (decision 0014) ------------------------------------------


def test_a_prop_preselects_the_front_as_generated(client, asset_part: UUID) -> None:
    page = client.get("/gates/asset").get_data(as_text=True)
    assert checked(page, "front") == ["front"]
    assert "Which view shows its front?" in page


def test_a_profile_with_a_front_must_choose_one(client, engine: Engine, job_id: UUID, asset_part: UUID) -> None:
    set_job(engine, job_id, profile="vehicle")
    url = f"/gates/asset/{asset_part}"
    page = client.get("/gates/asset").get_data(as_text=True)
    assert checked(page, "front") == []  # nothing pre-checked: a vehicle has a front
    assert "a vehicle has a front" in page

    assert "choose which view shows the front" in decide(client, url, decision="accept")
    assert rows(engine, "SELECT 1 FROM gate_decisions") == []

    decide(client, url, decision="accept", front="right")
    part = one(engine, "SELECT status, raw_front FROM part_jobs WHERE id = :id", id=asset_part)
    assert tuple(part) == ("PROCESSING", "right")
    assert one(engine, "SELECT subject FROM gate_decisions").subject["front"] == "right"


def test_an_unknown_front_is_refused(client, engine: Engine, asset_part: UUID) -> None:
    assert "unknown front" in decide(client, f"/gates/asset/{asset_part}", decision="accept", front="top")
    assert rows(engine, "SELECT 1 FROM gate_decisions") == []


def test_regenerate_forgets_the_old_meshes_front(client, engine: Engine, asset_part: UUID) -> None:
    with engine.begin() as conn:  # as though an earlier accept had set it
        conn.execute(text("UPDATE part_jobs SET raw_front = 'left' WHERE id = :id"), {"id": asset_part})
    decide(client, f"/gates/asset/{asset_part}", decision="regenerate", reason="lumpy")
    assert one(engine, "SELECT raw_front FROM part_jobs WHERE id = :id", id=asset_part).raw_front is None


def test_the_database_refuses_an_unknown_front(engine: Engine, asset_part: UUID) -> None:
    """Migration 0015's guarantee, independent of the gate code."""
    from sqlalchemy.exc import IntegrityError

    with pytest.raises(IntegrityError, match="ck_part_jobs_raw_front"):
        with engine.begin() as conn:
            conn.execute(text("UPDATE part_jobs SET raw_front = 'top' WHERE id = :id"), {"id": asset_part})


def test_the_job_page_shows_the_chosen_front(client, engine: Engine, job_id: UUID, asset_part: UUID) -> None:
    decide(client, f"/gates/asset/{asset_part}", decision="accept", front="back")
    page = client.get(f"/jobs/{job_id}").get_data(as_text=True)
    assert "Front: the back view" in page and "front: the back view" in page


# --- the profile picked at a regenerate (decision 0014) --------------------------------


def test_a_regenerate_keeps_the_profile_picked_and_preselects_it_next_round(
    client, engine: Engine, concept_job: UUID, candidates: list[dict]
) -> None:
    set_job(engine, concept_job, requested_profile="vehicle")
    decide(client, f"/gates/concept/{concept_job}", decision="regenerate", reason="a boat has no wheels",
           profile="prop")
    assert one(engine, "SELECT subject FROM gate_decisions").subject["chosen_profile"] == "prop"

    # The next round arrives: the gate pre-selects prop, not the requested vehicle
    with engine.begin() as conn:
        conn.execute(text("UPDATE jobs SET status = 'CONCEPT_REVIEW', concept_paths = CAST(:c AS jsonb) "
                          "WHERE id = :id"), {"c": json.dumps(candidates), "id": concept_job})
    assert checked(client.get("/gates/concept").get_data(as_text=True), "profile") == ["prop"]


def test_a_regenerate_without_a_profile_keeps_the_last_one_picked(
    client, engine: Engine, concept_job: UUID, candidates: list[dict]
) -> None:
    url = f"/gates/concept/{concept_job}"
    decide(client, url, decision="regenerate", reason="again", profile="small_item")
    with engine.begin() as conn:
        conn.execute(text("UPDATE jobs SET status = 'CONCEPT_REVIEW', concept_paths = CAST(:c AS jsonb) "
                          "WHERE id = :id"), {"c": json.dumps(candidates), "id": concept_job})
    decide(client, url, decision="regenerate", reason="and again")
    latest = one(engine, "SELECT subject FROM gate_decisions ORDER BY decided_at DESC LIMIT 1").subject
    assert latest["chosen_profile"] == "small_item"


def test_a_regenerate_with_an_unknown_profile_is_refused(client, engine: Engine, concept_job: UUID) -> None:
    page = decide(client, f"/gates/concept/{concept_job}", decision="regenerate", reason="x", profile="spaceship")
    assert "no profile named" in page and "spaceship" in page
    assert rows(engine, "SELECT 1 FROM gate_decisions") == []
