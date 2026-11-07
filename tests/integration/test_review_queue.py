"""The review queue at both gates: the batch filter, one at a time, keeping the place (decision 0013)."""

from __future__ import annotations

import json
import re
from uuid import UUID, uuid4

import pytest
from sqlalchemy import Engine, text

from assetpipe.config import Settings


def put(settings: Settings, stored: str) -> str:
    path = settings.storage_dir / stored
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"x")
    return stored


@pytest.fixture
def at_concept_gate(client, engine: Engine, settings: Settings):
    """Submit a batch and put every one of its jobs at the concept gate. Returns (batch id, job ids)."""

    def make(n: int, name: str = "props") -> tuple[str, list[UUID]]:
        made = client.post("/assets/batches", json={
            "idempotency_key": str(uuid4()), "name": name,
            "defaults": {"mode": "single", "declared_size_meters": 1},
            "text": "\n".join(f"{name} item {i}" for i in range(1, n + 1)),
        }).get_json()
        ids = [UUID(j["id"]) for j in made["jobs"]]
        with engine.begin() as conn:
            for job_id in ids:
                candidates = [{"path": put(settings, f"tasks/{job_id}/c{i}.png"), "seed": i} for i in range(2)]
                conn.execute(text("UPDATE jobs SET status = 'CONCEPT_REVIEW', concept_paths = CAST(:c AS jsonb) "
                                  "WHERE id = :id"), {"c": json.dumps(candidates), "id": job_id})
        return made["id"], ids

    return make


def shown(page: str) -> list[str]:
    """The prompts of the cards a gate page shows."""
    return re.findall(r"<h2>([^<]+)</h2>", page)


def test_the_batch_filter_shows_only_that_batch(client, at_concept_gate) -> None:
    batch, _ = at_concept_gate(2, "props")
    at_concept_gate(1, "trees")

    every = shown(client.get("/gates/concept").get_data(as_text=True))
    page = client.get(f"/gates/concept?batch={batch}").get_data(as_text=True)

    assert len(every) == 3
    assert shown(page) == ["props item 1", "props item 2"]
    assert "<strong>2</strong> waiting" in page


def test_focus_shows_one_at_a_time_oldest_first(client, at_concept_gate) -> None:
    batch, ids = at_concept_gate(3)
    page = client.get(f"/gates/concept?batch={batch}&focus=1").get_data(as_text=True)

    assert shown(page) == ["props item 1"]
    assert "1 of 3" in page
    assert f"at={ids[1]}" in page and f"at={ids[2]}" in page  # skip, and previous wrapping round
    assert "review.js" in page


def test_at_picks_the_item_and_falls_back_to_the_oldest(client, at_concept_gate) -> None:
    batch, ids = at_concept_gate(3)
    assert shown(client.get(f"/gates/concept?batch={batch}&focus=1&at={ids[2]}").get_data(as_text=True)) == [
        "props item 3"]
    assert shown(client.get(f"/gates/concept?batch={batch}&focus=1&at={uuid4()}").get_data(as_text=True)) == [
        "props item 1"]


def test_after_a_decision_the_queue_moves_to_the_next(client, at_concept_gate) -> None:
    batch, ids = at_concept_gate(3)
    page = client.get(f"/gates/concept?batch={batch}&focus=1&at={ids[1]}").get_data(as_text=True)
    following = re.search(r'name="next" value="([^"]+)"', page).group(1).replace("&amp;", "&")

    response = client.post(f"/gates/concept/{ids[1]}", data={
        "decision": "kill", "reason": "not needed", "next": following})

    assert response.status_code == 303 and response.headers["Location"] == following
    assert shown(client.get(following).get_data(as_text=True)) == ["props item 3"]


def test_a_refused_decision_stays_on_the_same_item(client, at_concept_gate) -> None:
    batch, ids = at_concept_gate(2)
    page = client.get(f"/gates/concept?batch={batch}&focus=1").get_data(as_text=True)
    here = re.search(r'name="here" value="([^"]+)"', page).group(1).replace("&amp;", "&")
    following = re.search(r'name="next" value="([^"]+)"', page).group(1).replace("&amp;", "&")

    response = client.post(f"/gates/concept/{ids[0]}", data={
        "decision": "regenerate", "reason": "", "next": following, "here": here})

    assert response.headers["Location"] == here
    assert shown(client.get(here).get_data(as_text=True)) == ["props item 1"]


def test_the_last_item_decided_leaves_an_empty_queue(client, at_concept_gate) -> None:
    batch, ids = at_concept_gate(1)
    page = client.get(f"/gates/concept?batch={batch}&focus=1").get_data(as_text=True)
    following = re.search(r'name="next" value="([^"]+)"', page).group(1).replace("&amp;", "&")

    response = client.post(f"/gates/concept/{ids[0]}", data={
        "decision": "kill", "reason": "not needed", "next": following})

    assert "No jobs are waiting at the concept gate in this batch" in client.get(
        response.headers["Location"]).get_data(as_text=True)


@pytest.mark.parametrize("target", ["https://example.com/", "//example.com/gates/concept", "/dashboard"])
def test_a_next_outside_the_gate_is_ignored(client, at_concept_gate, target: str) -> None:
    _, ids = at_concept_gate(1)
    response = client.post(f"/gates/concept/{ids[0]}", data={"decision": "kill", "reason": "x", "next": target})
    assert response.headers["Location"] == "/gates/concept"


def test_the_asset_gate_filters_by_batch_too(client, engine: Engine, settings: Settings, at_concept_gate) -> None:
    batch, ids = at_concept_gate(2)
    _, others = at_concept_gate(1, "trees")
    with engine.begin() as conn:
        for job_id in [*ids, *others]:
            image = put(settings, f"tasks/{job_id}/c0.png")
            mesh = put(settings, f"tasks/{job_id}/raw.glb")
            conn.execute(text("UPDATE jobs SET status = 'IN_PROGRESS', confirmed_mode = 'single', profile = 'prop', "
                              "selected_concept_path = :c WHERE id = :id"), {"c": image, "id": job_id})
            conn.execute(text("INSERT INTO part_jobs (job_id, name, status, source_image_path, raw_mesh_path, "
                              "raw_tri_count, raw_up_axis) VALUES (:id, 'whole', 'ASSET_REVIEW', :c, :m, 100, '+Z')"),
                         {"id": job_id, "c": image, "m": mesh})

    assert len(shown(client.get("/gates/asset").get_data(as_text=True))) == 3
    page = client.get(f"/gates/asset?batch={batch}&focus=1").get_data(as_text=True)
    assert shown(page) == ["props item 1"] and "1 of 2" in page

    batch_page = client.get(f"/batches/{batch}").get_data(as_text=True)
    assert "Review 2 at the asset gate" in batch_page
