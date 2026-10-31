"""Editing at the gates: Edit a concept, Other views, regenerate from another image or
resolution, and Back to the concept gate (migration 0009)."""

from __future__ import annotations

import json
from pathlib import Path
from uuid import UUID

import pytest
import trimesh
from sqlalchemy import Engine, text

from assetpipe.config import Settings
from assetpipe.providers.base import (
    ConceptImage,
    HealthStatus,
    MeshParams,
    ProviderCapabilities,
    RawMesh,
)
from assetpipe.queue.tasks import register_worker
from assetpipe.stages.concept import REGENERATION_STRIDE, make_concept_stage
from assetpipe.stages.mesh import make_mesh_stage
from assetpipe.stages.views import VIEWS, make_views_stage
from assetpipe.worker.worker import run_once


class Recording:
    """A provider that writes small files and records what it was asked."""

    name = "fixture"  # the conftest jobs name this provider
    model_version = "rec-1"

    def __init__(self) -> None:
        self.calls: list[tuple] = []

    def _write(self, out_dir: Path, name: str) -> Path:
        out_dir.mkdir(parents=True, exist_ok=True)
        path = out_dir / f"{name}.png"
        path.write_bytes(name.encode())
        return path

    def generate_concepts(self, prompt, n, seed, out_dir):
        self.calls.append(("concepts", prompt, n, seed))
        return [ConceptImage(self._write(out_dir, f"concept-{i}"), seed + i) for i in range(n)]

    def edit_concepts(self, image, instruction, prompt, n, seed, out_dir):
        self.calls.append(("edit", image.read_bytes(), instruction, prompt, n, seed))
        return [ConceptImage(self._write(out_dir, f"edit-{i}"), seed + i) for i in range(n)]

    def generate_views(self, image, prompt, views, seed, out_dir):
        self.calls.append(("views", image.read_bytes(), tuple(views), seed))
        return [ConceptImage(self._write(out_dir, f"view-{v}"), seed + i, view=v) for i, v in enumerate(views)]

    def generate_mesh(self, image, params: MeshParams, out_dir):
        self.calls.append(("mesh", image.read_bytes(), params))
        out_dir.mkdir(parents=True, exist_ok=True)
        path = out_dir / "raw.glb"
        trimesh.creation.box().export(path)
        return RawMesh(path=path, up_axis="+Y")

    def capabilities(self):
        return ProviderCapabilities(text_conditioning=True, pbr_output=False, poly_target=False,
                                    multi_view_input=False, max_concepts=4, output_licence="CC0-1.0",
                                    image_editing=True)

    def health(self):
        return HealthStatus(True)


@pytest.fixture(autouse=True)
def worker(engine: Engine, settings: Settings) -> None:
    with engine.begin() as conn:
        register_worker(conn, settings.worker_id, "host", 1)


@pytest.fixture
def provider() -> Recording:
    return Recording()


def put(settings: Settings, stored: str, content: bytes) -> str:
    path = settings.storage_dir / stored
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(content)
    return stored


@pytest.fixture
def candidates(settings: Settings) -> list[dict]:
    return [{"path": put(settings, f"tasks/c/1/concept-{i}.png", f"img{i}".encode()), "seed": 42 + i}
            for i in range(3)]


@pytest.fixture
def concept_job(engine: Engine, job_id: UUID, candidates: list[dict]) -> UUID:
    with engine.begin() as conn:
        conn.execute(text("UPDATE jobs SET status = 'CONCEPT_REVIEW', concept_paths = CAST(:c AS jsonb) "
                          "WHERE id = :id"), {"c": json.dumps(candidates), "id": job_id})
    return job_id


def row(engine: Engine, sql: str, **params):
    with engine.connect() as conn:
        return conn.execute(text(sql), params).one()


def accept_form(chosen: str) -> dict:
    return {"decision": "accept", "chosen": chosen, "mode": "single", "profile": "prop"}


def test_edit_redraws_the_chosen_candidate_as_the_instruction_says(
    client, engine: Engine, settings: Settings, concept_job: UUID, candidates, provider: Recording
) -> None:
    client.post(f"/gates/concept/{concept_job}",
                data={"decision": "edit", "chosen": "1", "instruction": "all eight legs visible"})
    decision = row(engine, "SELECT decision, reason, subject FROM gate_decisions WHERE job_id = :id", id=concept_job)
    assert decision.decision == "regenerate" and decision.reason == "edit: all eight legs visible"
    assert decision.subject["edit"] == {"from": candidates[1]["path"], "instruction": "all eight legs visible"}
    assert row(engine, "SELECT status FROM jobs WHERE id = :id", id=concept_job).status == "QUEUED"

    assert run_once(engine, settings, {"concept": make_concept_stage({"fixture": provider})}) is True
    kind, reference, instruction, _prompt, n, seed = provider.calls[-1]
    assert (kind, reference, instruction, n) == ("edit", b"img1", "all eight legs visible", 4)
    job = row(engine, "SELECT status, seed, concept_paths FROM jobs WHERE id = :id", id=concept_job)
    assert job.status == "CONCEPT_REVIEW" and seed == job.seed + REGENERATION_STRIDE
    assert [c["path"].rsplit("/", 1)[-1] for c in job.concept_paths] == [f"edit-{i}.png" for i in range(4)]


def test_an_edit_needs_an_instruction(client, engine: Engine, concept_job: UUID) -> None:
    client.post(f"/gates/concept/{concept_job}", data={"decision": "edit", "chosen": "1", "instruction": " "})
    assert row(engine, "SELECT status FROM jobs WHERE id = :id", id=concept_job).status == "CONCEPT_REVIEW"


def test_a_plain_regenerate_says_only_the_seed_changed(client, concept_job: UUID) -> None:
    page = client.post(f"/gates/concept/{concept_job}", data={"decision": "regenerate", "reason": "meh"},
                       follow_redirects=True).get_data(as_text=True)
    assert "Only the seed changed" in page


def test_other_views_are_drawn_from_the_candidate_and_can_be_accepted(
    client, engine: Engine, settings: Settings, concept_job: UUID, candidates, provider: Recording
) -> None:
    client.post(f"/gates/concept/{concept_job}/views", data={"candidate": "0"})
    job = row(engine, "SELECT concept_views FROM jobs WHERE id = :id", id=concept_job)
    assert job.concept_views == {candidates[0]["path"]: []}
    assert "drawing the other views" in client.get("/gates/concept").get_data(as_text=True)
    task = row(engine, "SELECT stage, part_job_id FROM tasks WHERE job_id = :id", id=concept_job)
    assert (task.stage, task.part_job_id) == ("views", None)

    assert run_once(engine, settings, {"views": make_views_stage({"fixture": provider})}) is True
    assert provider.calls[-1] == ("views", b"img0", VIEWS, candidates[0]["seed"])
    views = row(engine, "SELECT concept_views FROM jobs WHERE id = :id", id=concept_job).concept_views
    assert [v["view"] for v in views[candidates[0]["path"]]] == list(VIEWS)

    client.post(f"/gates/concept/{concept_job}", data=accept_form("0:top"))
    top = next(v["path"] for v in views[candidates[0]["path"]] if v["view"] == "top")
    assert row(engine, "SELECT source_image_path FROM part_jobs WHERE job_id = :id", id=concept_job)[0] == top


def test_views_drawn_after_the_gate_moved_on_are_not_stored(
    client, engine: Engine, settings: Settings, concept_job: UUID, provider: Recording
) -> None:
    client.post(f"/gates/concept/{concept_job}/views", data={"candidate": "0"})
    client.post(f"/gates/concept/{concept_job}", data=accept_form("1"))
    run_once(engine, settings, {"views": make_views_stage({"fixture": provider})})
    assert provider.calls == []  # it saw the job decided and drew nothing
    assert list(row(engine, "SELECT concept_views FROM jobs WHERE id = :id", id=concept_job)[0].values()) == [[]]


@pytest.fixture
def at_asset_gate(client, engine: Engine, settings: Settings, concept_job: UUID, provider: Recording) -> UUID:
    """The job accepted on candidate 0 and meshed: its part waits at the asset gate."""
    client.post(f"/gates/concept/{concept_job}", data=accept_form("0"))
    assert run_once(engine, settings, {"mesh": make_mesh_stage({"fixture": provider})}) is True
    return row(engine, "SELECT id FROM part_jobs WHERE job_id = :id", id=concept_job).id


def test_regenerate_from_another_image_at_a_finer_resolution(
    client, engine: Engine, settings: Settings, at_asset_gate: UUID, candidates, provider: Recording
) -> None:
    client.post(f"/gates/asset/{at_asset_gate}", data={
        "decision": "regenerate", "reason": "rope handles broken", "source": candidates[2]["path"],
        "pipeline_type": "1024_cascade"})
    subject = row(engine, "SELECT subject FROM gate_decisions WHERE part_job_id = :id", id=at_asset_gate).subject
    assert (subject["regenerate_from"], subject["pipeline_type"]) == (candidates[2]["path"], "1024_cascade")
    # the first mesh's record stays with the decision; the part's is cleared until the next mesh
    assert subject["mesh_generation"]["source"] == "default"
    assert row(engine, "SELECT mesh_generation FROM part_jobs WHERE id = :id", id=at_asset_gate)[0] is None
    run_once(engine, settings, {"mesh": make_mesh_stage({"fixture": provider})})
    kind, image, params = provider.calls[-1]
    assert (kind, image, params.pipeline_type) == ("mesh", b"img2", "1024_cascade")
    made = row(engine, "SELECT mesh_generation FROM part_jobs WHERE id = :id", id=at_asset_gate)[0]
    assert (made["pipeline_type"], made["source"]) == ("1024_cascade", "gate")


def test_an_image_from_elsewhere_is_refused(client, engine: Engine, at_asset_gate: UUID) -> None:
    client.post(f"/gates/asset/{at_asset_gate}", data={
        "decision": "regenerate", "reason": "x", "source": "tasks/other/1/concept-0.png"})
    assert row(engine, "SELECT status FROM part_jobs WHERE id = :id", id=at_asset_gate).status == "ASSET_REVIEW"


def test_back_to_the_concept_gate_edits_this_image_and_reuses_the_part(
    client, engine: Engine, settings: Settings, concept_job: UUID, at_asset_gate: UUID, provider: Recording
) -> None:
    client.post(f"/gates/asset/{at_asset_gate}", data={
        "decision": "back", "reason": "seven legs", "instruction": "all eight legs spread out"})
    decision = row(engine, "SELECT decision, subject FROM gate_decisions WHERE part_job_id = :id "
                           "ORDER BY decided_at DESC LIMIT 1", id=at_asset_gate)
    assert decision.decision == "regenerate" and decision.subject["back_to_concept"] is True
    assert row(engine, "SELECT status FROM jobs WHERE id = :id", id=concept_job).status == "QUEUED"
    assert row(engine, "SELECT status FROM part_jobs WHERE id = :id", id=at_asset_gate).status == "GENERATING"

    run_once(engine, settings, {"concept": make_concept_stage({"fixture": provider})})
    assert provider.calls[-1][:3] == ("edit", b"img0", "all eight legs spread out")
    client.post(f"/gates/concept/{concept_job}", data=accept_form("2"))
    parts = row(engine, "SELECT count(*) AS n, min(source_image_path) AS src FROM part_jobs WHERE job_id = :id",
                id=concept_job)
    assert parts.n == 1 and parts.src.endswith("edit-2.png")
    assert row(engine, "SELECT status FROM part_jobs WHERE id = :id", id=at_asset_gate).status == "GENERATING"
    run_once(engine, settings, {"mesh": make_mesh_stage({"fixture": provider})})
    assert row(engine, "SELECT status FROM part_jobs WHERE id = :id", id=at_asset_gate).status == "ASSET_REVIEW"


def test_the_asset_gate_shows_the_new_controls(client, at_asset_gate: UUID) -> None:
    page = client.get("/gates/asset").get_data(as_text=True)
    assert "Back to the concept gate" in page and "1024_cascade" in page and "Mesh from" in page
    assert '<option value="1024">' in page  # every resolution the study compares
    assert "made with the provider&#39;s default" in page


def test_the_concept_gate_shows_the_last_rounds_note_and_prefills_the_prompt(
    client, engine: Engine, settings: Settings, concept_job: UUID, provider: Recording
) -> None:
    client.post(f"/gates/concept/{concept_job}",
                data={"decision": "edit", "chosen": "0", "instruction": "longer handles"})
    run_once(engine, settings, {"concept": make_concept_stage({"fixture": provider})})
    page = client.get("/gates/concept").get_data(as_text=True)
    assert "longer handles" in page and 'value="a wooden crate"' in page and "Other views" in page
