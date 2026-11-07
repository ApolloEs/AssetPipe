"""A job from your own image (decision 0015): submitted, gated, meshed and shown.

Through Flask's test client and a real Postgres. The image is a real PNG or
JPEG made here; the stages run with a provider that records what it was given.
"""

from __future__ import annotations

import base64
import io
from pathlib import Path
from uuid import UUID, uuid4

import pytest
import trimesh
from PIL import Image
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
from assetpipe.stages.concept import make_concept_stage
from assetpipe.stages.mesh import make_mesh_stage
from assetpipe.worker.worker import run_once


def image_bytes(colour: str = "orange", fmt: str = "PNG") -> bytes:
    out = io.BytesIO()
    Image.new("RGB", (64, 48), colour).save(out, fmt)
    return out.getvalue()


def submission(image: dict | None = None, **changes) -> dict:
    body = {
        "prompt": "a brass oil lantern", "mode": "single", "profile": "prop", "declared_size_meters": 0.4,
        "idempotency_key": str(uuid4()), "seed": 7,
        "image": {"data": base64.b64encode(image_bytes()).decode(), "origin": "own",
                  "licence": "LicenseRef-Own-Work", "filename": "lantern.png", **(image or {})},
    }
    body.update(changes)
    return body


def row(engine: Engine, sql: str, **params):
    with engine.connect() as conn:
        return conn.execute(text(sql), params).one()


def stages_of(engine: Engine, job_id) -> list[str]:
    with engine.connect() as conn:
        return sorted(conn.execute(text("SELECT stage FROM tasks WHERE job_id = :id"), {"id": job_id}).scalars())


class Recording:
    """Draws edits and meshes as small files, and records what it was given."""

    name = "fixture"
    model_version = "rec-1"

    def __init__(self) -> None:
        self.calls: list[tuple] = []

    def edit_concepts(self, image, instruction, prompt, n, seed, out_dir):
        self.calls.append(("edit", image.read_bytes(), instruction, prompt))
        out_dir.mkdir(parents=True, exist_ok=True)
        paths = [out_dir / f"edit-{i}.png" for i in range(n)]
        for path in paths:
            path.write_bytes(b"edit")
        return [ConceptImage(path, seed + i) for i, path in enumerate(paths)]

    def generate_mesh(self, image, params: MeshParams, out_dir):
        self.calls.append(("mesh", image.read_bytes()))
        out_dir.mkdir(parents=True, exist_ok=True)
        path = out_dir / "raw.glb"
        trimesh.creation.box().export(path)
        return RawMesh(path=path, up_axis="+Y")

    def capabilities(self):
        return ProviderCapabilities(text_conditioning=True, pbr_output=False, poly_target=False,
                                    multi_view_input=False, max_concepts=2, output_licence="CC0-1.0",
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


@pytest.fixture
def image_job(client) -> dict:
    response = client.post("/assets", json=submission())
    assert response.status_code == 201, response.get_json()
    return response.get_json()


# --- submitting -------------------------------------------------------------------


def test_an_image_job_starts_at_the_concept_gate_with_your_image(
    engine: Engine, settings: Settings, image_job: dict,
) -> None:
    source = image_job["source_image"]
    assert image_job["status"] == "CONCEPT_REVIEW"
    assert (source["origin"], source["licence"], source["filename"]) == ("own", "LicenseRef-Own-Work", "lantern.png")
    assert (source["width"], source["height"]) == (64, 48)
    stored = settings.storage_dir / source["path"]
    assert source["path"].startswith("uploads/") and stored.read_bytes().startswith(b"\x89PNG")
    job = row(engine, "SELECT concept_paths, seed FROM jobs WHERE id = :id", id=image_job["id"])
    assert job.concept_paths == [{"path": source["path"], "seed": 7, "source": "upload"}]
    # Nothing to draw, so nothing waits for (or rents) the GPU: only the classifier runs
    assert stages_of(engine, image_job["id"]) == ["classify"]


def test_a_jpeg_is_stored_as_png(client, settings: Settings) -> None:
    jpeg = base64.b64encode(image_bytes(fmt="JPEG")).decode()
    job = client.post("/assets", json=submission({"data": jpeg})).get_json()
    assert (settings.storage_dir / job["source_image"]["path"]).read_bytes().startswith(b"\x89PNG")


def test_a_retry_returns_the_job_and_another_image_conflicts(client, engine: Engine) -> None:
    body = submission()
    assert client.post("/assets", json=body).status_code == 201
    again = client.post("/assets", json=body)
    assert again.status_code == 200
    other = {**body, "image": {**body["image"], "data": base64.b64encode(image_bytes("teal")).decode()}}
    assert client.post("/assets", json=other).status_code == 409
    assert row(engine, "SELECT count(*) AS n FROM jobs").n == 1


@pytest.mark.parametrize(
    ("image", "error"),
    [
        ({"licence": "CC-BY-4.0"}, "CC-BY-4.0 requires attribution"),
        ({"data": "not base64!"}, "not valid base64"),
        ({"data": base64.b64encode(b"GIF89a....").decode()}, "PNG or a JPEG"),
        ({"origin": "found"}, "image.origin is required"),
    ],
)
def test_a_bad_image_is_refused_and_nothing_stored(
    client, engine: Engine, settings: Settings, image: dict, error: str,
) -> None:
    response = client.post("/assets", json=submission(image))
    assert response.status_code == 422
    assert any(error in e for e in response.get_json()["errors"]), response.get_json()
    assert row(engine, "SELECT count(*) AS n FROM jobs").n == 0
    assert not (settings.storage_dir / "uploads").exists()


def test_the_description_is_still_required(client) -> None:
    response = client.post("/assets", json=submission(prompt=""))
    assert response.status_code == 422 and "prompt is required" in response.get_json()["errors"]


def test_the_form_takes_an_upload(client, engine: Engine) -> None:
    response = client.post("/jobs/new", data={
        "prompt": "a brass oil lantern", "mode": "single", "profile": "prop", "declared_size_meters": "0.4",
        "idempotency_key": str(uuid4()), "image_origin": "licensed", "image_licence": "other",
        "image_licence_other": "CC-BY-NC-4.0", "image_attribution": "A. Painter",
        "image_url": "https://example.org/lantern",
        "image": (io.BytesIO(image_bytes()), "lantern.png", "image/png"),
    }, content_type="multipart/form-data")
    assert response.status_code == 303
    job = row(engine, "SELECT status, source_image FROM jobs")
    assert job.status == "CONCEPT_REVIEW"
    assert (job.source_image["licence"], job.source_image["attribution"], job.source_image["url"]) == (
        "CC-BY-NC-4.0", "A. Painter", "https://example.org/lantern")


def test_a_refused_form_asks_for_the_image_again(client, engine: Engine) -> None:
    page = client.post("/jobs/new", data={
        "prompt": "a lantern", "mode": "single", "declared_size_meters": "0.4", "idempotency_key": str(uuid4()),
        "image_origin": "licensed", "image_licence": "CC-BY-4.0",
        "image": (io.BytesIO(image_bytes()), "lantern.png", "image/png"),
    }, content_type="multipart/form-data")
    assert page.status_code == 422
    text_ = page.get_data(as_text=True)
    assert "requires attribution" in text_ and "choose the image again" in text_


def test_the_form_without_an_image_is_unchanged(client, engine: Engine) -> None:
    client.post("/jobs/new", data={"prompt": "a crate", "mode": "single", "declared_size_meters": "0.5",
                                   "idempotency_key": str(uuid4()), "image_licence": ""},
                content_type="multipart/form-data")
    job = row(engine, "SELECT status, source_image FROM jobs")
    assert (job.status, job.source_image) == ("QUEUED", None)


def test_an_image_without_its_origin_and_licence_is_refused(client, engine: Engine) -> None:
    page = client.post("/jobs/new", data={
        "prompt": "a lantern", "mode": "single", "declared_size_meters": "0.4", "idempotency_key": str(uuid4()),
        "image_licence": "", "image": (io.BytesIO(image_bytes()), "lantern.png", "image/png"),
    }, content_type="multipart/form-data").get_data(as_text=True)
    assert "image.origin is required" in page and "image.licence is required" in page
    assert row(engine, "SELECT count(*) AS n FROM jobs").n == 0


# --- the concept gate -------------------------------------------------------------


def test_the_gate_shows_your_image_without_regenerate(client, image_job: dict) -> None:
    page = client.get("/gates/concept").get_data(as_text=True)
    assert "your image" in page and "LicenseRef-Own-Work" in page and "my own work or photo" in page
    assert 'value="regenerate"' not in page and 'value="edit"' in page


def test_regenerate_is_refused(client, engine: Engine, image_job: dict) -> None:
    page = client.post(f"/gates/concept/{image_job['id']}", data={"decision": "regenerate", "reason": "meh"},
                       follow_redirects=True).get_data(as_text=True)
    assert "starts from your own image" in page
    assert row(engine, "SELECT status FROM jobs WHERE id = :id", id=image_job["id"]).status == "CONCEPT_REVIEW"


def test_an_edit_keeps_your_image_as_candidate_one(
    client, engine: Engine, settings: Settings, image_job: dict, provider: Recording,
) -> None:
    upload = image_job["source_image"]["path"]
    client.post(f"/gates/concept/{image_job['id']}",
                data={"decision": "edit", "chosen": "0", "instruction": "the handle upright"})
    assert run_once(engine, settings, {"concept": make_concept_stage({"fixture": provider})}) is True
    assert provider.calls[-1][2:] == ("the handle upright", "a brass oil lantern")
    assert provider.calls[-1][1] == (settings.storage_dir / upload).read_bytes()  # drawn from your image
    candidates = row(engine, "SELECT concept_paths FROM jobs WHERE id = :id", id=image_job["id"]).concept_paths
    assert candidates[0] == {"path": upload, "seed": 7, "source": "upload"}
    assert [c.get("derived_from") for c in candidates[1:]] == ["upload", "upload"]
    assert "edited from your image" in client.get("/gates/concept").get_data(as_text=True)


@pytest.fixture
def at_asset_gate(client, engine: Engine, settings: Settings, image_job: dict, provider: Recording) -> UUID:
    client.post(f"/gates/concept/{image_job['id']}",
                data={"decision": "accept", "chosen": "0", "mode": "single", "profile": "prop"})
    assert run_once(engine, settings, {"mesh": make_mesh_stage({"fixture": provider})}) is True
    return row(engine, "SELECT id FROM part_jobs WHERE job_id = :id", id=image_job["id"]).id


def test_the_mesh_is_made_from_your_image_and_records_the_model_version(
    engine: Engine, settings: Settings, image_job: dict, at_asset_gate: UUID, provider: Recording,
) -> None:
    assert provider.calls[-1] == ("mesh", (settings.storage_dir / image_job["source_image"]["path"]).read_bytes())
    # No concepts were drawn, so the mesh stage records the version F1 needs
    assert row(engine, "SELECT provider_model_version AS v FROM jobs WHERE id = :id", id=image_job["id"]).v == "rec-1"


def test_back_without_an_edit_returns_your_image_without_drawing(
    client, engine: Engine, image_job: dict, at_asset_gate: UUID,
) -> None:
    client.post(f"/gates/asset/{at_asset_gate}", data={"decision": "back", "reason": "try again"})
    job = row(engine, "SELECT status, concept_paths FROM jobs WHERE id = :id", id=image_job["id"])
    assert job.status == "CONCEPT_REVIEW"
    assert [c["path"] for c in job.concept_paths] == [image_job["source_image"]["path"]]
    with engine.connect() as conn:
        queued = conn.execute(text("SELECT stage FROM tasks WHERE job_id = :id AND status = 'queued'"),
                              {"id": image_job["id"]}).scalars().all()
    assert "concept" not in queued


def test_back_in_suggest_mode_asks_the_judge_again(engine: Engine, image_job: dict, at_asset_gate: UUID) -> None:
    from assetpipe.gates.service import AssetDecision, Gates

    with engine.begin() as conn:
        conn.execute(text("UPDATE jobs SET gate_mode = 'suggest', classifier_status = 'failed' WHERE id = :id"),
                     {"id": image_job["id"]})
        Gates({}, Path("profiles")).decide_asset(conn, at_asset_gate, AssetDecision(decision="back", reason="x"))
    with engine.connect() as conn:
        queued = conn.execute(text("SELECT stage FROM tasks WHERE job_id = :id AND status = 'queued'"),
                              {"id": image_job["id"]}).scalars().all()
    assert "judge" in queued and "concept" not in queued


# --- the job page and the catalog -------------------------------------------------


def test_the_job_page_shows_where_the_image_came_from(client, engine: Engine) -> None:
    job = client.post("/assets", json=submission({"origin": "licensed", "licence": "CC-BY-4.0",
                                                  "attribution": "A. Painter",
                                                  "url": "https://example.org/lantern"})).get_json()
    page = client.get(f"/jobs/{job['id']}").get_data(as_text=True)
    assert "your own" in page and "CC-BY-4.0" in page and "A. Painter" in page
    assert "https://example.org/lantern" in page and "Your image" in page


def test_an_unknown_licence_is_flagged_on_the_job_page(client) -> None:
    job = client.post("/assets", json=submission({"origin": "unknown", "licence": "NOASSERTION"})).get_json()
    assert job["status"] == "CONCEPT_REVIEW"  # accepted: F1 refuses it at the contract
    assert "F1 refuses it" in client.get(f"/jobs/{job['id']}").get_data(as_text=True)


def test_a_generated_job_says_so(client, job_id: UUID) -> None:
    assert "generated from the prompt" in client.get(f"/jobs/{job_id}").get_data(as_text=True)


def test_the_judge_case_reads_the_upload_flag(engine: Engine, image_job: dict) -> None:
    """The concept gate's columns carry the image, so the judge's rule knows."""
    from assetpipe.gates.service import CONCEPT_COLUMNS
    from assetpipe.judge.apply import concept_situation

    with engine.connect() as conn:
        job = conn.execute(text(f"SELECT {CONCEPT_COLUMNS} FROM jobs WHERE id = :id"), {"id": image_job["id"]}).one()
    situation = concept_situation(job, gate_mode="auto", auto_allowed=True, threshold=0.8, regenerates=0,
                                  max_regenerates=1)
    assert situation.upload is True
