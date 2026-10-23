"""The validate stage through the real worker, real Postgres and real glTF-Validator.

Needs GLTF_VALIDATOR_BIN. The "normalized" mesh is a small textured box
written straight into storage, so these tests need no Blender: what is under
test is the verdict and what gets recorded, not normalize.
"""

from __future__ import annotations

import dataclasses
import os
from pathlib import Path
from uuid import UUID

import numpy as np
import pytest
import trimesh
from PIL import Image
from sqlalchemy import Engine, text
from trimesh.visual import TextureVisuals
from trimesh.visual.material import PBRMaterial

from assetpipe.config import Settings
from assetpipe.contract import CONTRACT_VERSION
from assetpipe.providers.base import ProviderCapabilities
from assetpipe.queue.tasks import NewTask, enqueue, register_worker
from assetpipe.stages.validate import make_validate_stage
from assetpipe.worker.worker import run_once

VALIDATOR = os.environ.get("GLTF_VALIDATOR_BIN", "")
if not VALIDATOR or not Path(VALIDATOR).is_file():
    pytest.skip("GLTF_VALIDATOR_BIN is not set to glTF-Validator", allow_module_level=True)

NORMALIZED = "tasks/normalize/1/normalized.glb"
SIZE = 1.8
MESH_CLAUSES = {"A1", "A2", "A2h", "A4", "B1", "C1", "C2", "C3", "C4", "C5", "C6",
                "D1", "D2", "D3", "E1", "E2", "E3", "E4", "E5"}


def golden_box() -> trimesh.Trimesh:
    """A box resting on the floor, each triangle with its own UV cell."""
    box = trimesh.creation.box(extents=(SIZE, 1.0, 0.6))
    box.apply_translation([0, 0.5, 0])
    vertices = box.vertices[box.faces].reshape(-1, 3)
    faces = np.arange(len(vertices)).reshape(-1, 3)
    cell = 0.25
    uv = np.vstack([
        np.array([i % 4, i // 4]) * cell + np.array([[0.1, 0.1], [0.9, 0.1], [0.1, 0.9]]) * cell
        for i in range(len(faces))
    ])
    # What normalize's bake writes: all three maps (contract E3). No lightmap
    # UVs, which trimesh cannot write: E4 fails, as the warning it is.
    material = PBRMaterial(
        baseColorTexture=Image.new("RGB", (64, 64)),
        metallicRoughnessTexture=Image.new("RGB", (64, 64), (255, 255, 0)),
        normalTexture=Image.new("RGB", (64, 64), (128, 128, 255)),
    )
    return trimesh.Trimesh(
        vertices=vertices, faces=faces, vertex_normals=np.repeat(box.face_normals, 3, axis=0),
        visual=TextureVisuals(uv=uv, material=material), process=False,
    )


@pytest.fixture
def validator_settings(settings: Settings) -> Settings:
    return dataclasses.replace(settings, gltf_validator_bin=VALIDATOR)


@pytest.fixture(autouse=True)
def worker(engine: Engine, validator_settings: Settings) -> None:
    with engine.begin() as conn:
        register_worker(conn, validator_settings.worker_id, "test-host", 1)


@pytest.fixture
def task_id(
    engine: Engine, validator_settings: Settings, job_id: UUID, part_job_id: UUID, record_decision
) -> UUID:
    """Where normalize leaves a part: PROCESSING, normalized result stored, both gates passed."""
    path = validator_settings.storage_dir / NORMALIZED
    path.parent.mkdir(parents=True)
    scene = trimesh.Scene()
    scene.add_geometry(golden_box(), node_name="asset")
    path.write_bytes(scene.export(file_type="glb"))

    with engine.begin() as conn:
        conn.execute(
            text(
                "UPDATE jobs SET status = 'IN_PROGRESS', confirmed_mode = 'single', "
                "declared_size_meters = :size, provider_model_version = 'fixture-test' WHERE id = :id"
            ),
            {"size": SIZE, "id": job_id},
        )
        conn.execute(
            text(
                "UPDATE part_jobs SET status = 'PROCESSING', raw_up_axis = '+Z', "
                "normalized_glb_path = :glb, normalized_fbx_path = 'x.fbx', normalized_tri_count = 12 "
                "WHERE id = :id"
            ),
            {"glb": NORMALIZED, "id": part_job_id},
        )
    record_decision(job_id, gate="concept", decision="accept", confirmed_mode="single",
                    subject={"prompt": "a crate", "candidates": [], "chosen": "c.png"})
    record_decision(job_id, gate="asset", decision="accept", part_job_id=part_job_id)
    with engine.begin() as conn:
        return enqueue(conn, NewTask("validate", job_id, part_job_id))


def run(engine: Engine, settings: Settings, providers: dict) -> None:
    assert run_once(engine, settings, {"validate": make_validate_stage(providers)}) is True


def results(engine: Engine, task_id: UUID) -> dict:
    with engine.connect() as conn:
        rows = conn.execute(
            text(
                "SELECT clause, severity, passed, detail, profile, contract_version "
                "FROM validation_results WHERE task_id = :id"
            ),
            {"id": task_id},
        ).all()
    return {r.clause: r for r in rows}


def status(engine: Engine, table: str, row_id: UUID) -> str:
    with engine.connect() as conn:
        return conn.execute(text(f"SELECT status FROM {table} WHERE id = :id"), {"id": row_id}).scalar_one()


def queued_stages(engine: Engine) -> list[str]:
    with engine.connect() as conn:
        return [r.stage for r in conn.execute(text("SELECT stage FROM tasks WHERE status = 'queued'"))]


def test_a_compliant_asset_records_every_clause_and_moves_on(
    engine: Engine, validator_settings: Settings, fake_fixture_provider, part_job_id: UUID, task_id: UUID
) -> None:
    run(engine, validator_settings, {"fixture": fake_fixture_provider})

    recorded = results(engine, task_id)
    assert set(recorded) == MESH_CLAUSES | {"format", "F1"}  # one row per clause, passed or not
    assert all(r.passed for r in recorded.values() if r.severity == "hard"), {
        c: r.detail for c, r in recorded.items() if not r.passed
    }
    assert {r.contract_version for r in recorded.values()} == {CONTRACT_VERSION}
    # Every row pins the exact version of the profile's rules that judged it.
    fingerprints = {r.detail["profile_fingerprint"] for r in recorded.values()}
    assert len(fingerprints) == 1 and fingerprints.pop().startswith("sha256:")
    assert recorded["format"].detail["validator_version"]  # the real tool answered
    assert status(engine, "part_jobs", part_job_id) == "PROCESSING"
    assert queued_stages(engine) == ["optimize"]


def test_a_non_compliant_asset_is_quarantined_with_its_reason(
    engine: Engine, validator_settings: Settings, fake_fixture_provider, job_id: UUID,
    part_job_id: UUID, task_id: UUID,
) -> None:
    with engine.begin() as conn:  # declared 2.5 m, the mesh is 1.8 m: B1 must fail
        conn.execute(text("UPDATE jobs SET declared_size_meters = 2.5 WHERE id = :id"), {"id": job_id})

    run(engine, validator_settings, {"fixture": fake_fixture_provider})

    recorded = results(engine, task_id)
    assert not recorded["B1"].passed
    assert recorded["B1"].detail["measured_m"] == pytest.approx(SIZE)
    assert status(engine, "part_jobs", part_job_id) == "QUARANTINED"
    assert status(engine, "jobs", job_id) == "FAILED"
    assert queued_stages(engine) == []  # nothing runs after quarantine
    with engine.connect() as conn:  # a verdict, not a crash: the task itself succeeded
        assert conn.execute(text("SELECT status FROM tasks WHERE id = :id"), {"id": task_id}).scalar_one() == "succeeded"


def test_an_unknown_output_licence_fails_provenance(
    engine: Engine, validator_settings: Settings, fake_fixture_provider, part_job_id: UUID,
    task_id: UUID, monkeypatch: pytest.MonkeyPatch,
) -> None:
    caps = dataclasses.replace(fake_fixture_provider.capabilities(), output_licence=None)
    monkeypatch.setattr(fake_fixture_provider, "capabilities", lambda: caps)

    run(engine, validator_settings, {"fixture": fake_fixture_provider})

    f1 = results(engine, task_id)["F1"]
    assert not f1.passed and "output_licence" in f1.detail["missing"]
    assert status(engine, "part_jobs", part_job_id) == "QUARANTINED"


def test_a_part_stopped_meanwhile_is_not_judged(
    engine: Engine, validator_settings: Settings, fake_fixture_provider, part_job_id: UUID,
    task_id: UUID,
) -> None:
    with engine.begin() as conn:
        conn.execute(text("UPDATE part_jobs SET status = 'REJECTED' WHERE id = :id"), {"id": part_job_id})
    run(engine, validator_settings, {"fixture": fake_fixture_provider})
    assert results(engine, task_id) == {}
    assert queued_stages(engine) == []


def test_a_missing_validator_says_how_to_fix_it(
    engine: Engine, settings: Settings, fake_fixture_provider, task_id: UUID
) -> None:
    missing = dataclasses.replace(settings, gltf_validator_bin="R:/nowhere/gltf_validator.exe")
    run(engine, missing, {"fixture": fake_fixture_provider})
    with engine.connect() as conn:
        task = conn.execute(text("SELECT status, last_error FROM tasks WHERE id = :id"), {"id": task_id}).one()
    assert task.status == "queued"  # a missing tool is a failure to retry, not a verdict
    assert "set GLTF_VALIDATOR_BIN in .env" in task.last_error
