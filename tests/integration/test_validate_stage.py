"""The validate stage through the real worker, real Postgres and real glTF-Validator.

Needs GLTF_VALIDATOR_BIN. The "normalized" mesh is a small textured box
written straight into storage, so these tests need no Blender: what is under
test is the verdict and what gets recorded, not normalize.
"""

from __future__ import annotations

import dataclasses
import json
import os
from pathlib import Path
from uuid import UUID

import numpy as np
import pytest
import trimesh
import yaml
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
    """LOD0's results (and the whole asset's), by clause."""
    return {clause: r for (clause, lod), r in results_by_level(engine, task_id).items() if lod == 0}


def results_by_level(engine: Engine, task_id: UUID) -> dict:
    with engine.connect() as conn:
        rows = conn.execute(
            text(
                "SELECT clause, lod, severity, passed, detail, profile, contract_version "
                "FROM validation_results WHERE task_id = :id"
            ),
            {"id": task_id},
        ).all()
    return {(r.clause, r.lod): r for r in rows}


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
    # One row per clause, passed or not. D4 too: a 12-triangle box is too
    # small for any level, so its chain is LOD0 alone, and that passes.
    assert set(recorded) == MESH_CLAUSES | {"format", "F1", "D4"}
    assert recorded["D4"].passed and recorded["D4"].detail["expected"] == []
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


@pytest.mark.parametrize(("licence", "passed"), [("CC-BY-4.0", True), ("NOASSERTION", False)])
def test_your_own_images_licence_is_part_of_provenance(
    engine: Engine, validator_settings: Settings, fake_fixture_provider, job_id: UUID, task_id: UUID,
    licence: str, passed: bool,
) -> None:
    """Decision 0015: an unknown licence on the uploaded image fails F1."""
    source = {"path": "uploads/ab/ab.png", "sha256": "ab", "origin": "licensed", "licence": licence,
              "attribution": "A. Painter"}
    with engine.begin() as conn:
        conn.execute(text("UPDATE jobs SET source_image = CAST(:s AS jsonb) WHERE id = :id"),
                     {"s": json.dumps(source), "id": job_id})

    run(engine, validator_settings, {"fixture": fake_fixture_provider})

    f1 = results(engine, task_id)["F1"]
    assert f1.passed is passed and f1.detail["source_licence"] == licence
    assert ("source_image_licence" in f1.detail["missing"]) is not passed


def test_a_part_stopped_meanwhile_is_not_judged(
    engine: Engine, validator_settings: Settings, fake_fixture_provider, part_job_id: UUID,
    task_id: UUID,
) -> None:
    with engine.begin() as conn:
        conn.execute(text("UPDATE part_jobs SET status = 'REJECTED' WHERE id = :id"), {"id": part_job_id})
    run(engine, validator_settings, {"fixture": fake_fixture_provider})
    assert results(engine, task_id) == {}
    assert queued_stages(engine) == []


# --- the LOD chain (decision 0011) ----------------------------------------------------------

LOD1 = "tasks/normalize/1/normalized_lod1.glb"


def subdivided_box(times: int, size: float = SIZE) -> trimesh.Trimesh:
    """golden_box with each triangle split in four, `times` times: 12 x 4^times
    triangles, each with its own UV cell, and 64 px maps."""
    box = trimesh.creation.box(extents=(size, size / 1.8, size / 3))
    box.apply_translation([0, size / 3.6, 0])
    for _ in range(times):
        box = box.subdivide()
    vertices = box.vertices[box.faces].reshape(-1, 3)
    faces = np.arange(len(vertices)).reshape(-1, 3)
    grid = int(np.ceil(np.sqrt(len(faces))))
    cell = 1.0 / grid
    uv = np.vstack([
        np.array([i % grid, i // grid]) * cell + np.array([[0.1, 0.1], [0.9, 0.1], [0.1, 0.9]]) * cell
        for i in range(len(faces))
    ])
    material = PBRMaterial(
        baseColorTexture=Image.new("RGB", (64, 64)),
        metallicRoughnessTexture=Image.new("RGB", (64, 64), (255, 255, 0)),
        normalTexture=Image.new("RGB", (64, 64), (128, 128, 255)),
    )
    return trimesh.Trimesh(
        vertices=vertices, faces=faces, vertex_normals=np.repeat(box.face_normals, 3, axis=0),
        visual=TextureVisuals(uv=uv, material=material), process=False,
    )


def write_glb(settings: Settings, stored: str, mesh: trimesh.Trimesh) -> None:
    path = settings.storage_dir / stored
    path.parent.mkdir(parents=True, exist_ok=True)
    scene = trimesh.Scene()
    scene.add_geometry(mesh, node_name="asset")
    path.write_bytes(scene.export(file_type="glb"))


@pytest.fixture
def chain_settings(validator_settings: Settings, tmp_path: Path) -> Settings:
    """A prop whose chain fits small test meshes: LOD1 a quarter of LOD0, at
    half of a 128 px texture, which is the 64 px the test maps already have."""
    profiles = tmp_path / "profiles"
    profiles.mkdir()
    (profiles / "prop.yaml").write_text(
        yaml.safe_dump({
            "name": "prop", "description": "test prop", "up_axis": "+Y", "forward_axis": "+Z",
            "origin": "base_center", "max_triangles": 20000, "max_texture_size": 2048,
            "texture_size": 128, "max_file_bytes": 8388608, "lods": [1.0, 0.25],
        }),
        encoding="utf-8",
    )
    return dataclasses.replace(validator_settings, profiles_dir=profiles)


def with_levels(engine: Engine, settings: Settings, part_job_id: UUID, lod1: trimesh.Trimesh) -> None:
    """LOD0 a 3,072-triangle box, LOD1 the given mesh, as normalize leaves them."""
    write_glb(settings, NORMALIZED, subdivided_box(4))
    write_glb(settings, LOD1, lod1)
    level = {"level": 1, "share": 0.25, "target": 768, "triangles": len(lod1.faces),
             "texture_size": 64, "glb": LOD1}
    with engine.begin() as conn:
        conn.execute(
            text("UPDATE part_jobs SET normalized_tri_count = 3072, "
                 "normalized_lods = CAST(:levels AS jsonb) WHERE id = :id"),
            {"levels": json.dumps([level]), "id": part_job_id},
        )


def test_every_level_is_judged_and_the_chain_with_it(
    engine: Engine, chain_settings: Settings, fake_fixture_provider, part_job_id: UUID, task_id: UUID
) -> None:
    with_levels(engine, chain_settings, part_job_id, subdivided_box(3))  # 768 triangles
    run(engine, chain_settings, {"fixture": fake_fixture_provider})

    recorded = results_by_level(engine, task_id)
    lod1 = {clause for clause, lod in recorded if lod == 1}
    # The whole contract again on LOD1's file, but for placement: LOD0's, which D4 holds it to
    assert lod1 == (MESH_CLAUSES - {"A1", "B1"}) | {"format"}
    assert {clause for clause, lod in recorded if lod == 0} == MESH_CLAUSES | {"format", "F1", "D4"}
    hard_failures = {k: r.detail for k, r in recorded.items() if r.severity == "hard" and not r.passed}
    assert not hard_failures
    d4 = recorded[("D4", 0)]
    assert d4.detail["measured"] == [
        {"level": 1, "triangles": 768, "texture_px": 64, "outside": 0.0, "inside": 0.0}
    ]
    assert status(engine, "part_jobs", part_job_id) == "PROCESSING"
    assert queued_stages(engine) == ["optimize"]


def test_a_level_that_fails_quarantines_the_asset_and_is_named(
    engine: Engine, chain_settings: Settings, fake_fixture_provider, part_job_id: UUID, task_id: UUID
) -> None:
    # LOD1 at the wrong size: it would jump when an engine switched to it
    with_levels(engine, chain_settings, part_job_id, subdivided_box(3, size=2.5))
    run(engine, chain_settings, {"fixture": fake_fixture_provider})

    recorded = results_by_level(engine, task_id)
    assert recorded[("B1", 0)].passed
    d4 = recorded[("D4", 0)]
    assert not d4.passed
    assert any(p.startswith("LOD1 reaches") for p in d4.detail["problems"]), d4.detail["problems"]
    assert status(engine, "part_jobs", part_job_id) == "QUARANTINED"
    assert queued_stages(engine) == []


def test_a_part_without_levels_on_record_fails_the_chain(
    engine: Engine, validator_settings: Settings, fake_fixture_provider, part_job_id: UUID, task_id: UUID
) -> None:
    """Normalized before migration 0012: LOD0 big enough for the prop's chain,
    but no levels. D4 says so rather than letting it through without them."""
    write_glb(validator_settings, NORMALIZED, subdivided_box(4))
    run(engine, validator_settings, {"fixture": fake_fixture_provider})

    d4 = results(engine, task_id)["D4"]
    assert not d4.passed
    assert "LOD1 is missing" in d4.detail["problems"]
    assert status(engine, "part_jobs", part_job_id) == "QUARANTINED"


def test_a_missing_validator_says_how_to_fix_it(
    engine: Engine, settings: Settings, fake_fixture_provider, task_id: UUID
) -> None:
    missing = dataclasses.replace(settings, gltf_validator_bin="R:/nowhere/gltf_validator.exe")
    run(engine, missing, {"fixture": fake_fixture_provider})
    with engine.connect() as conn:
        task = conn.execute(text("SELECT status, last_error FROM tasks WHERE id = :id"), {"id": task_id}).one()
    assert task.status == "queued"  # a missing tool is a failure to retry, not a verdict
    assert "set GLTF_VALIDATOR_BIN in .env" in task.last_error
