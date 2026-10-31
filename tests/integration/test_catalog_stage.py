"""The catalog stage through the real worker, real Postgres and real Blender.

Needs BLENDER_BIN and the database. The raw, normalized and optimized files
are small boxes written straight into storage: what is under test is the
catalog entry, the turntable and how the job finishes, not the earlier stages.
"""

from __future__ import annotations

import dataclasses
import json
import os
from pathlib import Path
from uuid import UUID

import pytest
import trimesh
from PIL import Image
from sqlalchemy import Engine, text

from assetpipe.config import Settings
from assetpipe.queue.tasks import NewTask, enqueue, register_worker
from assetpipe.stages.catalog import make_catalog_stage
from assetpipe.worker.worker import run_once

pytestmark = pytest.mark.blender

BLENDER = os.environ.get("BLENDER_BIN", "")
if not BLENDER or not Path(BLENDER).is_file():
    pytest.skip("BLENDER_BIN is not set to a Blender executable", allow_module_level=True)

RAW = "tasks/mesh/1/raw.glb"
NORMALIZED_GLB = "tasks/normalize/1/normalized.glb"
NORMALIZED_FBX = "tasks/normalize/1/normalized.fbx"
OPTIMIZED = "tasks/optimize/1/optimized.glb"


def box_glb(extents=(1.8, 1.0, 0.6)) -> bytes:
    box = trimesh.creation.box(extents=extents)
    box.apply_translation([0, extents[1] / 2, 0])
    return trimesh.Scene(box).export(file_type="glb")


@pytest.fixture
def blender_settings(settings: Settings) -> Settings:
    return dataclasses.replace(settings, blender_bin=BLENDER)


@pytest.fixture(autouse=True)
def worker(engine: Engine, blender_settings: Settings) -> None:
    with engine.begin() as conn:
        register_worker(conn, blender_settings.worker_id, "test-host", 1)


@pytest.fixture
def task_id(engine: Engine, blender_settings: Settings, job_id: UUID, part_job_id: UUID) -> UUID:
    """Where optimize leaves a part: PROCESSING, every earlier result stored."""
    files = {
        RAW: box_glb() + b"\x00" * 5000,  # the raw mesh is bigger, as a generator's would be
        NORMALIZED_GLB: box_glb(),
        NORMALIZED_FBX: b"fbx stand-in",
        OPTIMIZED: box_glb(),
    }
    for stored, content in files.items():
        path = blender_settings.storage_dir / stored
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(content)
    with engine.begin() as conn:
        conn.execute(text("UPDATE jobs SET status = 'IN_PROGRESS' WHERE id = :id"), {"id": job_id})
        conn.execute(
            text(
                """
                UPDATE part_jobs SET status = 'PROCESSING', raw_up_axis = '+Z',
                       raw_mesh_path = :raw, raw_tri_count = 121073,
                       normalized_glb_path = :nglb, normalized_fbx_path = :nfbx,
                       normalized_tri_count = 12, optimized_glb_path = :opt
                WHERE id = :id
                """
            ),
            {"raw": RAW, "nglb": NORMALIZED_GLB, "nfbx": NORMALIZED_FBX, "opt": OPTIMIZED, "id": part_job_id},
        )
        return enqueue(conn, NewTask("catalog", job_id, part_job_id))


def run(engine: Engine, settings: Settings, provider) -> None:
    assert run_once(engine, settings, {"catalog": make_catalog_stage({"fixture": provider})}) is True


def asset_row(engine: Engine, part_job_id: UUID):
    with engine.connect() as conn:
        return conn.execute(
            text("SELECT * FROM assets WHERE part_job_id = :id"), {"id": part_job_id}
        ).one_or_none()


def status(engine: Engine, table: str, row_id: UUID) -> str:
    with engine.connect() as conn:
        return conn.execute(text(f"SELECT status FROM {table} WHERE id = :id"), {"id": row_id}).scalar_one()


def task_error(engine: Engine, task_id: UUID) -> str:
    with engine.connect() as conn:
        return conn.execute(text("SELECT last_error FROM tasks WHERE id = :id"), {"id": task_id}).scalar_one()


def test_a_finished_part_becomes_a_catalog_entry_and_the_job_is_done(
    engine: Engine, blender_settings: Settings, fake_fixture_provider, job_id: UUID,
    part_job_id: UUID, task_id: UUID,
) -> None:
    run(engine, blender_settings, fake_fixture_provider)

    asset = asset_row(engine, part_job_id)
    assert asset is not None
    for stored in (asset.glb_path, asset.fbx_path, asset.thumbnail_path):
        assert not Path(stored).is_absolute()
        assert (blender_settings.storage_dir / stored).is_file()

    # Generator vs shipped.
    assert (asset.tris_before, asset.tris_after) == (121073, 12)
    assert asset.bytes_before == (blender_settings.storage_dir / RAW).stat().st_size
    assert asset.bytes_after == (blender_settings.storage_dir / asset.glb_path).stat().st_size
    assert asset.output_licence == "CC0-1.0"

    with Image.open(blender_settings.storage_dir / asset.thumbnail_path) as strip:
        assert strip.size == (8 * 256, 256) and strip.mode == "RGBA"

    assert status(engine, "part_jobs", part_job_id) == "CATALOGED"
    assert status(engine, "jobs", job_id) == "DONE"
    with engine.connect() as conn:
        assert conn.execute(text("SELECT count(*) FROM tasks WHERE status = 'queued'")).scalar_one() == 0
    assert asset.lods is None  # no levels on record: a part from before migration 0012


def test_every_level_ships_beside_the_asset(
    engine: Engine, blender_settings: Settings, fake_fixture_provider, part_job_id: UUID, task_id: UUID,
) -> None:
    level_glb = "tasks/optimize/1/optimized_lod1.glb"
    (blender_settings.storage_dir / level_glb).write_bytes(box_glb())
    normalized = [{"level": 1, "share": 0.5, "target": 12, "triangles": 12, "texture_size": 512,
                   "glb": "tasks/normalize/1/normalized_lod1.glb"}]
    with engine.begin() as conn:
        conn.execute(
            text("UPDATE part_jobs SET normalized_lods = CAST(:n AS jsonb), "
                 "optimized_lods = CAST(:o AS jsonb) WHERE id = :id"),
            {"n": json.dumps(normalized), "o": json.dumps([{"level": 1, "glb": level_glb}]), "id": part_job_id},
        )
    run(engine, blender_settings, fake_fixture_provider)

    asset = asset_row(engine, part_job_id)
    [level] = asset.lods
    assert level["level"] == 1 and level["texture_size"] == 512 and level["triangles"] == 12
    shipped = blender_settings.storage_dir / level["glb_path"]
    assert shipped.name == "asset_lod1.glb"
    assert shipped.parent == (blender_settings.storage_dir / asset.glb_path).parent
    assert level["bytes"] == shipped.stat().st_size


def test_a_render_failure_fails_the_task_with_blenders_words(
    engine: Engine, blender_settings: Settings, fake_fixture_provider, part_job_id: UUID,
    task_id: UUID,
) -> None:
    (blender_settings.storage_dir / OPTIMIZED).write_text("not a mesh")
    run(engine, blender_settings, fake_fixture_provider)

    assert "exited with code 1" in task_error(engine, task_id)
    assert asset_row(engine, part_job_id) is None
    assert status(engine, "part_jobs", part_job_id) == "PROCESSING"  # retried, not judged


def test_a_missing_blender_says_how_to_fix_it(
    engine: Engine, settings: Settings, fake_fixture_provider, task_id: UUID
) -> None:
    missing = dataclasses.replace(settings, blender_bin="R:/nowhere/blender.exe")
    run(engine, missing, fake_fixture_provider)
    assert "set BLENDER_BIN in .env" in task_error(engine, task_id)


def test_an_unknown_licence_is_a_bug_not_a_verdict(
    engine: Engine, blender_settings: Settings, fake_fixture_provider, part_job_id: UUID,
    task_id: UUID, monkeypatch: pytest.MonkeyPatch,
) -> None:
    caps = dataclasses.replace(fake_fixture_provider.capabilities(), output_licence=None)
    monkeypatch.setattr(fake_fixture_provider, "capabilities", lambda: caps)
    run(engine, blender_settings, fake_fixture_provider)
    assert "no output licence" in task_error(engine, task_id)
    assert asset_row(engine, part_job_id) is None


def test_a_part_stopped_meanwhile_is_not_cataloged(
    engine: Engine, blender_settings: Settings, fake_fixture_provider, part_job_id: UUID,
    task_id: UUID,
) -> None:
    with engine.begin() as conn:
        conn.execute(text("UPDATE part_jobs SET status = 'REJECTED' WHERE id = :id"), {"id": part_job_id})
    run(engine, blender_settings, fake_fixture_provider)
    assert asset_row(engine, part_job_id) is None
