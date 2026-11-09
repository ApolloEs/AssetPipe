"""The normalize stage through the real worker, real Postgres and real Blender.

Needs BLENDER_BIN and the database. The raw mesh is the dirtied cannon,
produced fresh by fixtures/dirty.py into the test's storage, exactly as the
mesh stage would have left it.
"""

from __future__ import annotations

import dataclasses
import importlib.util
import os
import shutil
from pathlib import Path
from uuid import UUID

import pytest
from sqlalchemy import Engine, text

from assetpipe.config import PROJECT_ROOT, Settings
from assetpipe.queue.tasks import NewTask, enqueue, register_worker
from assetpipe.stages import normalize as normalize_module
from assetpipe.stages.normalize import normalize
from assetpipe.worker.worker import run_once

pytestmark = pytest.mark.blender

BLENDER = os.environ.get("BLENDER_BIN", "")
if not BLENDER or not Path(BLENDER).is_file():
    pytest.skip("BLENDER_BIN is not set to a Blender executable", allow_module_level=True)
GLTFPACK = os.environ.get("GLTFPACK_BIN", "")  # the profile's levels are simplified with it
if not GLTFPACK or not Path(GLTFPACK).is_file():
    pytest.skip("GLTFPACK_BIN is not set to gltfpack", allow_module_level=True)

ASSET = "cannon-mobile"
RAW = "tasks/mesh/1/raw.glb"


def load_dirty():
    spec = importlib.util.spec_from_file_location("dirty", PROJECT_ROOT / "fixtures" / "dirty.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


dirty = load_dirty()


@pytest.fixture(scope="module")
def dirty_cannon(tmp_path_factory) -> Path:
    folder = tmp_path_factory.mktemp("generated")
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(dirty, "GENERATED", folder)
        dirty.dirty(ASSET)
    return folder / f"{ASSET}.glb"


@pytest.fixture
def blender_settings(settings: Settings) -> Settings:
    return dataclasses.replace(settings, blender_bin=BLENDER, gltfpack_bin=GLTFPACK)


@pytest.fixture(autouse=True)
def worker(engine: Engine, blender_settings: Settings) -> None:
    with engine.begin() as conn:
        register_worker(conn, blender_settings.worker_id, "test-host", 1)


@pytest.fixture
def task_id(
    engine: Engine, blender_settings: Settings, dirty_cannon: Path, job_id: UUID, part_job_id: UUID
) -> UUID:
    """The state the asset gate leaves after an accept: PROCESSING, up axis known."""
    raw = blender_settings.storage_dir / RAW
    raw.parent.mkdir(parents=True)
    shutil.copyfile(dirty_cannon, raw)
    with engine.begin() as conn:
        conn.execute(
            text("UPDATE jobs SET status = 'IN_PROGRESS', declared_size_meters = 1.8 WHERE id = :id"),
            {"id": job_id},
        )
        conn.execute(
            text(
                "UPDATE part_jobs SET status = 'PROCESSING', raw_mesh_path = :raw, "
                "raw_tri_count = 121073, raw_up_axis = :up WHERE id = :id"
            ),
            {"raw": RAW, "up": dirty.up_axis_for(ASSET), "id": part_job_id},
        )
        return enqueue(conn, NewTask("normalize", job_id, part_job_id))


def run(engine: Engine, settings: Settings) -> None:
    assert run_once(engine, settings, {"normalize": normalize}) is True


def part_row(engine: Engine, part_job_id: UUID):
    with engine.connect() as conn:
        return conn.execute(
            text(
                "SELECT status, normalized_glb_path, normalized_fbx_path, normalized_tri_count, "
                "normalized_lods FROM part_jobs WHERE id = :id"
            ),
            {"id": part_job_id},
        ).one()


def task_row(engine: Engine, task_id: UUID):
    with engine.connect() as conn:
        return conn.execute(
            text("SELECT status, last_error FROM tasks WHERE id = :id"), {"id": task_id}
        ).one()


def test_normalized_result_is_stored_and_validate_is_queued(
    engine: Engine, blender_settings: Settings, part_job_id: UUID, task_id: UUID
) -> None:
    run(engine, blender_settings)

    assert task_row(engine, task_id).status == "succeeded"
    part = part_row(engine, part_job_id)
    assert part.status == "PROCESSING"  # validate decides what happens next
    assert 0 < part.normalized_tri_count <= 20000  # the prop budget
    for stored in (part.normalized_glb_path, part.normalized_fbx_path):
        assert not Path(stored).is_absolute()
        assert (blender_settings.storage_dir / stored).stat().st_size > 0
    # The prop's chain (decision 0011): LOD1 and LOD2, each its own file
    assert [(m["level"], m["share"], m["texture_size"]) for m in part.normalized_lods] == [
        (1, 0.5, 512), (2, 0.25, 256),
    ]
    for made in part.normalized_lods:
        assert made["triangles"] < part.normalized_tri_count
        assert (blender_settings.storage_dir / made["glb"]).stat().st_size > 0
    with engine.connect() as conn:
        queued = conn.execute(
            text("SELECT stage, part_job_id FROM tasks WHERE status = 'queued'")
        ).all()
    assert [tuple(t) for t in queued] == [("validate", part_job_id)]


def test_a_broken_raw_mesh_fails_with_blenders_own_words(
    engine: Engine, blender_settings: Settings, part_job_id: UUID, task_id: UUID
) -> None:
    (blender_settings.storage_dir / RAW).write_text("not a mesh")
    run(engine, blender_settings)

    task = task_row(engine, task_id)
    assert task.status == "queued"  # retried after backoff
    assert "exited with code 1" in task.last_error
    assert "Traceback" in task.last_error  # the end of blender.log, not just "failed"
    assert part_row(engine, part_job_id).normalized_glb_path is None


def test_exit_code_zero_without_outputs_is_still_a_failure(
    engine: Engine, blender_settings: Settings, task_id: UUID, tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    lazy = tmp_path / "lazy.py"
    lazy.write_text("print('pretending to have normalized')\n")
    monkeypatch.setattr(normalize_module, "BLENDER_SCRIPT", lazy)

    run(engine, blender_settings)

    assert "wrote no normalized.glb" in task_row(engine, task_id).last_error


def test_a_missing_blender_says_how_to_fix_it(
    engine: Engine, settings: Settings, task_id: UUID
) -> None:
    missing = dataclasses.replace(settings, blender_bin="R:/nowhere/blender.exe")
    run(engine, missing)
    assert "set BLENDER_BIN in .env" in task_row(engine, task_id).last_error


def test_a_part_from_before_0003_goes_back_to_the_gate(
    engine: Engine, blender_settings: Settings, part_job_id: UUID, task_id: UUID
) -> None:
    """Such a part can only exist from before the NOT VALID check, so recreate one
    by lifting the check for a moment, exactly as the old database had it."""
    with engine.begin() as conn:
        conn.execute(text("ALTER TABLE part_jobs DROP CONSTRAINT ck_part_jobs_up_known_after_review"))
        conn.execute(text("UPDATE part_jobs SET raw_up_axis = NULL WHERE id = :id"), {"id": part_job_id})
        conn.execute(
            text(
                "ALTER TABLE part_jobs ADD CONSTRAINT ck_part_jobs_up_known_after_review CHECK ("
                "status NOT IN ('PROCESSING', 'QUARANTINED', 'CATALOGED') OR raw_up_axis IS NOT NULL"
                ") NOT VALID"
            )
        )

    run(engine, blender_settings)

    assert task_row(engine, task_id).status == "succeeded"  # no attempts used up
    assert part_row(engine, part_job_id).status == "ASSET_REVIEW"
    with engine.connect() as conn:
        assert conn.execute(text("SELECT count(*) FROM tasks WHERE stage = 'validate'")).scalar_one() == 0


def test_a_grid_kit_part_is_fitted_to_its_box_and_says_how(
    engine: Engine, blender_settings: Settings, job_id: UUID, part_job_id: UUID, task_id: UUID
) -> None:
    import json

    from assetpipe.contract.asset import load_asset

    kit_part = {"key": "cannon", "pivot": {"x": "min", "y": "min", "z": "min"},
                "box_m": {"width": 1.5, "height": 1.0, "depth": 1.0}, "count": 1, "placements": []}
    with engine.begin() as conn:
        conn.execute(text("UPDATE jobs SET confirmed_mode = 'kit' WHERE id = :id"), {"id": job_id})
        conn.execute(
            text("UPDATE part_jobs SET prompt = 'a cannon', declared_size_meters = 1.5, profile = 'prop', "
                 "seed = 7, kit_part = CAST(:kit AS jsonb) WHERE id = :id"),
            {"kit": json.dumps(kit_part), "id": part_job_id},
        )
    run(engine, blender_settings)

    assert task_row(engine, task_id).status == "succeeded"
    with engine.connect() as conn:
        part = conn.execute(text("SELECT fit, normalized_glb_path FROM part_jobs WHERE id = :id"),
                            {"id": part_job_id}).one()
    assert set(part.fit) >= {"yaw_found_degrees", "squared_up", "quarter_turned", "box_slivers_removed",
                             "stretch", "stretch_worst"}
    low, high = load_asset(blender_settings.storage_dir / part.normalized_glb_path).bounds
    assert abs(low).max() < 0.01  # the back left of its base, at the origin
    assert abs(high - [1.5, 1.0, 1.0]).max() < 0.02  # exactly its box
