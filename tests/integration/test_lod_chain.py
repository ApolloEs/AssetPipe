"""The LOD chain end to end (decision 0011): the dirtied cannon goes through
normalize, validate, optimize and catalog with the real worker, Postgres,
Blender, glTF-Validator and gltfpack, as a prop with three levels.

What a fixture job does after its asset gate, without the stack around it:
each stage is run by the worker exactly as it would be in Docker.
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
from assetpipe.stages.catalog import make_catalog_stage
from assetpipe.stages.normalize import normalize
from assetpipe.stages.optimize import optimize
from assetpipe.stages.validate import make_validate_stage
from assetpipe.worker.worker import run_once

pytestmark = pytest.mark.blender

TOOLS = {name: os.environ.get(name, "") for name in ("BLENDER_BIN", "GLTFPACK_BIN", "GLTF_VALIDATOR_BIN")}
missing = [name for name, path in TOOLS.items() if not path or not Path(path).is_file()]
if missing:
    pytest.skip(f"{', '.join(missing)} not set to the tool", allow_module_level=True)

ASSET = "cannon-mobile"
RAW = "tasks/mesh/1/raw.glb"


def load_dirty():
    spec = importlib.util.spec_from_file_location("dirty", PROJECT_ROOT / "fixtures" / "dirty.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


dirty = load_dirty()


@pytest.fixture
def tool_settings(settings: Settings) -> Settings:
    return dataclasses.replace(
        settings, blender_bin=TOOLS["BLENDER_BIN"], gltfpack_bin=TOOLS["GLTFPACK_BIN"],
        gltf_validator_bin=TOOLS["GLTF_VALIDATOR_BIN"],
    )


@pytest.fixture
def shipped(
    engine: Engine, tool_settings: Settings, fake_fixture_provider, job_id: UUID, part_job_id: UUID,
    record_decision, tmp_path: Path,
) -> UUID:
    """Run the cannon from its accepted asset gate to the catalog; returns the part."""
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(dirty, "GENERATED", tmp_path)
        dirty.dirty(ASSET)
    raw = tool_settings.storage_dir / RAW
    raw.parent.mkdir(parents=True)
    shutil.copyfile(tmp_path / f"{ASSET}.glb", raw)
    with engine.begin() as conn:
        register_worker(conn, tool_settings.worker_id, "test-host", 1)
        conn.execute(
            text("UPDATE jobs SET status = 'IN_PROGRESS', declared_size_meters = 1.8, "
                 "confirmed_mode = 'single', provider_model_version = 'fixture-test' WHERE id = :id"),
            {"id": job_id},
        )
        conn.execute(
            text("UPDATE part_jobs SET status = 'PROCESSING', raw_mesh_path = :raw, "
                 "raw_tri_count = 121073, raw_up_axis = :up WHERE id = :id"),
            {"raw": RAW, "up": dirty.up_axis_for(ASSET), "id": part_job_id},
        )
    record_decision(job_id, gate="concept", decision="accept", confirmed_mode="single",
                    subject={"prompt": "a cannon", "candidates": [], "chosen": "c.png"})
    record_decision(job_id, gate="asset", decision="accept", part_job_id=part_job_id)
    with engine.begin() as conn:
        enqueue(conn, NewTask("normalize", job_id, part_job_id))

    providers = {"fixture": fake_fixture_provider}
    stages = {
        "normalize": normalize, "validate": make_validate_stage(providers),
        "optimize": optimize, "catalog": make_catalog_stage(providers),
    }
    for _ in stages:  # each stage queues the next; a quarantine stops the run early
        if not run_once(engine, tool_settings, stages):
            break
    return part_job_id


def test_the_cannon_ships_a_valid_three_level_chain(
    engine: Engine, tool_settings: Settings, job_id: UUID, shipped: UUID
) -> None:
    with engine.connect() as conn:
        job_status = conn.execute(text("SELECT status FROM jobs WHERE id = :id"), {"id": job_id}).scalar_one()
        asset = conn.execute(text("SELECT * FROM assets WHERE part_job_id = :id"), {"id": shipped}).one()
        results = conn.execute(
            text("SELECT clause, lod, severity, passed, detail FROM validation_results "
                 "WHERE part_job_id = :id"),
            {"id": shipped},
        ).all()
    hard_failures = {(r.clause, r.lod): r.detail for r in results if r.severity == "hard" and not r.passed}
    assert job_status == "DONE", hard_failures

    # Three levels, each fewer triangles than the one above, each its own file
    assert [m["level"] for m in asset.lods] == [1, 2]
    assert [m["texture_size"] for m in asset.lods] == [512, 256]
    triangles = [asset.tris_after, *(m["triangles"] for m in asset.lods)]
    assert triangles == sorted(triangles, reverse=True) and len(set(triangles)) == 3
    for made in asset.lods:
        assert (tool_settings.storage_dir / made["glb_path"]).stat().st_size == made["bytes"]

    # The contract, per level: the mesh clauses and format on each, in validate;
    # format, P1 and E3 on each again after packing; D4 once for the chain.
    levels = {r.lod for r in results}
    assert levels == {0, 1, 2}
    d4 = next(r for r in results if r.clause == "D4")
    assert d4.passed and d4.lod == 0, d4.detail
    for level in (1, 2):
        judged = {r.clause for r in results if r.lod == level}
        assert {"C1", "C4", "E2", "E5", "format", "P1", "E3"} <= judged
        assert not judged & {"A1", "B1"}  # placement is LOD0's; D4 holds each level to it

    # One FBX for every level, as an LOD group
    assert b"LodGroup" in (tool_settings.storage_dir / asset.fbx_path).read_bytes()
