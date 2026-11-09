"""The kit_assemble stage through the real worker, real Postgres and real Blender.

Needs BLENDER_BIN and the database. Each part's shipped GLB is a small
textured box written straight into storage: what is under test is kit.glb,
its turntable, kit.json and the kit's clauses, not the stages before.
"""

from __future__ import annotations

import dataclasses
import json
import os
from pathlib import Path
from uuid import UUID

import pytest
from sqlalchemy import Engine, text

from assetpipe.config import Settings
from assetpipe.contract import CONTRACT_VERSION
from assetpipe.contract.asset import read_gltf_json
from assetpipe.queue.tasks import register_worker
from assetpipe.stages.kit_assemble import kit_assemble
from assetpipe.worker.worker import run_once
from tests.integration.test_kit_gate import kit, settle  # noqa: F401 - fixture
from tests.integration.test_kit_parts import parts_of
from tests.integration.test_plan_gate import (  # noqa: F401 - fixtures
    concept_job,
    one,
    plan_job,
    planning_job,
)

pytestmark = pytest.mark.blender

BLENDER = os.environ.get("BLENDER_BIN", "")
if not BLENDER or not Path(BLENDER).is_file():
    pytest.skip("BLENDER_BIN is not set to a Blender executable", allow_module_level=True)

from tests.blender.test_assemble_kit import part_glb  # noqa: I001 - after the skip, as that module skips too

SIZES = {"Thruster": ((0.3, 0.8, 0.3), 128), "Hull": ((2.0, 1.0, 1.5), 512)}


@pytest.fixture
def blender_settings(settings: Settings) -> Settings:
    return dataclasses.replace(settings, blender_bin=BLENDER)


def ship_all(engine: Engine, settings: Settings, job_id: UUID, placements: dict[str, list] | None = None) -> None:
    for part in parts_of(engine, job_id):
        stored = f"tasks/catalog/{part.id}/asset.glb"
        path = settings.storage_dir / stored
        path.parent.mkdir(parents=True, exist_ok=True)
        extents, texture = SIZES[part.name]
        part_glb(path, extents, texture, (200, 200, 200))
        kit_part = {**part.kit_part, "placements": (placements or {}).get(part.name, [])}
        with engine.begin() as conn:
            conn.execute(text("UPDATE part_jobs SET status = 'CATALOGED', source_image_path = 'x.png', "
                              "raw_up_axis = '+Y', kit_part = CAST(:k AS jsonb) WHERE id = :id"),
                         {"k": json.dumps(kit_part), "id": part.id})
            conn.execute(text("INSERT INTO assets (part_job_id, glb_path, tris_before, tris_after, bytes_before, "
                              "bytes_after, output_licence) VALUES (:id, :glb, 12, 12, 1, 1, 'MIT')"),
                         {"id": part.id, "glb": stored})
    settle(engine, job_id)


def assemble(engine: Engine, settings: Settings):
    with engine.begin() as conn:
        register_worker(conn, settings.worker_id, "test-host", 1)
    assert run_once(engine, settings, {"kit_assemble": kit_assemble})
    assert one(engine, "SELECT status FROM tasks WHERE stage = 'kit_assemble'").status == "succeeded"
    return one(engine, "SELECT * FROM kit_manifests")


def test_a_planned_kit_is_put_together_where_the_plan_says(engine: Engine, blender_settings: Settings,
                                                           kit: UUID) -> None:  # noqa: F811
    thrusters = [{"x": x, "y": 0.0, "z": -1.0, "turn": 0.0} for x in (-0.9, -0.3, 0.3, 0.9)]
    ship_all(engine, blender_settings, kit, {"Thruster": thrusters, "Hull": [{"x": 0, "y": 0, "z": 0, "turn": 0}]})
    manifest = assemble(engine, blender_settings)

    assert manifest.layout == "placed" and manifest.contract_version == CONTRACT_VERSION
    gltf = read_gltf_json(blender_settings.storage_dir / manifest.assembled_glb_path)
    assert len(gltf["meshes"]) == 2 and sum("mesh" in n for n in gltf["nodes"]) == 5
    assert (blender_settings.storage_dir / manifest.thumbnail_path).is_file()

    checks = {c["clause"]: c for c in manifest.checks}
    assert checks["K5"]["passed"]
    # 128 px over 0.8 m against 512 px over 2 m: 160 against 256 px a metre, within 1.5x of their median
    assert checks["K4"]["detail"]["px_per_m"] == {"thruster": 160.0, "hull": 256.0}

    shipped = json.loads((blender_settings.storage_dir / manifest.manifest_path).read_text(encoding="utf-8"))
    assert [p["key"] for p in shipped["parts"]] == ["thruster", "hull"] and shipped["missing"] == []
    assert shipped["assembled"]["meshes"] == 2 and shipped["files"]["kit_glb"] == manifest.assembled_glb_path


def test_a_kit_without_placements_is_lined_up_and_a_missing_part_shows(engine: Engine, blender_settings: Settings,
                                                                       kit: UUID) -> None:  # noqa: F811
    ship_all(engine, blender_settings, kit)
    thruster, _hull = parts_of(engine, kit)
    with engine.begin() as conn:  # the thruster turned out badly after all
        conn.execute(text("UPDATE part_jobs SET status = 'QUARANTINED' WHERE id = :id"), {"id": thruster.id})
    manifest = assemble(engine, blender_settings)

    assert manifest.layout == "line"
    checks = {c["clause"]: c for c in manifest.checks}
    assert not checks["K5"]["passed"] and checks["K5"]["detail"]["missing"] == ["thruster"]
    shipped = json.loads((blender_settings.storage_dir / manifest.manifest_path).read_text(encoding="utf-8"))
    assert [p["key"] for p in shipped["parts"]] == ["hull"] and shipped["missing"] == ["thruster"]
    assert one(engine, "SELECT status FROM jobs").status == "KIT_REVIEW"
