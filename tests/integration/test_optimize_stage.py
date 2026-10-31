"""The optimize stage through the real worker, real Postgres, real gltfpack and
real glTF-Validator. Needs GLTFPACK_BIN and GLTF_VALIDATOR_BIN.

The "normalized" mesh is a small textured box written straight into storage,
so no Blender is needed. Failure paths use a fake gltfpack (a .cmd wrapper
around a Python script) that writes a broken file, or nothing at all.
"""

from __future__ import annotations

import dataclasses
import json
import os
import struct
import sys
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
from assetpipe.queue.tasks import NewTask, enqueue, register_worker
from assetpipe.stages.optimize import optimize
from assetpipe.worker.worker import run_once

GLTFPACK = os.environ.get("GLTFPACK_BIN", "")
VALIDATOR = os.environ.get("GLTF_VALIDATOR_BIN", "")
if not VALIDATOR or not Path(VALIDATOR).is_file():
    pytest.skip("GLTF_VALIDATOR_BIN is not set to glTF-Validator", allow_module_level=True)
needs_gltfpack = pytest.mark.skipif(
    not GLTFPACK or not Path(GLTFPACK).is_file(), reason="GLTFPACK_BIN is not set to gltfpack"
)

NORMALIZED = "tasks/normalize/1/normalized.glb"


def golden_box() -> trimesh.Trimesh:
    box = trimesh.creation.box(extents=(1.8, 1.0, 0.6))
    box.apply_translation([0, 0.5, 0])
    vertices = box.vertices[box.faces].reshape(-1, 3)
    faces = np.arange(len(vertices)).reshape(-1, 3)
    uv = np.vstack([
        np.array([i % 4, i // 4]) * 0.25 + np.array([[0.1, 0.1], [0.9, 0.1], [0.1, 0.9]]) * 0.25
        for i in range(len(faces))
    ])
    # What normalize's bake writes: all three maps (contract E3).
    material = PBRMaterial(
        baseColorTexture=Image.new("RGB", (64, 64)),
        metallicRoughnessTexture=Image.new("RGB", (64, 64), (255, 255, 0)),
        normalTexture=Image.new("RGB", (64, 64), (128, 128, 255)),
    )
    return trimesh.Trimesh(
        vertices=vertices, faces=faces, vertex_normals=np.repeat(box.face_normals, 3, axis=0),
        visual=TextureVisuals(uv=uv, material=material), process=False,
    )


def with_lightmap_uv(glb: bytes) -> bytes:
    """TEXCOORD_1 pointing at TEXCOORD_0's accessor: valid lightmap UVs that
    no material reads, which is exactly what gltfpack would drop without -kv.
    (trimesh cannot write a second UV set.)"""
    json_length = struct.unpack_from("<I", glb, 12)[0]
    gltf = json.loads(glb[20 : 20 + json_length])
    for mesh in gltf["meshes"]:
        for primitive in mesh["primitives"]:
            primitive["attributes"]["TEXCOORD_1"] = primitive["attributes"]["TEXCOORD_0"]
    text_ = json.dumps(gltf).encode()
    text_ += b" " * (-len(text_) % 4)
    rest = glb[20 + json_length :]  # the BIN chunk, unchanged
    body = struct.pack("<I4s", len(text_), b"JSON") + text_ + rest
    return struct.pack("<4sII", b"glTF", 2, 12 + len(body)) + body


@pytest.fixture
def tool_settings(settings: Settings) -> Settings:
    return dataclasses.replace(settings, gltfpack_bin=GLTFPACK, gltf_validator_bin=VALIDATOR)


@pytest.fixture(autouse=True)
def worker(engine: Engine, tool_settings: Settings) -> None:
    with engine.begin() as conn:
        register_worker(conn, tool_settings.worker_id, "test-host", 1)


@pytest.fixture
def task_id(engine: Engine, tool_settings: Settings, job_id: UUID, part_job_id: UUID) -> UUID:
    """Where validate leaves a passing part: PROCESSING, normalized result stored."""
    path = tool_settings.storage_dir / NORMALIZED
    path.parent.mkdir(parents=True)
    scene = trimesh.Scene()
    scene.add_geometry(golden_box(), node_name="asset")
    path.write_bytes(with_lightmap_uv(scene.export(file_type="glb")))
    with engine.begin() as conn:
        conn.execute(text("UPDATE jobs SET status = 'IN_PROGRESS' WHERE id = :id"), {"id": job_id})
        conn.execute(
            text(
                "UPDATE part_jobs SET status = 'PROCESSING', raw_up_axis = '+Z', "
                "normalized_glb_path = :glb, normalized_fbx_path = 'x.fbx', normalized_tri_count = 12 "
                "WHERE id = :id"
            ),
            {"glb": NORMALIZED, "id": part_job_id},
        )
        return enqueue(conn, NewTask("optimize", job_id, part_job_id))


def fake_gltfpack(tmp_path: Path, writes: bytes | None) -> str:
    """A stand-in gltfpack: exits 0 and writes `writes` to -o (or nothing)."""
    script = tmp_path / "fake_gltfpack.py"
    script.write_text(
        "import sys\n"
        f"payload = {writes!r}\n"
        "if payload is not None:\n"
        "    out = sys.argv[sys.argv.index('-o') + 1]\n"
        "    open(out, 'wb').write(payload)\n",
        encoding="utf-8",
    )
    wrapper = tmp_path / "gltfpack.cmd"
    wrapper.write_text(f'@"{sys.executable}" "{script}" %*\r\n', encoding="utf-8")
    return str(wrapper)


def run(engine: Engine, settings: Settings) -> None:
    assert run_once(engine, settings, {"optimize": optimize}) is True


def results(engine: Engine, task_id: UUID) -> dict:
    with engine.connect() as conn:
        rows = conn.execute(
            text("SELECT clause, passed, detail FROM validation_results WHERE task_id = :id"),
            {"id": task_id},
        ).all()
    return {r.clause: r for r in rows}


def part_row(engine: Engine, part_job_id: UUID):
    with engine.connect() as conn:
        return conn.execute(
            text("SELECT status, optimized_glb_path FROM part_jobs WHERE id = :id"), {"id": part_job_id}
        ).one()


def queued(engine: Engine) -> list[str]:
    with engine.connect() as conn:
        return [r.stage for r in conn.execute(text("SELECT stage FROM tasks WHERE status = 'queued'"))]


def gltf_json(path: Path) -> dict:
    data = path.read_bytes()
    length, _ = struct.unpack_from("<I4s", data, 12)
    return json.loads(data[20 : 20 + length])


@needs_gltfpack
def test_optimized_file_is_valid_quantized_and_queues_catalog(
    engine: Engine, tool_settings: Settings, part_job_id: UUID, task_id: UUID
) -> None:
    run(engine, tool_settings)

    recorded = results(engine, task_id)
    # Format, triangles and maps: what packing could have broken (addendum 7).
    assert set(recorded) == {"format", "P1", "E3"}
    assert all(r.passed for r in recorded.values()), {c: r.detail for c, r in recorded.items()}
    assert recorded["P1"].detail == {
        "title": "optimization preserved the triangle count",
        "profile_fingerprint": recorded["P1"].detail["profile_fingerprint"],
        "optimized": 12, "normalized": 12,
    }

    part = part_row(engine, part_job_id)
    assert part.status == "PROCESSING"
    assert not Path(part.optimized_glb_path).is_absolute()
    gltf = gltf_json(tool_settings.storage_dir / part.optimized_glb_path)
    assert "KHR_mesh_quantization" in gltf["extensionsRequired"]
    assert queued(engine) == ["catalog"]


@needs_gltfpack
def test_lightmap_uvs_survive_packing(
    engine: Engine, tool_settings: Settings, part_job_id: UUID, task_id: UUID
) -> None:
    """gltfpack drops attributes no material reads unless told -kv."""
    run(engine, tool_settings)
    gltf = gltf_json(tool_settings.storage_dir / part_row(engine, part_job_id).optimized_glb_path)
    attributes = [p["attributes"] for m in gltf["meshes"] for p in m["primitives"]]
    assert all("TEXCOORD_1" in a for a in attributes)


@needs_gltfpack
def test_quantization_puts_a_transform_on_the_node(
    engine: Engine, tool_settings: Settings, part_job_id: UUID, task_id: UUID
) -> None:
    """Why the mesh contract's A4 is not re-run here: this is by design."""
    run(engine, tool_settings)
    gltf = gltf_json(tool_settings.storage_dir / part_row(engine, part_job_id).optimized_glb_path)
    node = next(n for n in gltf["nodes"] if "mesh" in n)
    assert {"translation", "scale", "matrix"} & set(node)


@needs_gltfpack
def test_every_level_is_packed_and_checked(
    engine: Engine, tool_settings: Settings, part_job_id: UUID, task_id: UUID
) -> None:
    """Each level after LOD0 gets its own gltfpack run and its own format, P1 and E3 (decision 0011)."""
    level_glb = "tasks/normalize/1/normalized_lod1.glb"
    (tool_settings.storage_dir / level_glb).write_bytes((tool_settings.storage_dir / NORMALIZED).read_bytes())
    level = {"level": 1, "share": 0.5, "target": 12, "triangles": 12, "texture_size": 64, "glb": level_glb}
    with engine.begin() as conn:
        conn.execute(
            text("UPDATE part_jobs SET normalized_lods = CAST(:levels AS jsonb) WHERE id = :id"),
            {"levels": json.dumps([level]), "id": part_job_id},
        )
    run(engine, tool_settings)

    with engine.connect() as conn:
        rows = conn.execute(
            text("SELECT clause, lod, passed FROM validation_results WHERE task_id = :id"), {"id": task_id}
        ).all()
        optimized = conn.execute(
            text("SELECT optimized_lods FROM part_jobs WHERE id = :id"), {"id": part_job_id}
        ).scalar_one()
    assert {(r.clause, r.lod) for r in rows} == {(c, lod) for c in ("format", "P1", "E3") for lod in (0, 1)}
    assert all(r.passed for r in rows)
    assert [m["level"] for m in optimized] == [1]
    packed = tool_settings.storage_dir / optimized[0]["glb"]
    assert packed.name == "optimized_lod1.glb"
    assert "KHR_mesh_quantization" in gltf_json(packed)["extensionsRequired"]
    assert queued(engine) == ["catalog"]


@needs_gltfpack
def test_a_part_without_levels_keeps_none_on_record(
    engine: Engine, tool_settings: Settings, part_job_id: UUID, task_id: UUID
) -> None:
    """Normalized before migration 0012: NULL stays NULL ("not recorded"), not an empty chain."""
    run(engine, tool_settings)
    with engine.connect() as conn:
        optimized = conn.execute(
            text("SELECT optimized_lods FROM part_jobs WHERE id = :id"), {"id": part_job_id}
        ).scalar_one()
    assert optimized is None


def test_a_broken_optimized_file_is_quarantined(
    engine: Engine, tool_settings: Settings, job_id: UUID, part_job_id: UUID, task_id: UUID,
    tmp_path: Path,
) -> None:
    broken = dataclasses.replace(
        tool_settings, gltfpack_bin=fake_gltfpack(tmp_path, b"glTF\x02\x00\x00\x00 not a real glb at all")
    )
    run(engine, broken)

    recorded = results(engine, task_id)
    assert not recorded["format"].passed and recorded["format"].detail["errors"] > 0
    assert not recorded["P1"].passed
    assert not recorded["E3"].passed
    assert part_row(engine, part_job_id) == ("QUARANTINED", None)
    with engine.connect() as conn:
        assert conn.execute(text("SELECT status FROM jobs WHERE id = :id"), {"id": job_id}).scalar_one() == "FAILED"
    assert queued(engine) == []


def test_exit_zero_without_a_file_fails_the_task(
    engine: Engine, tool_settings: Settings, part_job_id: UUID, task_id: UUID, tmp_path: Path
) -> None:
    silent = dataclasses.replace(tool_settings, gltfpack_bin=fake_gltfpack(tmp_path, None))
    run(engine, silent)
    with engine.connect() as conn:
        task = conn.execute(text("SELECT status, last_error FROM tasks WHERE id = :id"), {"id": task_id}).one()
    assert task.status == "queued"  # retried: a tool problem, not a verdict
    assert "wrote no optimized.glb" in task.last_error
    assert results(engine, task_id) == {}


def test_a_missing_gltfpack_says_how_to_fix_it(
    engine: Engine, tool_settings: Settings, task_id: UUID
) -> None:
    missing = dataclasses.replace(tool_settings, gltfpack_bin="R:/nowhere/gltfpack.exe")
    run(engine, missing)
    with engine.connect() as conn:
        error = conn.execute(text("SELECT last_error FROM tasks WHERE id = :id"), {"id": task_id}).scalar_one()
    assert "set GLTFPACK_BIN in .env" in error


def test_a_part_stopped_meanwhile_is_not_optimized(
    engine: Engine, tool_settings: Settings, part_job_id: UUID, task_id: UUID
) -> None:
    with engine.begin() as conn:
        conn.execute(text("UPDATE part_jobs SET status = 'REJECTED' WHERE id = :id"), {"id": part_job_id})
    run(engine, tool_settings)
    assert results(engine, task_id) == {}
    assert queued(engine) == []
