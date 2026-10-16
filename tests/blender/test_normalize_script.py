"""blender/normalize.py, run in the real Blender on every fixture.

Needs BLENDER_BIN (from .env) but no database. Each fixture is dirtied fresh
into a temp folder by fixtures/dirty.py, normalized, then checked with trimesh
against the contract and against the clean original it came from. Checking
against the original is what proves the orientation was recovered: the script
is never trusted to report on itself.
"""

from __future__ import annotations

import importlib.util
import json
import os
import struct
import subprocess
from pathlib import Path

import numpy as np
import pytest
import trimesh

from assetpipe.config import PROJECT_ROOT

pytestmark = pytest.mark.blender

BLENDER = os.environ.get("BLENDER_BIN", "")
if not BLENDER or not Path(BLENDER).is_file():
    pytest.skip("BLENDER_BIN is not set to a Blender executable", allow_module_level=True)

SCRIPT = PROJECT_ROOT / "blender" / "normalize.py"
FIXTURES = ("cannon-mobile", "ship-pirate-medium", "tree-park-pine-large")
PROFILE = {
    "name": "prop", "up_axis": "+Y", "forward_axis": "+Z", "origin": "base_center",
    "max_triangles": 20000, "max_texture_size": 2048, "max_file_bytes": 8388608,
}
SIZE = 1.8


def load_dirty():
    spec = importlib.util.spec_from_file_location("dirty", PROJECT_ROOT / "fixtures" / "dirty.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


dirty = load_dirty()


def up_axis_of(name: str) -> str:
    """The direction dirty.py rotated this fixture's real up to (its own rule)."""
    return sorted(dirty.UP_AXIS_ROTATIONS)[dirty.seed_for(name) % len(dirty.UP_AXIS_ROTATIONS)]


def run_normalize(job: dict, workdir: Path) -> subprocess.CompletedProcess:
    job_path = workdir / "job.json"
    job_path.write_text(json.dumps(job), encoding="utf-8")
    return subprocess.run(
        [BLENDER, "--background", "--factory-startup", "--python-exit-code", "1",
         "--python", str(SCRIPT), "--", str(job_path)],
        capture_output=True, text=True, timeout=300,
    )


@pytest.fixture(scope="module", params=FIXTURES)
def normalized(request, tmp_path_factory) -> dict:
    name = request.param
    work = tmp_path_factory.mktemp(name)
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(dirty, "GENERATED", work)
        dirty.dirty(name)

    job = {
        "input": str(work / f"{name}.glb"),
        "output_glb": str(work / "normalized.glb"),
        "output_fbx": str(work / "normalized.fbx"),
        "result": str(work / "result.json"),
        "declared_size_meters": SIZE,
        "up_axis": up_axis_of(name),
        "profile": PROFILE,
    }
    completed = run_normalize(job, work)
    assert completed.returncode == 0, completed.stdout[-3000:] + completed.stderr[-3000:]

    scene = trimesh.load(job["output_glb"], force="scene", process=False)
    return {
        "name": name,
        "job": job,
        "result": json.loads(Path(job["result"]).read_text()),
        "mesh": scene.dump(concatenate=True),
        "gltf": gltf_json(Path(job["output_glb"])),
    }


def gltf_json(path: Path) -> dict:
    data = path.read_bytes()
    length, _ = struct.unpack_from("<I4s", data, 12)
    return json.loads(data[20 : 20 + length])


def extent(mesh: trimesh.Trimesh) -> np.ndarray:
    low, high = mesh.bounds
    return high - low


# --- the contract, measured independently -------------------------------------------


def test_scaled_to_the_declared_size(normalized: dict) -> None:
    assert extent(normalized["mesh"]).max() == pytest.approx(SIZE, rel=0.02)


def test_origin_is_the_base_centre(normalized: dict) -> None:
    low, high = normalized["mesh"].bounds
    assert low[1] == pytest.approx(0.0, abs=1e-4)  # resting on the floor (glTF y is up)
    centre = (low + high) / 2
    assert centre[0] == pytest.approx(0.0, abs=1e-4)
    assert centre[2] == pytest.approx(0.0, abs=1e-4)


def test_up_is_recovered(normalized: dict) -> None:
    """The output has the clean original's proportions, axis by axis."""
    source = trimesh.load(
        PROJECT_ROOT / "fixtures" / "source" / f"{normalized['name']}.glb", force="scene"
    ).dump(concatenate=True)
    expected = extent(source) / extent(source).max()
    actual = extent(normalized["mesh"]) / extent(normalized["mesh"]).max()
    np.testing.assert_allclose(actual, expected, atol=0.02)


def test_within_the_triangle_budget(normalized: dict) -> None:
    assert len(normalized["mesh"].faces) <= PROFILE["max_triangles"]
    assert normalized["result"]["triangles_after"] == len(normalized["mesh"].faces)


def test_one_object_with_transforms_applied(normalized: dict) -> None:
    nodes = [n for n in normalized["gltf"]["nodes"] if "mesh" in n]
    assert len(nodes) == 1  # loose parts merged
    for key in ("matrix", "scale", "rotation", "translation"):
        assert key not in nodes[0]


def test_uvs_inside_the_unit_square(normalized: dict) -> None:
    uv = normalized["mesh"].visual.uv
    assert uv is not None
    assert uv.min() >= 0.0 and uv.max() <= 1.0


def test_fbx_is_written(normalized: dict) -> None:
    assert Path(normalized["job"]["output_fbx"]).stat().st_size > 0


# --- failure is loud ------------------------------------------------------------------


def test_a_broken_input_exits_non_zero(tmp_path: Path) -> None:
    """--python-exit-code 1: without it Blender exits 0 even when the script raises."""
    bad = tmp_path / "raw.glb"
    bad.write_text("not a mesh")
    job = {
        "input": str(bad), "output_glb": str(tmp_path / "o.glb"),
        "output_fbx": str(tmp_path / "o.fbx"), "result": str(tmp_path / "r.json"),
        "declared_size_meters": SIZE, "up_axis": "+Y", "profile": PROFILE,
    }
    completed = run_normalize(job, tmp_path)
    assert completed.returncode != 0
    assert not (tmp_path / "r.json").exists()
