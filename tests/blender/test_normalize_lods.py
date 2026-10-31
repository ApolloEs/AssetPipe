"""blender/normalize.py's LOD chain, run in the real Blender (decision 0011).

The dirtied cannon is normalized as a prop with three levels. Each level is
checked on its own file: its target, its texture size, its own material, and
that it sits where LOD0 does. The levels are simplified by meshoptimizer
through gltfpack, so GLTFPACK_BIN must be set too. The FBX holds every level
as an LOD group, which Blender itself is asked to read back.
"""

from __future__ import annotations

import importlib.util
import json
import os
import subprocess
from pathlib import Path

import numpy as np
import pytest
import trimesh
from trimesh.visual.material import PBRMaterial
from trimesh.visual.texture import TextureVisuals

from assetpipe.config import PROJECT_ROOT
from assetpipe.contract.asset import load_asset, read_gltf_json
from assetpipe.contract.clauses.lods import LEVEL_SHRINK, MIN_LEVEL_TRIANGLES

pytestmark = pytest.mark.blender

BLENDER = os.environ.get("BLENDER_BIN", "")
if not BLENDER or not Path(BLENDER).is_file():
    pytest.skip("BLENDER_BIN is not set to a Blender executable", allow_module_level=True)
GLTFPACK = os.environ.get("GLTFPACK_BIN", "")
if not GLTFPACK or not Path(GLTFPACK).is_file():
    pytest.skip("GLTFPACK_BIN is not set to gltfpack, which simplifies the levels", allow_module_level=True)

SCRIPT = PROJECT_ROOT / "blender" / "normalize.py"
PROFILE = {
    "name": "prop", "up_axis": "+Y", "forward_axis": "+Z", "origin": "base_center",
    "max_triangles": 20000, "max_texture_size": 2048, "max_file_bytes": 8388608,
    "texture_size": 1024, "relaxed": [], "lods": [1.0, 0.5, 0.25],
}
SIZE = 1.8


def load_dirty():
    spec = importlib.util.spec_from_file_location("dirty", PROJECT_ROOT / "fixtures" / "dirty.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


dirty = load_dirty()


def run_blender(*args: str, timeout: int = 300) -> subprocess.CompletedProcess:
    return subprocess.run(
        [BLENDER, "--background", "--factory-startup", "--python-exit-code", "1", *args],
        capture_output=True, text=True, timeout=timeout, check=False,
    )


def normalize(raw: Path, work: Path, profile: dict, up_axis: str, levels: int, gltfpack=GLTFPACK) -> dict:
    job = {
        "input": str(raw),
        "output_glb": str(work / "normalized.glb"),
        "output_fbx": str(work / "normalized.fbx"),
        "output_lods": [str(work / f"normalized_lod{n}.glb") for n in range(1, levels)],
        "min_level_triangles": MIN_LEVEL_TRIANGLES,
        "gltfpack": gltfpack,
        "result": str(work / "result.json"),
        "declared_size_meters": SIZE,
        "up_axis": up_axis,
        "profile": profile,
    }
    (work / "job.json").write_text(json.dumps(job), encoding="utf-8")
    job["completed"] = run_blender("--python", str(SCRIPT), "--", str(work / "job.json"))
    return job


@pytest.fixture(scope="module")
def chain(tmp_path_factory) -> dict:
    work = tmp_path_factory.mktemp("cannon-lods")
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(dirty, "GENERATED", work)
        dirty.dirty("cannon-mobile")
    job = normalize(work / "cannon-mobile.glb", work, PROFILE, dirty.up_axis_for("cannon-mobile"), 3)
    completed = job["completed"]
    assert completed.returncode == 0, completed.stdout[-3000:] + completed.stderr[-3000:]
    job["result"] = json.loads(Path(job["result"]).read_text(encoding="utf-8"))
    return job


def test_every_level_lands_near_its_target(chain: dict) -> None:
    lod0 = chain["result"]["triangles_after"]
    levels = chain["result"]["lods"]
    assert [m["level"] for m in levels] == [1, 2]
    previous = lod0
    for made, share in zip(levels, (0.5, 0.25)):
        assert made["target"] == round(share * lod0)
        assert abs(made["triangles"] - made["target"]) <= 0.10 * made["target"], made
        assert made["triangles"] < previous
        previous = made["triangles"]
        # What the file holds, not what the script says about it
        assert len(load_asset(Path(made["glb"])).faces) == made["triangles"]


def test_each_level_is_baked_at_half_the_texture_above(chain: dict) -> None:
    for path, size, suffix in (
        (chain["output_glb"], 1024, ""),
        (chain["output_lods"][0], 512, "_LOD1"),
        (chain["output_lods"][1], 256, "_LOD2"),
    ):
        asset = load_asset(Path(path))
        assert set(asset.image_sizes) == {(size, size)}, path
        gltf = asset.gltf
        assert [m["name"] for m in gltf["materials"]] == [f"asset{suffix}"]
        assert {image["name"] for image in gltf["images"]} == {
            f"{role}{suffix}" for role in ("base_color", "metallic_roughness", "normal")
        }
        assert len([n for n in gltf["nodes"] if "mesh" in n]) == 1  # one level per file


def test_levels_sit_where_lod0_does(chain: dict) -> None:
    """Never placed again: the same origin and scale, so nothing jumps when an
    engine switches. Simplifying only moves vertices onto others, so a level
    stays inside LOD0's box, losing a little at the edges at most."""
    lod0 = load_asset(Path(chain["output_glb"]))
    low0, high0 = lod0.bounds
    for path in chain["output_lods"]:
        low, high = load_asset(Path(path)).bounds
        assert np.all(low >= low0 - 1e-5) and np.all(high <= high0 + 1e-5), path
        assert np.all(low - low0 <= LEVEL_SHRINK * SIZE) and np.all(high0 - high <= LEVEL_SHRINK * SIZE), path


READ_BACK = """
import bpy, json, sys
bpy.ops.import_scene.fbx(filepath=sys.argv[-1])
print("OBJECTS " + json.dumps({o.name: [o.type, o.parent.name if o.parent else None] for o in bpy.data.objects}))
"""


def test_the_fbx_holds_every_level_as_an_lod_group(chain: dict) -> None:
    fbx = Path(chain["output_fbx"])
    data = fbx.read_bytes()
    assert b"LodGroup" in data  # the empty's node type, which Unreal reads
    for image in ("base_color", "base_color_LOD1", "base_color_LOD2"):
        assert image.encode() in data  # every level's textures are embedded

    completed = run_blender("--python-expr", READ_BACK, "--", str(fbx))
    assert completed.returncode == 0, completed.stdout[-3000:] + completed.stderr[-3000:]
    line = next(line for line in completed.stdout.splitlines() if line.startswith("OBJECTS "))
    objects = json.loads(line.removeprefix("OBJECTS "))
    # Unity's convention: children named <name>_LOD0, _LOD1... under one parent
    assert objects["asset"] == ["EMPTY", None]
    for level in range(3):
        assert objects[f"asset_LOD{level}"] == ["MESH", "asset"]


def test_a_mesh_too_small_for_levels_ships_lod0_alone(tmp_path: Path) -> None:
    """A 12-triangle box: half of it is far under the floor, so no level is
    made, and the FBX is a plain mesh as before the chain existed."""
    box = trimesh.creation.box(extents=(1.0, 0.5, 0.6))
    box.visual = TextureVisuals(
        uv=np.zeros((len(box.vertices), 2)),
        material=PBRMaterial(baseColorFactor=[150, 150, 150, 255]),
    )
    raw = tmp_path / "raw.glb"
    raw.write_bytes(box.export(file_type="glb"))
    job = normalize(raw, tmp_path, PROFILE, "+Y", 3)
    assert job["completed"].returncode == 0, job["completed"].stderr[-3000:]
    result = json.loads(Path(job["result"]).read_text(encoding="utf-8"))
    assert result["lods"] == []
    assert not any(Path(path).exists() for path in job["output_lods"])
    assert b"LodGroup" not in Path(job["output_fbx"]).read_bytes()
    assert read_gltf_json(Path(job["output_glb"]))["materials"][0]["name"] == "asset"


def test_levels_need_gltfpack(tmp_path: Path) -> None:
    """Said plainly, rather than a chain made some other way."""
    box = trimesh.creation.box(extents=(1.0, 0.5, 0.6)).subdivide().subdivide().subdivide()
    raw = tmp_path / "raw.glb"
    raw.write_bytes(box.export(file_type="glb"))
    job = normalize(raw, tmp_path, PROFILE, "+Y", 3, gltfpack=None)
    assert job["completed"].returncode != 0
    assert "names no gltfpack" in job["completed"].stdout + job["completed"].stderr


def test_output_paths_must_match_the_profiles_levels(tmp_path: Path) -> None:
    """A caller that names too few files is a bug, said plainly, not a shorter chain."""
    box = trimesh.creation.box(extents=(1.0, 0.5, 0.6))
    raw = tmp_path / "raw.glb"
    raw.write_bytes(box.export(file_type="glb"))
    job = normalize(raw, tmp_path, PROFILE, "+Y", 2)  # one path, for a three-level profile
    assert job["completed"].returncode != 0
    assert "output_lods names 1 files" in job["completed"].stdout + job["completed"].stderr
