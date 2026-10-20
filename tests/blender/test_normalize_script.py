"""blender/normalize.py, run in the real Blender on every fixture.

Needs BLENDER_BIN (from .env) but no database. Each fixture is dirtied fresh
into a temp folder by fixtures/dirty.py, normalized, then checked with trimesh
against the contract and against the clean original it came from. Checking
against the original is what proves the orientation was recovered: the script
is never trusted to report on itself.
"""

from __future__ import annotations

import importlib.util
import io
import json
import os
import struct
import subprocess
from pathlib import Path

import numpy as np
import pytest
import trimesh
from PIL import Image

from assetpipe.config import PROJECT_ROOT

pytestmark = pytest.mark.blender

BLENDER = os.environ.get("BLENDER_BIN", "")
if not BLENDER or not Path(BLENDER).is_file():
    pytest.skip("BLENDER_BIN is not set to a Blender executable", allow_module_level=True)

SCRIPT = PROJECT_ROOT / "blender" / "normalize.py"
FIXTURES = ("cannon-mobile", "ship-pirate-medium", "tree-park-pine-large", "truck-grey")
PROFILE = {
    "name": "prop", "up_axis": "+Y", "forward_axis": "+Z", "origin": "base_center",
    "max_triangles": 20000, "max_texture_size": 2048, "max_file_bytes": 8388608,
    "texture_size": 1024,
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
    gltf, binary = glb_chunks(Path(job["output_glb"]))
    images = {
        image.get("name"): Image.open(io.BytesIO(view_bytes(gltf, binary, image["bufferView"])))
        for image in gltf.get("images", [])
    }
    return {
        "name": name,
        "job": job,
        "result": json.loads(Path(job["result"]).read_text()),
        "mesh": scene.dump(concatenate=True),
        "gltf": gltf,
        "images": [img.size for img in images.values()],
        "base_color": images.get("base_color"),
    }


def glb_chunks(path: Path) -> tuple[dict, bytes]:
    data = path.read_bytes()
    length, _ = struct.unpack_from("<I4s", data, 12)
    bin_length = struct.unpack_from("<I", data, 20 + length)[0]
    return json.loads(data[20 : 20 + length]), data[28 + length : 28 + length + bin_length]


def view_bytes(gltf: dict, binary: bytes, index: int) -> bytes:
    view = gltf["bufferViews"][index]
    start = view.get("byteOffset", 0)
    return binary[start : start + view["byteLength"]]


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


def test_fbx_is_written_with_its_textures(normalized: dict) -> None:
    """Embedded, so the FBX is one self-contained file. FBX's material model
    has no packed metallic-roughness map: base colour and normal are what
    survive the format; the GLB carries all three."""
    fbx = Path(normalized["job"]["output_fbx"]).read_bytes()
    for image in ("base_color", "normal"):
        assert image.encode() in fbx


# --- the bake ------------------------------------------------------------------------


def test_one_material_with_every_required_map(normalized: dict) -> None:
    from assetpipe.contract.clauses.texturing import required_maps_clause

    gltf = normalized["gltf"]
    assert len(gltf["materials"]) == 1  # three source materials on the tree become one
    result = required_maps_clause(gltf)
    assert result.passed, result.detail
    sizes = {tuple(s) for s in normalized["images"]}
    assert sizes == {(PROFILE["texture_size"], PROFILE["texture_size"])}


def test_a_second_uv_set_for_lightmaps(normalized: dict) -> None:
    attributes = [p["attributes"] for m in normalized["gltf"]["meshes"] for p in m["primitives"]]
    assert all({"TEXCOORD_0", "TEXCOORD_1", "TANGENT"} <= set(a) for a in attributes)


def surface_colour(mesh: trimesh.Trimesh, samples: int = 20000) -> np.ndarray:
    """The mean base colour over the surface, by area: sample points, read
    the texture at each point's interpolated UV. Large faces get as many
    samples as their area deserves, so a 48-triangle source and a
    20k-triangle output are measured the same way."""
    points, faces = trimesh.sample.sample_surface(mesh, samples, seed=7)
    corners = mesh.triangles[faces]
    weights = trimesh.triangles.points_to_barycentric(corners, points)
    uv = np.einsum("ij,ijk->ik", weights, mesh.visual.uv[mesh.faces[faces]]) % 1.0
    image = np.asarray(mesh.visual.material.baseColorTexture.convert("RGB"), dtype=float)
    h, w = image.shape[:2]
    # trimesh flips V on load: v = 0 is the image's bottom row.
    pixels = image[((1 - uv[:, 1]) * (h - 1)).astype(int), (uv[:, 0] * (w - 1)).astype(int)]
    return pixels.mean(axis=0)


def textured_parts(path: Path) -> trimesh.Trimesh:
    scene = trimesh.load(path, force="scene", process=False)
    return trimesh.util.concatenate(list(scene.dump(concatenate=False)))


@pytest.mark.parametrize("name", ["truck-grey", "cannon-mobile"])
def test_the_bake_carries_the_source_colour_over(normalized: dict, name: str) -> None:
    """Same surface, same colour: wherever the bake read the wrong thing (a
    missed ray, a metal turned black, a smeared palette) the averages part."""
    if normalized["name"] != name:
        pytest.skip("checked once per fixture")
    source = trimesh.load(PROJECT_ROOT / "fixtures" / "source" / f"{name}.glb", force="scene")
    expected = np.mean(
        [surface_colour(g) * g.area for g in source.geometry.values()], axis=0
    ) / np.mean([g.area for g in source.geometry.values()])
    baked = surface_colour(trimesh.load(normalized["job"]["output_glb"], force="mesh", process=False))
    np.testing.assert_allclose(baked, expected, atol=12)  # out of 255


def test_leaf_cards_are_cut_out(normalized: dict) -> None:
    if normalized["name"] != "tree-park-pine-large":
        pytest.skip("only the tree has alpha cutouts")
    [material] = normalized["gltf"]["materials"]
    assert material["alphaMode"] == "MASK"
    alpha = np.asarray(normalized["base_color"])[..., 3]
    assert (alpha == 0).mean() > 0.1 and (alpha == 255).mean() > 0.1


def test_solid_assets_are_opaque(normalized: dict) -> None:
    if normalized["name"] == "tree-park-pine-large":
        pytest.skip("the tree has cutouts")
    [material] = normalized["gltf"]["materials"]
    assert material.get("alphaMode", "OPAQUE") == "OPAQUE"
    assert (np.asarray(normalized["base_color"])[..., 3] == 255).all()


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
