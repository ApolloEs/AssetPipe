"""blender/normalize.py on the defects real generator meshes have and the fixtures lack.

Found in the TRELLIS.2 spike (decision 0002): thin parts modelled as two
back-to-back surfaces, surfaces touching along a single edge, and the folds
and island explosion of a big decimation. Each test builds a small mesh with
exactly one of them, runs the real Blender, and judges the output with the
real contract.
"""

from __future__ import annotations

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
from assetpipe.contract import Expectation, check_mesh
from assetpipe.contract.asset import load_asset
from assetpipe.contract.profile import Profile

pytestmark = pytest.mark.blender

BLENDER = os.environ.get("BLENDER_BIN", "")
if not BLENDER or not Path(BLENDER).is_file():
    pytest.skip("BLENDER_BIN is not set to a Blender executable", allow_module_level=True)

SCRIPT = PROJECT_ROOT / "blender" / "normalize.py"
SIZE = 1.0
PROFILE = Profile(
    name="prop", description="test prop", up_axis="+Y", forward_axis="+Z", origin="base_center",
    max_triangles=20000, max_texture_size=2048, max_file_bytes=8388608, texture_size=512,
)


def textured(vertices: np.ndarray, faces: np.ndarray) -> trimesh.Trimesh:
    """Plain grey PBR material; normalize bakes it onto its own fresh UVs."""
    uv = np.zeros((len(vertices), 2))
    return trimesh.Trimesh(
        vertices=vertices, faces=faces, process=False,
        visual=TextureVisuals(uv=uv, material=PBRMaterial(baseColorFactor=[150, 150, 150, 255])),
    )


def normalize(mesh: trimesh.Trimesh, tmp_path: Path, max_triangles: int = 20000) -> tuple[dict, list]:
    raw = tmp_path / "raw.glb"
    raw.write_bytes(mesh.export(file_type="glb"))
    profile = {**PROFILE.to_json(), "max_triangles": max_triangles}
    job = {
        "input": str(raw), "output_glb": str(tmp_path / "out.glb"),
        "output_fbx": str(tmp_path / "out.fbx"), "result": str(tmp_path / "result.json"),
        "declared_size_meters": SIZE, "up_axis": "+Y", "profile": profile,
    }
    (tmp_path / "job.json").write_text(json.dumps(job), encoding="utf-8")
    run = subprocess.run(
        [BLENDER, "--background", "--factory-startup", "--python-exit-code", "1",
         "--python", str(SCRIPT), "--", str(tmp_path / "job.json")],
        capture_output=True, text=True, timeout=300,
    )
    assert run.returncode == 0, run.stdout[-2000:] + run.stderr[-2000:]
    result = json.loads((tmp_path / "result.json").read_text(encoding="utf-8"))
    asset = load_asset(tmp_path / "out.glb")
    contract_profile = Profile(**{**PROFILE.__dict__, "max_triangles": max_triangles})
    return result, check_mesh(asset, contract_profile, Expectation(SIZE, "+Y"))


def clauses(results: list) -> dict:
    return {r.clause: r for r in results}


def test_a_back_to_back_sheet_becomes_a_thin_solid(tmp_path: Path) -> None:
    """A box with a fin on its top edge, the fin modelled as two coincident
    surfaces facing opposite ways: TRELLIS.2's paper, canvas and leaves."""
    box = trimesh.creation.box(extents=[1.0, 0.5, 0.5])
    top_edge = [[-0.5, 0.25, 0.0], [0.5, 0.25, 0.0]]
    fin = np.array(top_edge + [[0.5, 0.6, 0.0], [-0.5, 0.6, 0.0]])
    # Each side has its own copies of the corners, as in TRELLIS.2's files:
    # Blender's import would drop a face repeating another's exact vertices.
    vertices = np.vstack([box.vertices, fin, fin])
    a, b, c, d = range(len(box.vertices), len(box.vertices) + 4)
    e, f, g, h = range(len(box.vertices) + 4, len(box.vertices) + 8)
    front = [[a, b, c], [a, c, d]]
    back = [[e, g, f], [e, h, g]]  # the same triangles, wound the other way
    result, results = normalize(textured(vertices, np.vstack([box.faces, front, back])), tmp_path)

    assert result["sheet_pairs_found"] == 2 and result["sheet_faces_thickened"] > 0
    checked = clauses(results)
    for clause in ("C1", "C3", "C4"):
        assert checked[clause].passed, f"{clause}: {checked[clause].detail}"


def test_surfaces_touching_along_one_edge_are_split_apart(tmp_path: Path) -> None:
    """Two boxes sharing one edge: four faces on it once welded."""
    first = trimesh.creation.box(extents=[0.5, 0.5, 0.5])
    second = first.copy()
    second.apply_translation([0.5, 0.5, 0.0])  # touches the first along one edge only
    mesh = trimesh.util.concatenate([first, second])
    result, results = normalize(textured(mesh.vertices, mesh.faces), tmp_path)

    assert result["crowded_edges_split"] >= 1
    checked = clauses(results)
    for clause in ("C1", "C3", "C4"):
        assert checked[clause].passed, f"{clause}: {checked[clause].detail}"


def test_a_big_decimation_keeps_tangents_and_uvs_sound(tmp_path: Path) -> None:
    """A noisy dense sphere cut 25 times: the folds and the island explosion
    that a real generator's mesh goes through in normalize."""
    sphere = trimesh.creation.icosphere(subdivisions=5)  # 20,480 faces
    rng = np.random.default_rng(7)
    noisy = sphere.vertices * (1 + rng.normal(0, 0.02, (len(sphere.vertices), 1)))
    result, results = normalize(textured(noisy, sphere.faces), tmp_path, max_triangles=800)

    asset = load_asset(tmp_path / "out.glb")
    assert len(asset.faces) <= 800
    assert asset.tangents is not None
    lengths = np.linalg.norm(asset.tangents[:, :3], axis=1)
    assert np.all(np.abs(lengths - 1) < 1e-3), f"{int((lengths < 0.5).sum())} tangents are not unit length"
    checked = clauses(results)
    for clause in ("C1", "C4", "E1", "E2", "E4", "E5"):
        assert checked[clause].passed, f"{clause}: {checked[clause].detail}"
