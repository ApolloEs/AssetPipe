"""The front and the grip (decision 0014), in the real Blender. Needs BLENDER_BIN, no database.

The front: the asset gate offers the preview's four views and normalize turns
the chosen side to face forward. Both scripts must agree on which side each
view shows, so this renders the preview of a box with a red block on its +X
side, finds the view that shows the block, normalizes with that view as the
front, and checks the block now faces +Z.

The grip: a sword normalized under a grip origin lands with its origin on the
handle, as the contract's A1 judges it.
"""

from __future__ import annotations

import dataclasses
import json
import os
import subprocess
from pathlib import Path

import numpy as np
import pytest
import trimesh
from PIL import Image
from trimesh.visual import TextureVisuals
from trimesh.visual.material import PBRMaterial

from assetpipe.config import PROJECT_ROOT
from assetpipe.contract import Expectation, check_mesh
from assetpipe.contract.asset import load_asset
from assetpipe.contract.profile import FRONTS, load_profile

pytestmark = pytest.mark.blender

BLENDER = os.environ.get("BLENDER_BIN", "")
if not BLENDER or not Path(BLENDER).is_file():
    pytest.skip("BLENDER_BIN is not set to a Blender executable", allow_module_level=True)

GREY, RED = (150, 150, 150), (220, 20, 20)


def two_colour_texture() -> Image.Image:
    """Left half grey, right half red: a part's UVs pick its colour."""
    image = Image.new("RGB", (16, 16), GREY)
    image.paste(RED, (8, 0, 16, 16))
    return image


def coloured(mesh: trimesh.Trimesh, u: float) -> trimesh.Trimesh:
    mesh.visual = TextureVisuals(uv=np.tile([u, 0.5], (len(mesh.vertices), 1)))
    return mesh


def textured(parts: list[trimesh.Trimesh]) -> trimesh.Trimesh:
    mesh = trimesh.util.concatenate(parts)
    mesh.visual = TextureVisuals(
        uv=mesh.visual.uv, material=PBRMaterial(baseColorTexture=two_colour_texture(), metallicFactor=0.0)
    )
    return mesh


def marked_box() -> trimesh.Trimesh:
    """A grey box standing on y = 0 with a red block on its +X side."""
    body = coloured(trimesh.creation.box(extents=(0.6, 0.6, 0.6)), 0.25)
    block = coloured(trimesh.creation.box(extents=(0.3, 0.3, 0.3)), 0.75)
    block.apply_translation([0.45, 0, 0])
    mesh = textured([body, block])
    mesh.apply_translation([0, 0.3, 0])
    return mesh


def run(script: str, job: dict, work: Path) -> None:
    path = work / f"{script}.json"
    path.write_text(json.dumps(job), encoding="utf-8")
    completed = subprocess.run(
        [BLENDER, "--background", "--factory-startup", "--python-exit-code", "1",
         "--python", str(PROJECT_ROOT / "blender" / f"{script}.py"), "--", str(path)],
        capture_output=True, text=True, timeout=300,
    )
    assert completed.returncode == 0, completed.stdout[-3000:] + completed.stderr[-3000:]


def normalize(raw: Path, work: Path, profile: dict, front: str | None, size: float) -> Path:
    job = {
        "input": str(raw), "output_glb": str(work / "normalized.glb"), "output_fbx": str(work / "normalized.fbx"),
        "output_lods": [], "result": str(work / "result.json"), "declared_size_meters": size,
        "up_axis": "+Y", "front": front, "profile": profile,
    }
    run("normalize", job, work)
    return work / "normalized.glb"


def red_pixels(frame: Path) -> int:
    pixels = np.asarray(Image.open(frame).convert("RGBA")).astype(int)
    red = (pixels[..., 0] > 120) & (pixels[..., 1] < 80) & (pixels[..., 2] < 80) & (pixels[..., 3] > 0)
    return int(red.sum())


def block_side(glb: Path) -> tuple[int, int]:
    """Which way the block points, as (x, z) signs in glTF axes.

    The block stretches the bounding box on its side further than it pulls the
    surface's centre, so it lies where the box's centre is from the surface's.
    """
    mesh = trimesh.load(glb, force="mesh", process=False)
    centre = (mesh.triangles_center * mesh.area_faces[:, None]).sum(axis=0) / mesh.area
    towards = mesh.bounds.mean(axis=0) - centre
    x, z = np.round(towards[[0, 2]], 3)
    return int(np.sign(x)), int(np.sign(z))


@pytest.fixture(scope="module")
def raw_box(tmp_path_factory) -> Path:
    path = tmp_path_factory.mktemp("box") / "raw.glb"
    path.write_bytes(trimesh.Scene(marked_box()).export(file_type="glb"))
    return path


def box_profile() -> dict:
    # One level and a small bake: this tests placement, not the look
    return {**load_profile("prop", PROJECT_ROOT / "profiles").to_json(), "lods": [1.0], "texture_size": 256}


def test_the_preview_view_showing_the_block_turns_it_to_face_forward(raw_box: Path, tmp_path: Path) -> None:
    # The preview, exactly as the preview stage asks for it: four views, the generator's up
    frames = tmp_path / "frames"
    run("turntable", {"input": str(raw_box), "frames_dir": str(frames), "frames": len(FRONTS),
                      "size": 64, "samples": 4, "up_axis": "+Y"}, tmp_path)
    reds = {view: red_pixels(frames / f"frame_{i}.png") for i, view in enumerate(FRONTS)}
    shows_block = max(reds, key=reds.get)
    assert shows_block == "right", reds  # the block is on +X: the second view, a quarter turn on
    assert reds["left"] == 0 or reds["left"] < reds["right"] / 10, reds

    work = tmp_path / "normalized"
    work.mkdir()
    # The block now faces +Z, the profile's forward
    assert block_side(normalize(raw_box, work, box_profile(), shows_block, 1.2)) == (0, 1)


@pytest.mark.parametrize(("front", "side"), [(None, (1, 0)), ("front", (1, 0)), ("back", (-1, 0)), ("left", (0, -1))])
def test_each_front_is_its_quarter_turn(raw_box: Path, tmp_path: Path, front: str | None, side) -> None:
    """Where the block (on +X as generated) ends up, as (x, z) signs, for each choice."""
    assert block_side(normalize(raw_box, tmp_path, box_profile(), front, 1.2)) == side


def sword() -> trimesh.Trimesh:
    """Pommel 0-0.05, handle 0.05-0.25, crossguard 0.25-0.29, blade 0.29-1.0, on y = 0."""
    def upright_cylinder(radius: float, height: float) -> trimesh.Trimesh:
        mesh = trimesh.creation.cylinder(radius=radius, height=height, sections=12)
        mesh.apply_transform(trimesh.transformations.rotation_matrix(-np.pi / 2, [1, 0, 0]))
        return mesh

    parts = []
    for mesh, bottom in ((trimesh.creation.icosphere(subdivisions=2, radius=0.025), 0.0),
                         (upright_cylinder(0.015, 0.20), 0.05),
                         (trimesh.creation.box([0.20, 0.04, 0.04]), 0.25),
                         (trimesh.creation.box([0.06, 0.71, 0.01]), 0.29)):
        mesh.apply_translation([0, bottom - mesh.bounds[0][1], 0])
        parts.append(coloured(mesh, 0.25))
    return textured(parts)


def test_a_sword_is_placed_on_its_grip(tmp_path: Path) -> None:
    raw = tmp_path / "sword.glb"
    raw.write_bytes(trimesh.Scene(sword()).export(file_type="glb"))
    profile = load_profile("handheld", PROJECT_ROOT / "profiles")
    glb = normalize(raw, tmp_path, {**profile.to_json(), "lods": [1.0]}, "front", 1.0)

    result = json.loads((tmp_path / "result.json").read_text(encoding="utf-8"))
    assert result["grip"]["found"], result["grip"]
    asset = load_asset(glb)
    low, high = asset.bounds
    # The origin sits on the handle: 5-25% of the way up a 1 m sword
    assert 0.05 <= -low[1] <= 0.25, (low, high)

    expect = Expectation(declared_size_meters=1.0, raw_up_axis="+Y", raw_front="front")
    results = {r.clause: r for r in check_mesh(asset, dataclasses.replace(profile, lods=(1.0,)), expect)}
    assert results["A1"].passed, results["A1"].detail
    assert results["A1g"].passed, results["A1g"].detail
    assert results["A3"].passed
