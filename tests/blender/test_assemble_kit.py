"""blender/assemble.py in the real Blender: a kit's parts in one kit.glb. Needs BLENDER_BIN, no database.

Placed: each part where its placements say, a part used twice stored once
(one mesh, two nodes). Lined up: side by side on the floor, never overlapping.
Either way Blender reports each part's size and texture for K4.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import pytest
import trimesh
from PIL import Image
from trimesh.visual import TextureVisuals
from trimesh.visual.material import PBRMaterial

from assetpipe.contract.asset import load_asset, read_gltf_json
from tests.blender.test_normalize_front_and_grip import run

pytestmark = pytest.mark.blender

BLENDER = os.environ.get("BLENDER_BIN", "")
if not BLENDER or not Path(BLENDER).is_file():
    pytest.skip("BLENDER_BIN is not set to a Blender executable", allow_module_level=True)


def part_glb(path: Path, extents: tuple[float, float, float], texture: int, colour: tuple[int, int, int]) -> str:
    """A textured box with its origin at the middle of its base (pivot mid, min, mid)."""
    box = trimesh.creation.box(extents=extents)
    box.apply_translation([0, extents[1] / 2, 0])
    box.visual = TextureVisuals(
        uv=np.full((len(box.vertices), 2), 0.5),
        material=PBRMaterial(baseColorTexture=Image.new("RGB", (texture, texture), colour), metallicFactor=0.0),
    )
    path.write_bytes(trimesh.Scene(box).export(file_type="glb"))
    return str(path)


@pytest.fixture
def parts(tmp_path: Path) -> dict[str, str]:
    return {
        "hull": part_glb(tmp_path / "hull.glb", (2.0, 1.0, 1.5), 64, (220, 220, 220)),
        "thruster": part_glb(tmp_path / "thruster.glb", (0.3, 0.5, 0.3), 32, (230, 120, 20)),
    }


def assemble(tmp_path: Path, layout: str, parts: list[dict]) -> tuple[Path, dict]:
    job = {"parts": parts, "layout": layout, "output": str(tmp_path / "kit.glb"),
           "result": str(tmp_path / "assembly.json")}
    run("assemble", job, tmp_path)
    return tmp_path / "kit.glb", json.loads((tmp_path / "assembly.json").read_text(encoding="utf-8"))


def test_placed_parts_go_where_the_plan_says_and_a_repeated_part_is_stored_once(tmp_path: Path, parts) -> None:
    kit, result = assemble(tmp_path, "placed", [
        {"key": "hull", "glb": parts["hull"], "placements": [{"x": 0, "y": 0, "z": 0, "turn": 0}]},
        {"key": "thruster", "glb": parts["thruster"],
         "placements": [{"x": 1.2, "y": 0.25, "z": -1.0, "turn": 0}, {"x": -1.2, "y": 0.25, "z": -1.0, "turn": 90}]},
    ])
    gltf = read_gltf_json(kit)
    assert len(gltf["meshes"]) == 2, "each part's mesh once"
    assert sum("mesh" in node for node in gltf["nodes"]) == 3, "the thruster placed twice"

    low, high = load_asset(kit).bounds  # glTF axes, Y up
    np.testing.assert_allclose(low, [-1.35, 0.0, -1.15], atol=0.01)
    np.testing.assert_allclose(high, [1.35, 1.0, 0.75], atol=0.01)

    assert result["layout"] == "placed"
    assert result["parts"]["thruster"] == {"size_m": pytest.approx([0.3, 0.5, 0.3], abs=1e-4),
                                           "texture_px": 32, "uses": 2}
    assert result["parts"]["hull"]["texture_px"] == 64


def test_lined_up_parts_stand_side_by_side_on_the_floor(tmp_path: Path, parts) -> None:
    kit, result = assemble(tmp_path, "line", [
        {"key": "hull", "glb": parts["hull"], "placements": []},
        {"key": "thruster", "glb": parts["thruster"], "placements": []},
    ])
    hull, thruster = result["parts"]["hull"], result["parts"]["thruster"]
    assert hull["at_m"][0] == pytest.approx(1.0) and hull["uses"] == thruster["uses"] == 1
    gap = thruster["at_m"][0] - 0.15 - 2.0  # the thruster's left side, past the hull's right
    assert gap == pytest.approx(0.4, abs=1e-4)  # a fifth of the largest part

    low, high = load_asset(kit).bounds
    assert low[1] == pytest.approx(0.0, abs=1e-4)  # on the floor
    assert low[0] == pytest.approx(0.0, abs=1e-4) and high[0] == pytest.approx(2.0 + 0.4 + 0.3, abs=1e-3)
    assert -low[2] == pytest.approx(high[2], abs=1e-4)  # centred front to back
