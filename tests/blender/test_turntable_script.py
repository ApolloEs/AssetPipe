"""blender/turntable.py, run in the real Blender. Needs BLENDER_BIN, no database.

The test mesh is an L shape, not a box: a box looks the same from opposite
sides, so "the frames differ" would prove less about the camera turning.
"""

from __future__ import annotations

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

pytestmark = pytest.mark.blender

BLENDER = os.environ.get("BLENDER_BIN", "")
if not BLENDER or not Path(BLENDER).is_file():
    pytest.skip("BLENDER_BIN is not set to a Blender executable", allow_module_level=True)

FRAMES, SIZE = 8, 64  # small and few samples: this tests the mechanics, not the look


RED = (200, 30, 30)


def l_shape() -> trimesh.Trimesh:
    """Textured plain red: the turntable must show the asset's own material."""
    base = trimesh.creation.box(extents=(1.0, 0.3, 0.3))
    post = trimesh.creation.box(extents=(0.3, 0.8, 0.3))
    post.apply_translation([0.35, 0.55, 0])
    shape = trimesh.util.concatenate([base, post])
    shape.apply_translation([0, 0.15, 0])
    shape.visual = TextureVisuals(
        uv=np.full((len(shape.vertices), 2), 0.5),
        material=PBRMaterial(baseColorTexture=Image.new("RGB", (8, 8), RED), metallicFactor=0.0),
    )
    return shape


def render(tmp_path: Path, glb: Path, **extra) -> subprocess.CompletedProcess:
    job = tmp_path / "turntable.json"
    job.write_text(json.dumps({
        "input": str(glb), "frames_dir": str(tmp_path / "frames"),
        "frames": FRAMES, "size": SIZE, "samples": 4, **extra,
    }), encoding="utf-8")
    return subprocess.run(
        [BLENDER, "--background", "--factory-startup", "--python-exit-code", "1",
         "--python", str(PROJECT_ROOT / "blender" / "turntable.py"), "--", str(job)],
        capture_output=True, text=True, timeout=300,
    )


@pytest.fixture(scope="module")
def frames(tmp_path_factory) -> list[Image.Image]:
    tmp_path = tmp_path_factory.mktemp("turntable")
    glb = tmp_path / "asset.glb"
    glb.write_bytes(trimesh.Scene(l_shape()).export(file_type="glb"))
    completed = render(tmp_path, glb)
    assert completed.returncode == 0, completed.stdout[-3000:] + completed.stderr[-3000:]
    return [Image.open(tmp_path / "frames" / f"frame_{i}.png").convert("RGBA") for i in range(FRAMES)]


def test_every_frame_is_rendered_at_size(frames: list[Image.Image]) -> None:
    assert len(frames) == FRAMES
    assert all(frame.size == (SIZE, SIZE) for frame in frames)


def test_background_is_transparent_and_the_asset_is_visible(frames: list[Image.Image]) -> None:
    for frame in frames:
        assert frame.getpixel((0, 0))[3] == 0  # a corner: nothing there
        # The asset covers a real share of the frame. Not one fixed pixel: an
        # L shape is hollow at its centre from some angles.
        opaque = sum(1 for alpha in frame.getchannel("A").getdata() if alpha == 255)
        assert opaque > 0.05 * SIZE * SIZE


def test_the_asset_is_shown_in_its_own_material(frames: list[Image.Image]) -> None:
    """Not clay: the lit surface is clearly red wherever the asset is."""
    pixels = np.asarray(frames[0], dtype=float)
    lit = pixels[pixels[..., 3] == 255][:, :3]
    red, green, blue = lit.mean(axis=0)
    assert red > green + 40 and red > blue + 40


def test_the_camera_really_turns(frames: list[Image.Image]) -> None:
    views = {frame.tobytes() for frame in frames}
    assert len(views) == FRAMES  # eight different views, not one view eight times


def test_a_broken_input_exits_non_zero(tmp_path: Path) -> None:
    bad = tmp_path / "asset.glb"
    bad.write_text("not a mesh")
    assert render(tmp_path, bad).returncode != 0
    assert not (tmp_path / "frames" / "frame_0.png").exists()


def silhouette(frame: Path) -> tuple[int, int]:
    """Width and height of what is drawn in a frame."""
    left, top, right, bottom = Image.open(frame).getchannel("A").getbbox()
    return right - left, bottom - top


@pytest.mark.parametrize(("up_axis", "upright"), [(None, False), ("+X", True)])
def test_a_lying_mesh_stands_up_when_its_up_axis_is_given(tmp_path: Path, up_axis, upright) -> None:
    """The raw mesh's preview: a post lying along glTF +X, whose real up is +X."""
    glb = tmp_path / "post.glb"
    glb.write_bytes(trimesh.Scene(trimesh.creation.box(extents=(1.0, 0.2, 0.2))).export(file_type="glb"))
    extra = {"frames": 1} | ({"up_axis": up_axis} if up_axis else {})
    completed = render(tmp_path, glb, **extra)
    assert completed.returncode == 0, completed.stdout[-3000:] + completed.stderr[-3000:]
    width, height = silhouette(tmp_path / "frames" / "frame_0.png")
    assert (height > width) is upright
