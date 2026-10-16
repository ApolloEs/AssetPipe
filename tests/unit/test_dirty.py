"""fixtures/dirty.py: every defect is really in the output, and output is deterministic.

Runs the real script on the smallest-output fixture (cannon-mobile) into a
temporary folder, so the committed fixtures/generated/ is never touched.
"""

from __future__ import annotations

import importlib.util
import json
import struct
from pathlib import Path
from types import ModuleType

import numpy as np
import pytest
import trimesh

from assetpipe.config import PROJECT_ROOT

ASSET = "cannon-mobile"


def load_dirty() -> ModuleType:
    # fixtures/ is not a package, so import the script by its path.
    spec = importlib.util.spec_from_file_location("dirty", PROJECT_ROOT / "fixtures" / "dirty.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


dirty = load_dirty()


def run_into(folder: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setattr(dirty, "GENERATED", folder)
    dirty.dirty(ASSET)
    return folder / f"{ASSET}.glb"


def gltf_json(path: Path) -> dict:
    data = path.read_bytes()
    length, _ = struct.unpack_from("<I4s", data, 12)
    return json.loads(data[20 : 20 + length])


@pytest.fixture(scope="module")
def output(tmp_path_factory: pytest.TempPathFactory) -> Path:
    with pytest.MonkeyPatch.context() as mp:
        return run_into(tmp_path_factory.mktemp("generated"), mp)


@pytest.fixture(scope="module")
def stored_parts(output: Path) -> list[trimesh.Trimesh]:
    """The geometry as stored, before node transforms (process=False keeps the defects)."""
    scene = trimesh.load(output, force="scene", process=False)
    return list(scene.geometry.values())


@pytest.fixture(scope="module")
def world_parts(output: Path) -> list[trimesh.Trimesh]:
    """The geometry as placed in the world, node transforms applied."""
    return trimesh.load(output, force="scene", process=False).dump(concatenate=False)


# --- the script's own building blocks ----------------------------------------------


@pytest.mark.parametrize("label", sorted(dirty.UP_AXIS_ROTATIONS))
def test_each_rotation_sends_up_where_its_label_says(label: str) -> None:
    axis = {"X": 0, "Y": 1, "Z": 2}[label[1]]
    expected = np.zeros(3)
    expected[axis] = 1.0 if label[0] == "+" else -1.0
    up = dirty.UP_AXIS_ROTATIONS[label][:3, :3] @ np.array([0.0, 1.0, 0.0])
    np.testing.assert_allclose(up, expected, atol=1e-9)


def test_seed_is_stable_and_differs_per_asset() -> None:
    assert dirty.seed_for("cannon-mobile") == dirty.seed_for("cannon-mobile")
    assert dirty.seed_for("cannon-mobile") != dirty.seed_for("ship-pirate-medium")


# --- the defects ---------------------------------------------------------------------


def test_far_too_many_triangles(stored_parts: list[trimesh.Trimesh]) -> None:
    assert sum(len(p.faces) for p in stored_parts) >= dirty.TARGET_TRIANGLES


def test_unit_box_scale_and_centred_origin(world_parts: list[trimesh.Trimesh]) -> None:
    low = np.min([p.bounds[0] for p in world_parts], axis=0)
    high = np.max([p.bounds[1] for p in world_parts], axis=0)
    assert (high - low).max() == pytest.approx(1.0, abs=1e-6)
    np.testing.assert_allclose((low + high) / 2, 0.0, atol=1e-6)


def test_scale_is_left_on_the_nodes(output: Path) -> None:
    nodes = [n for n in gltf_json(output)["nodes"] if "mesh" in n]
    assert nodes
    for node in nodes:
        matrix = np.array(node["matrix"]).reshape(4, 4).T  # glTF stores column-major
        np.testing.assert_allclose(np.diag(matrix)[:3], dirty.NODE_SCALE)


def test_loose_parts_are_kept_separate(stored_parts: list[trimesh.Trimesh]) -> None:
    source = trimesh.load(PROJECT_ROOT / "fixtures" / "source" / f"{ASSET}.glb", force="scene")
    assert len(stored_parts) == len(source.dump(concatenate=False)) > 1


def test_geometry_damage_survives_export(stored_parts: list[trimesh.Trimesh]) -> None:
    for part in stored_parts:
        faces = part.faces
        repeated_corner = (
            (faces[:, 0] == faces[:, 1]) | (faces[:, 1] == faces[:, 2]) | (faces[:, 0] == faces[:, 2])
        )
        assert repeated_corner.any(), "no degenerate faces"
        assert len(np.unique(np.sort(faces, axis=1), axis=0)) < len(faces), "no stacked duplicates"
        assert not part.is_watertight, "no holes"


def test_textures_are_embedded_and_uvs_kept(
    output: Path, stored_parts: list[trimesh.Trimesh]
) -> None:
    images = gltf_json(output).get("images", [])
    assert images and all("uri" not in image for image in images)
    assert all(getattr(p.visual, "uv", None) is not None for p in stored_parts)


def test_sidecar_records_where_up_was_rotated_to(output: Path) -> None:
    sidecar = json.loads(output.with_suffix(".json").read_text(encoding="utf-8"))
    assert sidecar == {"up_axis": dirty.up_axis_for(ASSET)}
    assert sidecar["up_axis"] in dirty.UP_AXIS_ROTATIONS


# --- determinism ----------------------------------------------------------------------


def test_two_runs_are_byte_identical(
    output: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    again = run_into(tmp_path / "again", monkeypatch)
    assert again.read_bytes() == output.read_bytes()
