"""A kit part in the real Blender: a grid part fitted to its box, and the plan's pivot.
Needs BLENDER_BIN, no database.

A wall drawn a little turned, with a stray sliver on top, must come out
squared to the axes, sliver-free, exactly its box (K1), barely stretched (K2),
with its origin where the plan said (K3). A wall lying the other way is given
a quarter turn first. A part with no box keeps its proportions.
"""

from __future__ import annotations

import dataclasses
import json
from pathlib import Path

import numpy as np
import trimesh

from assetpipe.config import PROJECT_ROOT
from assetpipe.contract import Expectation, check_mesh
from assetpipe.contract.asset import load_asset
from assetpipe.contract.profile import load_profile
from tests.blender.test_normalize_front_and_grip import coloured, run, textured

ARCHITECTURE = load_profile("architecture", PROJECT_ROOT / "profiles")
BOX = [3.0, 2.0, 0.25]  # width, height, depth: 2.5 times the raw wall below


def raw_wall(extents=(1.2, 0.8, 0.1), turn_degrees: float = 0.0, sliver: bool = False) -> trimesh.Trimesh:
    parts = [coloured(trimesh.creation.box(extents=extents), 0.25)]
    if sliver:  # a thin loose strand standing on top: it would stretch the box
        strand = coloured(trimesh.creation.box(extents=(0.01, 0.3, 0.01)), 0.75)
        strand.apply_translation([0.0, extents[1] / 2 + 0.15, 0.0])
        parts.append(strand)
    mesh = textured(parts)
    mesh.apply_translation([0, extents[1] / 2, 0])
    mesh.apply_transform(trimesh.transformations.rotation_matrix(np.radians(turn_degrees), [0, 1, 0]))
    return mesh


def normalize_part(mesh: trimesh.Trimesh, work: Path, kit: dict, size: float) -> tuple[Path, dict]:
    raw = work / "raw.glb"
    raw.write_bytes(trimesh.Scene(mesh).export(file_type="glb"))
    profile = {**ARCHITECTURE.to_json(), "lods": [1.0], "texture_size": 256}
    job = {
        "input": str(raw), "output_glb": str(work / "normalized.glb"), "output_fbx": str(work / "normalized.fbx"),
        "output_lods": [], "result": str(work / "result.json"), "declared_size_meters": size,
        "up_axis": "+Y", "front": "front", "profile": profile, "kit": kit,
    }
    run("normalize", job, work)
    return work / "normalized.glb", json.loads((work / "result.json").read_text(encoding="utf-8"))


def k_results(glb: Path, pivot: tuple, box, stretch, size: float) -> dict:
    expect = Expectation(declared_size_meters=size, raw_up_axis="+Y", raw_front="front", mode="kit",
                         pivot=pivot, box=None if box is None else tuple(box), stretch=stretch)
    profile = dataclasses.replace(ARCHITECTURE, lods=(1.0,))
    return {r.clause: r for r in check_mesh(load_asset(glb), profile, expect)}


def test_a_turned_wall_with_a_sliver_fills_its_box(tmp_path: Path) -> None:
    kit = {"pivot": {"x": "min", "y": "min", "z": "min"}, "box_m": BOX, "square_up_degrees": 5}
    glb, result = normalize_part(raw_wall(turn_degrees=3.0, sliver=True), tmp_path, kit, 3.0)
    fit = result["fit"]
    assert fit["squared_up"] and abs(abs(fit["yaw_found_degrees"]) - 3.0) <= 0.5, fit
    assert fit["box_slivers_removed"] > 0, fit
    assert not fit["quarter_turned"]
    assert fit["stretch_worst"] < 0.02, fit

    results = k_results(glb, ("min", "min", "min"), BOX, fit["stretch_worst"], 3.0)
    for clause in ("K1", "K2", "K3", "B1"):
        assert results[clause].passed, (clause, results[clause].detail)
    low, high = load_asset(glb).bounds
    np.testing.assert_allclose(low, [0, 0, 0], atol=0.01)  # the back left of its base, at the origin
    np.testing.assert_allclose(high, BOX, rtol=0.02)


def test_a_wall_lying_the_other_way_is_turned_a_quarter_first(tmp_path: Path) -> None:
    kit = {"pivot": {"x": "mid", "y": "min", "z": "mid"}, "box_m": BOX, "square_up_degrees": 5}
    glb, result = normalize_part(raw_wall(extents=(0.1, 0.8, 1.2)), tmp_path, kit, 3.0)
    assert result["fit"]["quarter_turned"], result["fit"]
    assert result["fit"]["stretch_worst"] < 0.02
    assert k_results(glb, ("mid", "min", "mid"), BOX, result["fit"]["stretch_worst"], 3.0)["K1"].passed


def test_a_wall_turned_too_far_is_left_and_k2_shows_the_cost(tmp_path: Path) -> None:
    kit = {"pivot": {"x": "mid", "y": "min", "z": "mid"}, "box_m": BOX, "square_up_degrees": 5}
    glb, result = normalize_part(raw_wall(turn_degrees=20.0), tmp_path, kit, 3.0)
    assert not result["fit"]["squared_up"]
    k2 = k_results(glb, ("mid", "min", "mid"), BOX, result["fit"]["stretch_worst"], 3.0)["K2"]
    assert not k2.passed, k2.detail


def test_a_part_without_a_box_keeps_its_shape_and_takes_its_pivot(tmp_path: Path) -> None:
    kit = {"pivot": {"x": "mid", "y": "mid", "z": "max"}, "box_m": None, "square_up_degrees": 5}
    glb, result = normalize_part(raw_wall(), tmp_path, kit, 1.5)
    assert "fit" not in result
    results = k_results(glb, ("mid", "mid", "max"), None, None, 1.5)
    assert results["K3"].passed, results["K3"].detail
    assert "K1" not in results
    extent = load_asset(glb).extent
    np.testing.assert_allclose(extent / extent.max(), np.array([1.2, 0.8, 0.1]) / 1.2, atol=0.01)
