"""A kit put together: K4 and K5, the layout, and kit.json. No database, no Blender."""

from __future__ import annotations

import dataclasses

import pytest

from assetpipe.contract import CONTRACT_VERSION
from assetpipe.contract.clauses.kit import (
    DENSITY_SPREAD,
    k4_texel_density,
    k5_all_shipped,
    texel_density,
)
from assetpipe.contract.report import HARD, WARNING
from assetpipe.kits.assembly import (
    KIT_FORMAT,
    ShippedPart,
    checks_json,
    kit_checks,
    kit_json,
    layout_for,
)

HULL = ShippedPart(
    part_id="p1", key="hull", name="Hull", profile="vehicle", size_m=2.0, count=1,
    pivot={"x": "mid", "y": "min", "z": "mid"}, box_m=None, placements=[{"x": 0, "y": 0, "z": 0, "turn": 0}],
    glb="tasks/a/asset.glb", fbx="tasks/a/asset.fbx", thumbnail="tasks/a/turntable.png",
    lods=[{"level": 1, "glb_path": "tasks/a/asset_lod1.glb"}], triangles=9000, output_licence="MIT",
)
THRUSTER = dataclasses.replace(
    HULL, part_id="p2", key="thruster", name="Thruster", profile="prop", size_m=0.5, count=2,
    placements=[{"x": 1, "y": 0, "z": -1, "turn": 0}, {"x": -1, "y": 0, "z": -1, "turn": 180}],
    glb="tasks/b/asset.glb", fbx=None, thumbnail=None, lods=None, triangles=800, output_licence="Apache-2.0",
)
PLAN = {"style": "white panels", "grid_m": None,
        "parts": [{"key": "hull", "name": "Hull"}, {"key": "thruster", "name": "Thruster"},
                  {"key": "canopy", "name": "Canopy"}]}


# --- K4 ---------------------------------------------------------------------------


def test_texel_density_is_pixels_per_metre_of_the_longest_side() -> None:
    assert texel_density(1024, 2.0) == 512
    assert texel_density(1024, 0.0) == 0.0


def test_k4_passes_when_every_part_is_near_the_median() -> None:
    result = k4_texel_density({"hull": 512.0, "thruster": 600.0, "canopy": 400.0})
    assert result.passed and result.severity == WARNING
    assert result.detail["median_px_per_m"] == 512.0


def test_k4_names_a_part_more_than_the_spread_off_either_way() -> None:
    result = k4_texel_density({"hull": 512.0, "thruster": 512.0 * (DENSITY_SPREAD + 0.1), "bolt": 300.0})
    assert not result.passed
    assert result.detail["off"] == ["bolt", "thruster"]


def test_k4_names_a_part_with_no_texture() -> None:
    result = k4_texel_density({"hull": 512.0, "thruster": 0.0})
    assert result.detail["off"] == ["thruster"]


# --- K5 ---------------------------------------------------------------------------


def test_k5_is_hard_and_names_what_is_missing_in_plan_order() -> None:
    result = k5_all_shipped(["hull", "canopy", "thruster"], {"hull"})
    assert (result.passed, result.severity) == (False, HARD)
    assert result.detail["missing"] == ["canopy", "thruster"]
    assert k5_all_shipped(["hull"], {"hull"}).passed


def test_kit_checks_reads_blenders_measurements() -> None:
    measured = {"hull": {"size_m": [2.0, 1.0, 1.5], "texture_px": 1024},
                "thruster": {"size_m": [0.3, 0.5, 0.3], "texture_px": 256}}
    k4, k5 = kit_checks(["hull", "thruster", "canopy"], measured)
    assert k4.detail["px_per_m"] == {"hull": 512.0, "thruster": 512.0} and k4.passed
    assert k5.detail["missing"] == ["canopy"]


# --- layout -----------------------------------------------------------------------


def test_placed_only_when_the_plan_places_every_part() -> None:
    assert layout_for([HULL, THRUSTER]) == "placed"
    assert layout_for([HULL, dataclasses.replace(THRUSTER, placements=[])]) == "line"
    assert layout_for([]) == "line"


# --- kit.json ---------------------------------------------------------------------


@pytest.fixture
def manifest() -> dict:
    measured = {"hull": {"size_m": [2.0, 1.0, 1.5], "texture_px": 1024, "uses": 1},
                "thruster": {"size_m": [0.3, 0.5, 0.3], "texture_px": 256, "uses": 2}}
    checks = kit_checks([p["key"] for p in PLAN["parts"]], measured)
    return kit_json(job_id="j", prompt="a small ship", plan=PLAN, parts=[HULL, THRUSTER], layout="placed",
                    measured=measured, files={"kit_glb": "tasks/k/kit.glb"}, checks=checks,
                    source_licence="CC-BY-4.0")


def test_kit_json_lists_each_part_with_its_files_and_plan(manifest: dict) -> None:
    assert manifest["format"] == KIT_FORMAT and manifest["contract_version"] == CONTRACT_VERSION
    hull, thruster = manifest["parts"]
    assert hull["files"] == {"glb": "tasks/a/asset.glb", "fbx": "tasks/a/asset.fbx",
                             "turntable": "tasks/a/turntable.png", "lods": ["tasks/a/asset_lod1.glb"]}
    assert thruster["count"] == 2 and len(thruster["placements"]) == 2
    assert thruster["files"]["lods"] == [] and thruster["measured_size_m"] == [0.3, 0.5, 0.3]


def test_kit_json_names_the_missing_parts_and_every_licence(manifest: dict) -> None:
    assert manifest["missing"] == ["canopy"]
    assert manifest["licences"] == ["Apache-2.0", "CC-BY-4.0", "MIT"]
    assert [c["clause"] for c in manifest["checks"]] == ["K4", "K5"]


def test_checks_json_keeps_what_the_gate_shows() -> None:
    (row,) = checks_json([k5_all_shipped(["a"], set())])
    assert row == {"clause": "K5", "title": "every planned part shipped", "severity": HARD, "passed": False,
                   "detail": {"planned": ["a"], "missing": ["a"]}}
