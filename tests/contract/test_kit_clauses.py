"""Group K, a kit part's clauses: golden meshes that pass, and one bad mesh per clause."""

from __future__ import annotations

import dataclasses
from pathlib import Path

import numpy as np
import pytest

from assetpipe.contract import Expectation
from assetpipe.contract.clauses.kit import pivot_anchor
from assetpipe.contract.report import HARD, WARNING
from tests.contract.test_clauses import EXPECT, resting_box, results_for, unwrapped

WALL = (3.0, 2.0, 0.25)  # width (x), height (y), depth (z)
FLOOR_PIVOT = ("mid", "min", "mid")


def kit(pivot=FLOOR_PIVOT, box=None, stretch=None, size=3.0) -> Expectation:
    return dataclasses.replace(EXPECT, declared_size_meters=size, mode="kit", pivot=pivot, box=box, stretch=stretch)


def wall(extents=WALL, shift=(0.0, 0.0, 0.0)):
    mesh = unwrapped(resting_box(extents))
    mesh.apply_translation(shift)
    return mesh


def test_a_single_gets_no_k_clause_and_keeps_a1(tmp_path: Path) -> None:
    results = results_for(unwrapped(resting_box()), tmp_path)
    assert not {"K1", "K2", "K3"} & set(results)
    assert "A1" in results


def test_a_fitted_grid_part_passes_k1_k2_and_k3(tmp_path: Path) -> None:
    results = results_for(wall(), tmp_path, expect=kit(box=WALL, stretch=0.04))
    for clause in ("K1", "K2", "K3"):
        assert results[clause].passed, results[clause].detail
    assert "A1" not in results and "A1g" not in results  # K3 places a kit part


def test_k1_a_side_off_its_box(tmp_path: Path) -> None:
    result = results_for(wall((3.0, 2.1, 0.25)), tmp_path, expect=kit(box=WALL, stretch=0.0))["K1"]
    assert not result.passed and result.severity == HARD
    assert result.detail["errors"]["height"] == pytest.approx(0.05)


@pytest.mark.parametrize(
    ("stretch", "passed", "severity"),
    [(0.0, True, WARNING), (0.08, True, WARNING), (0.117, False, WARNING), (0.16, False, HARD), (None, False, HARD)],
)
def test_k2_warns_over_8_percent_and_refuses_over_15(tmp_path: Path, stretch, passed, severity) -> None:
    result = results_for(wall(), tmp_path, expect=kit(box=WALL, stretch=stretch))["K2"]
    assert (result.passed, result.severity) == (passed, severity)


def test_k1_and_k2_only_for_a_grid_part(tmp_path: Path) -> None:
    results = results_for(wall(), tmp_path, expect=kit())
    assert "K1" not in results and "K2" not in results
    assert results["K3"].passed


@pytest.mark.parametrize(
    ("pivot", "shift"),
    [
        (("min", "min", "min"), (1.5, 0.0, 0.125)),  # a grid corner: the back left of the base
        (("min", "mid", "mid"), (1.5, -1.0, 0.0)),  # a door hinged on its left
        (("mid", "mid", "max"), (0.0, -1.0, -0.125)),  # its front face, centred
    ],
)
def test_k3_finds_the_origin_at_each_planned_pivot(tmp_path: Path, pivot, shift) -> None:
    assert results_for(wall(shift=shift), tmp_path, expect=kit(pivot=pivot))["K3"].passed


def test_k3_an_origin_elsewhere(tmp_path: Path) -> None:
    result = results_for(wall(), tmp_path, expect=kit(pivot=("min", "min", "min")))["K3"]
    assert not result.passed and result.severity == HARD


def test_z_min_is_the_back() -> None:
    low, high = np.array([-1.0, 0.0, -2.0]), np.array([1.0, 2.0, 2.0])
    assert pivot_anchor(low, high, ("min", "max", "min")).tolist() == [-1.0, 2.0, -2.0]
