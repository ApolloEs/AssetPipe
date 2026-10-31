"""The projects central claim, as one test

    The same prompt run twice produces different meshes
    Both satisfy the identical contract

Every fixture is dirtied fresh, normalized by the real Blender, then judged by the contract
with trimesh. The two halves share no code, so they cannot agree by accident. If normalize drifts
from the contract, this fails

Needs: BLENDER_BIN, no db. glTF-Validator is the validate stage's concern and is tested there
"""

from __future__ import annotations

import importlib.util
import json
import os
import subprocess

from pathlib import Path

import pytest

from assetpipe.config import PROJECT_ROOT
from assetpipe.contract import Expectation, check_mesh
from assetpipe.contract.asset import load_asset
from assetpipe.contract.clauses.lods import MIN_LEVEL_TRIANGLES, Level, d4_lod_chain
from assetpipe.contract.profile import load_profile
from assetpipe.contract.report import Verdict

pytestmark = pytest.mark.blender

BLENDER = os.environ.get("BLENDER_BIN", "")
if not BLENDER or not Path(BLENDER).is_file():
    pytest.skip("BLENDER_BIN is not set to a Blender executable", allow_module_level=True)

# Each fixture with the profile it would be submitted under. The ship is left
# out: a solid hull with open sails is a kit (Phase 3), not one profile.
FIXTURES = {
    "cannon-mobile": "prop",
    "tree-park-pine-large": "foliage",  # leaf cards: C1 and C4 relaxed
    "truck-grey": "prop",  # a vehicle, but it rests on the ground
}
SIZE = 1.8

def load_dirty():
    spec = importlib.util.spec_from_file_location("dirty", PROJECT_ROOT / "fixtures" / "dirty.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module

dirty = load_dirty()

@pytest.fixture(scope="module", params=sorted(FIXTURES))
def fixture(request, tmp_path_factory) -> dict:
    """One fixture,  dirtied and normalized: the raw and normalized GLB"""
    name = request.param
    profile = load_profile(FIXTURES[name], PROJECT_ROOT / "profiles")
    work = tmp_path_factory.mktemp(name)
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(dirty, "GENERATED", work)
        dirty.dirty(name)

    levels = [work / f"normalized_lod{n}.glb" for n in range(1, len(profile.lods))]
    job = {
        "input": str(work / f"{name}.glb"),
        "output_glb": str(work / "normalized.glb"),
        "output_fbx": str(work / "normalized.fbx"),
        "output_lods": [str(path) for path in levels],
        "min_level_triangles": MIN_LEVEL_TRIANGLES,
        "gltfpack": os.environ.get("GLTFPACK_BIN"),
        "result": str(work / "result.json"),
        "declared_size_meters": SIZE,
        "up_axis": dirty.up_axis_for(name),
        "profile": profile.to_json(),
    }
    job_file = work / "job.json"
    job_file.write_text(json.dumps(job), encoding="utf-8")
    completed = subprocess.run(
        [BLENDER, "--background", "--factory-startup", "--python-exit-code", "1",
         "--python", str(PROJECT_ROOT / "blender" / "normalize.py"), "--", str(job_file)],
        capture_output=True, text=True, timeout=300,
    )
    assert completed.returncode == 0, completed.stdout[-3000:] + completed.stderr[-3000:]

    return {
        "name": name,
        "raw": Path(job["input"]),
        "normalized": Path(job["output_glb"]),
        "levels": levels,
        "profile": profile,
        "expect": Expectation(declared_size_meters=SIZE, raw_up_axis=job["up_axis"]),
    }

def verdict_for(fixture: dict, which: str) -> Verdict:
    return Verdict(tuple(check_mesh(load_asset(fixture[which]), fixture["profile"], fixture["expect"])))


def test_normalized_output_satisfies_the_contract(fixture: dict) -> None:
    verdict = verdict_for(fixture, "normalized")
    # Warnings are allowed (the cannon's wheels are separate pieces); hard
    # failures are not. Show which and why, so a failure explains itself.
    failed = {r.clause: r.detail for r in verdict.failed_hard}
    assert not verdict.quarantined, f"{fixture['name']}: {failed}"


def test_every_level_of_the_chain_satisfies_the_contract(fixture: dict) -> None:
    """Each level ships, so each meets the same contract as LOD0, and together they make a chain (D4)."""
    lod0 = load_asset(fixture["normalized"])
    results, measured = [], []
    for level, path in enumerate(fixture["levels"], start=1):
        asset = load_asset(path)
        results += check_mesh(asset, fixture["profile"], fixture["expect"], lod=level)
        measured.append(Level.measure(level, asset))
    results.append(d4_lod_chain(Level.measure(0, lod0), measured, fixture["profile"]))
    verdict = Verdict(tuple(results))
    failed = {r.label: r.detail for r in verdict.failed_hard}
    assert not verdict.quarantined, f"{fixture['name']}: {failed}"
    assert len(fixture["levels"]) == len(fixture["profile"].lods) - 1


def test_the_bake_satisfies_the_texturing_clauses(fixture: dict) -> None:
    """E3 (every map, hard); E4 and E5 (lightmap UVs, texture use: warnings, so asserted here)."""
    results = {r.clause: r for r in verdict_for(fixture, "normalized").results}
    for clause in ("E1", "E2", "E3", "E4", "E5"):
        assert results[clause].passed, f"{fixture['name']} {clause}: {results[clause].detail}"


def test_the_raw_mesh_is_quarantined(fixture: dict) -> None:
    """The inverse: without it, a contract that checked nothing would also pass."""
    verdict = verdict_for(fixture, "raw")
    assert verdict.quarantined
    # The defects dirty.py adds, each caught by its own clause.
    caught = {r.clause for r in verdict.failed_hard}
    assert {"A1", "A4", "B1", "D1"} <= caught, caught