"""Golden meshes: one known-good, and a known-bad for every clause.

Built in code, written to real GLB files and loaded back through load_asset,
so each test exercises the same path a normalized asset takes. The good mesh
must pass every clause (no false alarms); each bad mesh changes exactly one
thing, and the clause that guards that thing must catch it.
"""

from __future__ import annotations

import dataclasses
from pathlib import Path

import numpy as np
import pytest
import trimesh
from PIL import Image
from trimesh.visual import TextureVisuals
from trimesh.visual.material import PBRMaterial

from assetpipe.contract import Expectation, check_mesh
from assetpipe.contract.asset import load_asset
from assetpipe.contract.clauses.format import format_clause
from assetpipe.contract.clauses.provenance import Provenance, f1_provenance_complete
from assetpipe.contract.profile import Profile

PROFILE = Profile(
    name="prop", description="test prop", up_axis="+Y", forward_axis="+Z", origin="base_center",
    max_triangles=20000, max_texture_size=2048, max_file_bytes=8 * 1024 * 1024,
)
SIZE = 1.8
EXPECT = Expectation(declared_size_meters=SIZE, raw_up_axis="+Z")
EXTENTS = (SIZE, 1.0, 0.6)  # x, y (up), z


# --- building golden meshes ---------------------------------------------------------


def unwrapped(mesh: trimesh.Trimesh, cells_shared: int = 0) -> trimesh.Trimesh:
    """Give every triangle its own vertices and its own cell of a UV grid.

    cells_shared > 0 puts that many triangles into cell 0 as well: the
    overlapping-islands defect.
    """
    flat = mesh.faces
    vertices = mesh.vertices[flat].reshape(-1, 3)
    normals = np.repeat(mesh.face_normals, 3, axis=0)
    faces = np.arange(len(vertices)).reshape(-1, 3)
    grid = int(np.ceil(np.sqrt(len(faces))))
    cell = 1.0 / grid
    corners = np.array([[0.1, 0.1], [0.9, 0.1], [0.1, 0.9]]) * cell
    uv = np.empty((len(vertices), 2))
    for i in range(len(faces)):
        slot = 0 if i < cells_shared else i
        origin = np.array([slot % grid, slot // grid]) * cell
        uv[3 * i : 3 * i + 3] = origin + corners
    texture = Image.new("RGB", (256, 256), (180, 120, 60))
    return trimesh.Trimesh(
        vertices=vertices, faces=faces, vertex_normals=normals,
        visual=TextureVisuals(uv=uv, material=PBRMaterial(baseColorTexture=texture)),
        process=False,
    )


def resting_box(extents=EXTENTS) -> trimesh.Trimesh:
    """A box standing on the floor, centred: what normalize should produce."""
    box = trimesh.creation.box(extents=extents)
    box.apply_translation([0, extents[1] / 2, 0])
    return box


def write(mesh: trimesh.Trimesh, path: Path, node_transform: np.ndarray | None = None) -> Path:
    scene = trimesh.Scene()
    scene.add_geometry(mesh, node_name="asset", geom_name="asset", transform=node_transform)
    path.write_bytes(scene.export(file_type="glb"))
    return path


def results_for(mesh_or_path, tmp_path: Path, profile=PROFILE, expect=EXPECT) -> dict:
    path = mesh_or_path if isinstance(mesh_or_path, Path) else write(mesh_or_path, tmp_path / "a.glb")
    return {r.clause: r for r in check_mesh(load_asset(path), profile, expect)}


def with_faces(mesh: trimesh.Trimesh, faces: np.ndarray) -> trimesh.Trimesh:
    return trimesh.Trimesh(
        vertices=mesh.vertices, faces=faces, vertex_normals=mesh.vertex_normals,
        visual=mesh.visual, process=False,
    )


# --- the good mesh ----------------------------------------------------------------------


def test_the_golden_mesh_passes_every_clause(tmp_path: Path) -> None:
    results = results_for(unwrapped(resting_box()), tmp_path)
    failed = {c: r.detail for c, r in results.items() if not r.passed}
    assert failed == {}
    expected = {"A1", "A2", "A2h", "A4", "B1", "C1", "C2", "C3", "C4", "C5", "C6",
                "D1", "D2", "D3", "E1", "E2"}
    assert set(results) == expected


# --- one known-bad per clause ---------------------------------------------------------


def test_a1_off_centre_origin(tmp_path: Path) -> None:
    mesh = unwrapped(resting_box())
    mesh.apply_translation([0.3, 0, 0])
    assert not results_for(mesh, tmp_path)["A1"].passed


def test_a1_floating_origin(tmp_path: Path) -> None:
    mesh = unwrapped(resting_box())
    mesh.apply_translation([0, -0.5, 0])  # origin halfway up: the centroid defect
    assert not results_for(mesh, tmp_path)["A1"].passed


def test_a2_no_recorded_up_axis(tmp_path: Path) -> None:
    results = results_for(unwrapped(resting_box()), tmp_path, expect=Expectation(SIZE, None))
    assert not results["A2"].passed


def test_a2h_upside_down_cone_is_flagged(tmp_path: Path) -> None:
    cone = trimesh.creation.cone(radius=0.6, height=SIZE)  # apex up along z
    cone.apply_transform(trimesh.transformations.rotation_matrix(-np.pi / 2, [1, 0, 0]))
    upright = unwrapped(cone)
    flipped = cone.copy()
    flipped.apply_transform(trimesh.transformations.rotation_matrix(np.pi, [1, 0, 0]))
    flipped.apply_translation([0, -flipped.bounds[0][1], 0])
    assert results_for(upright, tmp_path)["A2h"].passed
    result = results_for(unwrapped(flipped), tmp_path)["A2h"]
    assert not result.passed and result.severity == "warning"


def test_a4_scale_left_on_the_node(tmp_path: Path) -> None:
    mesh = unwrapped(resting_box())
    mesh.apply_scale(0.01)
    path = write(mesh, tmp_path / "scaled.glb", node_transform=np.diag([100, 100, 100, 1.0]))
    results = results_for(path, tmp_path)
    assert not results["A4"].passed
    assert results["B1"].passed  # same world size: only the transform is wrong


def test_b1_wrong_size(tmp_path: Path) -> None:
    results = results_for(unwrapped(resting_box()), tmp_path, expect=Expectation(2.0, "+Z"))
    assert not results["B1"].passed  # 1.8 m against 2.0 m declared: 10% off


def test_b1_within_tolerance(tmp_path: Path) -> None:
    results = results_for(unwrapped(resting_box()), tmp_path, expect=Expectation(1.83, "+Z"))
    assert results["B1"].passed  # 1.7% off


def test_c1_stacked_duplicate_face(tmp_path: Path) -> None:
    mesh = unwrapped(resting_box())
    assert not results_for(with_faces(mesh, np.vstack([mesh.faces, mesh.faces[:1]])), tmp_path)["C1"].passed


def test_c2_zero_area_face(tmp_path: Path) -> None:
    mesh = unwrapped(resting_box())
    a, b, _ = mesh.faces[0]
    assert not results_for(with_faces(mesh, np.vstack([mesh.faces, [[a, a, b]]])), tmp_path)["C2"].passed


def test_c3_bit_identical_vertex(tmp_path: Path) -> None:
    mesh = unwrapped(resting_box())
    vertices = np.vstack([mesh.vertices, mesh.vertices[:1]])
    normals = np.vstack([mesh.vertex_normals, mesh.vertex_normals[:1]])
    uv = np.vstack([mesh.visual.uv, mesh.visual.uv[:1]])
    faces = mesh.faces.copy()
    faces[0, 0] = len(vertices) - 1  # same corner, now through an unmerged copy
    copy = trimesh.Trimesh(
        vertices=vertices, faces=faces, vertex_normals=normals,
        visual=TextureVisuals(uv=uv, material=mesh.visual.material), process=False,
    )
    results = results_for(copy, tmp_path)
    assert not results["C3"].passed
    assert results["C1"].passed  # the surface itself is unchanged


def test_c4_one_flipped_triangle(tmp_path: Path) -> None:
    mesh = unwrapped(resting_box())
    faces = mesh.faces.copy()
    faces[0] = faces[0][::-1]
    assert not results_for(with_faces(mesh, faces), tmp_path)["C4"].passed


def test_c4_inside_out(tmp_path: Path) -> None:
    mesh = unwrapped(resting_box())
    results = results_for(with_faces(mesh, mesh.faces[:, ::-1]), tmp_path)
    assert not results["C4"].passed
    assert results["C4"].detail["inconsistently_wound_edges"] == 0  # consistent, but inward


def test_c5_a_hole_is_only_a_warning(tmp_path: Path) -> None:
    mesh = unwrapped(resting_box())
    result = results_for(with_faces(mesh, mesh.faces[1:]), tmp_path)["C5"]
    assert not result.passed and result.severity == "warning"


def test_c6_two_pieces_is_only_a_warning(tmp_path: Path) -> None:
    left, right = resting_box((0.8, 1.0, 0.6)), resting_box((0.8, 1.0, 0.6))
    left.apply_translation([-0.5, 0, 0])
    right.apply_translation([0.5, 0, 0])
    result = results_for(unwrapped(trimesh.util.concatenate([left, right])), tmp_path)["C6"]
    assert not result.passed and result.severity == "warning"
    assert result.detail["components"] == 2


def test_c6_is_not_checked_for_kit_parts(tmp_path: Path) -> None:
    results = results_for(unwrapped(resting_box()), tmp_path, expect=Expectation(SIZE, "+Z", "kit"))
    assert "C6" not in results


def test_d1_over_the_triangle_budget(tmp_path: Path) -> None:
    tight = dataclasses.replace(PROFILE, max_triangles=10)  # the box has 12
    assert not results_for(unwrapped(resting_box()), tmp_path, profile=tight)["D1"].passed


def test_d2_texture_too_large(tmp_path: Path) -> None:
    small = dataclasses.replace(PROFILE, max_texture_size=128)  # the texture is 256
    result = results_for(unwrapped(resting_box()), tmp_path, profile=small)["D2"]
    assert not result.passed and result.detail["largest_side_px"] == 256


def test_d3_file_too_large_is_only_a_warning(tmp_path: Path) -> None:
    tiny = dataclasses.replace(PROFILE, max_file_bytes=100)
    result = results_for(unwrapped(resting_box()), tmp_path, profile=tiny)["D3"]
    assert not result.passed and result.severity == "warning"


def test_e1_uv_outside_the_unit_square(tmp_path: Path) -> None:
    mesh = unwrapped(resting_box())
    mesh.visual.uv[0] = [1.5, 0.5]
    assert not results_for(mesh, tmp_path)["E1"].passed


def test_e2_overlapping_islands(tmp_path: Path) -> None:
    result = results_for(unwrapped(resting_box(), cells_shared=4), tmp_path)["E2"]
    assert not result.passed
    assert result.detail["overlap_share"] > 0.001


def test_e2_islands_that_only_touch_pass(tmp_path: Path) -> None:
    """Keeps the 0.1% limit honest from the other side: touching is not overlapping."""
    mesh = unwrapped(resting_box())
    grid = int(np.ceil(np.sqrt(len(mesh.faces))))
    cell = 1.0 / grid
    # Stretch every triangle to fill its cell, so neighbours share cell borders.
    for i in range(len(mesh.faces)):
        origin = np.array([i % grid, i // grid]) * cell
        mesh.visual.uv[3 * i : 3 * i + 3] = origin + np.array([[0, 0], [1, 0], [0, 1]]) * cell
    assert results_for(mesh, tmp_path)["E2"].passed


def test_e_clauses_fail_without_uvs(tmp_path: Path) -> None:
    plain = resting_box()  # no texture coordinates at all
    results = results_for(plain, tmp_path)
    assert not results["E1"].passed and not results["E2"].passed


# --- profiles that relax clauses ----------------------------------------------------------


def test_a_relaxed_clause_is_still_measured_but_does_not_quarantine(tmp_path: Path) -> None:
    from assetpipe.contract.report import Verdict

    mesh = unwrapped(resting_box())
    stacked = with_faces(mesh, np.vstack([mesh.faces, mesh.faces[:1]]))  # breaks C1 (and C4)
    path = write(stacked, tmp_path / "sheet.glb")

    strict = results_for(path, tmp_path)
    assert strict["C1"].severity == "hard" and not strict["C1"].passed

    foliage = dataclasses.replace(PROFILE, name="foliage", relaxed=("C1", "C4"))
    relaxed = results_for(path, tmp_path, profile=foliage)
    assert not relaxed["C1"].passed  # still measured: the failure is on record
    assert relaxed["C1"].severity == "warning"
    assert relaxed["C1"].detail["relaxed_by_profile"] == "foliage"
    assert not Verdict(tuple(relaxed.values())).quarantined


def test_a_relaxed_clause_is_a_warning_even_when_it_passes(tmp_path: Path) -> None:
    """Severity belongs to the clause under this profile, not to one outcome:
    otherwise the same clause would count as hard on one asset and a warning
    on the next, and per-clause statistics would mix the two."""
    foliage = dataclasses.replace(PROFILE, name="foliage", relaxed=("C1", "C4"))
    results = results_for(unwrapped(resting_box()), tmp_path, profile=foliage)
    assert results["C1"].passed
    assert results["C1"].severity == "warning"
    assert results["C1"].detail["relaxed_by_profile"] == "foliage"
    assert results["B1"].severity == "hard"  # clauses the profile does not name are untouched


# --- the clauses judged from outside the mesh -------------------------------------------


def test_format_clause_reads_the_validator_report() -> None:
    clean = {"validatorVersion": "2.0.0-dev.3.10", "issues": {"numErrors": 0, "numWarnings": 0, "messages": []}}
    broken = {
        "issues": {
            "numErrors": 1, "numWarnings": 0,
            "messages": [{"severity": 0, "code": "ACCESSOR_INDEX_OOB", "pointer": "/meshes/0", "message": "out of range"}],
        }
    }
    assert format_clause(clean).passed
    result = format_clause(broken)
    assert not result.passed and result.detail["messages"][0]["code"] == "ACCESSOR_INDEX_OOB"


COMPLETE = Provenance(
    prompt="a rusty cannon", seed=7, provider="fixture", provider_model_version="fixture-1",
    output_licence="CC0-1.0", concept_accepted=True, asset_accepted=True,
)


@pytest.mark.parametrize(
    ("change", "missing"),
    [
        ({"output_licence": None}, "output_licence"),
        ({"provider_model_version": None}, "provider_model_version"),
        ({"asset_accepted": False}, "asset_gate_accept"),
    ],
)
def test_f1_incomplete_provenance(change: dict, missing: str) -> None:
    assert f1_provenance_complete(COMPLETE).passed
    result = f1_provenance_complete(dataclasses.replace(COMPLETE, **change))
    assert not result.passed and missing in result.detail["missing"]


# --- the optimized file (after gltfpack) ------------------------------------------------


def optimized_gltf(index_counts: list[int], mode: int | None = None) -> dict:
    """A glTF JSON skeleton: one node, one mesh, a primitive per index count."""
    primitives = []
    for i, _ in enumerate(index_counts):
        primitive = {"attributes": {"POSITION": len(index_counts) + i}, "indices": i}
        if mode is not None:
            primitive["mode"] = mode
        primitives.append(primitive)
    accessors = [{"count": n} for n in index_counts] + [{"count": 3} for _ in index_counts]
    return {"nodes": [{"mesh": 0, "scale": [0.001] * 3}], "meshes": [{"primitives": primitives}], "accessors": accessors}


def test_p1_same_triangle_count_passes() -> None:
    from assetpipe.contract.clauses.optimized import p1_triangles_preserved

    result = p1_triangles_preserved(optimized_gltf([30, 6]), normalized_triangles=12)
    assert result.passed and result.detail["optimized"] == 12


def test_p1_a_lost_triangle_fails() -> None:
    from assetpipe.contract.clauses.optimized import p1_triangles_preserved

    result = p1_triangles_preserved(optimized_gltf([33]), normalized_triangles=12)
    assert not result.passed and result.detail == {"optimized": 11, "normalized": 12}


def test_p1_a_non_triangle_primitive_fails_with_a_reason() -> None:
    from assetpipe.contract.clauses.optimized import p1_triangles_preserved

    result = p1_triangles_preserved(optimized_gltf([36], mode=1), normalized_triangles=12)  # lines
    assert not result.passed and "not a triangle list" in result.detail["reason"]


def test_p1_an_unreadable_file_fails() -> None:
    from assetpipe.contract.clauses.optimized import p1_triangles_preserved

    assert not p1_triangles_preserved({}, normalized_triangles=12).passed
