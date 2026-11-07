"""Golden meshes: one known-good, and a known-bad for every clause.

Built in code, written to real GLB files and loaded back through load_asset,
so each test exercises the same path a normalized asset takes. The good mesh
must pass every clause (no false alarms); each bad mesh changes exactly one
thing, and the clause that guards that thing must catch it.
"""

from __future__ import annotations

import dataclasses
import json
import struct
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


ALL_MAPS = ("base_color", "metallic_roughness", "normal")


def grid_uv(face_count: int, cells_shared: int = 0) -> np.ndarray:
    """Every triangle in its own cell of a UV grid, three vertices each.

    cells_shared > 0 puts that many triangles into cell 0 as well: the
    overlapping-islands defect.
    """
    grid = int(np.ceil(np.sqrt(face_count)))
    cell = 1.0 / grid
    corners = np.array([[0.1, 0.1], [0.9, 0.1], [0.1, 0.9]]) * cell
    uv = np.empty((3 * face_count, 2))
    for i in range(face_count):
        slot = 0 if i < cells_shared else i
        origin = np.array([slot % grid, slot // grid]) * cell
        uv[3 * i : 3 * i + 3] = origin + corners
    return uv


def pbr_material(maps=ALL_MAPS) -> PBRMaterial:
    """What normalize's bake produces: the maps F4 requires, as small images."""
    images = {
        "base_color": ("baseColorTexture", Image.new("RGB", (256, 256), (180, 120, 60))),
        "metallic_roughness": ("metallicRoughnessTexture", Image.new("RGB", (256, 256), (255, 140, 0))),
        "normal": ("normalTexture", Image.new("RGB", (256, 256), (128, 128, 255))),
    }
    return PBRMaterial(name="baked", **dict(images[m] for m in maps))


def unwrapped(mesh: trimesh.Trimesh, cells_shared: int = 0, maps=ALL_MAPS) -> trimesh.Trimesh:
    """Give every triangle its own vertices and its own cell of a UV grid."""
    vertices = mesh.vertices[mesh.faces].reshape(-1, 3)
    normals = np.repeat(mesh.face_normals, 3, axis=0)
    faces = np.arange(len(vertices)).reshape(-1, 3)
    return trimesh.Trimesh(
        vertices=vertices, faces=faces, vertex_normals=normals,
        visual=TextureVisuals(uv=grid_uv(len(faces), cells_shared), material=pbr_material(maps)),
        process=False,
    )


def with_lightmap_uv(glb: bytes, uv: np.ndarray) -> bytes:
    """Add TEXCOORD_1 to the first primitive. trimesh cannot write a second UV set.

    Appends a float VEC2 accessor to the binary chunk and rebuilds the GLB.
    """
    json_length = struct.unpack_from("<I", glb, 12)[0]
    gltf = json.loads(glb[20 : 20 + json_length])
    bin_start = 20 + json_length
    bin_length = struct.unpack_from("<I", glb, bin_start)[0]
    binary = bytearray(glb[bin_start + 8 : bin_start + 8 + bin_length])

    offset = len(binary)
    data = np.ascontiguousarray(uv, dtype="<f4").tobytes()
    binary += data + b"\0" * (-len(data) % 4)
    gltf["bufferViews"].append({"buffer": 0, "byteOffset": offset, "byteLength": len(data)})
    gltf["accessors"].append(
        {"bufferView": len(gltf["bufferViews"]) - 1, "componentType": 5126, "count": len(uv), "type": "VEC2"}
    )
    gltf["meshes"][0]["primitives"][0]["attributes"]["TEXCOORD_1"] = len(gltf["accessors"]) - 1
    gltf["buffers"][0]["byteLength"] = len(binary)

    text = json.dumps(gltf).encode()
    text += b" " * (-len(text) % 4)
    body = struct.pack("<I4s", len(text), b"JSON") + text + struct.pack("<I4s", len(binary), b"BIN\0") + binary
    return struct.pack("<4sII", b"glTF", 2, 12 + len(body)) + body


def resting_box(extents=EXTENTS) -> trimesh.Trimesh:
    """A box standing on the floor, centred: what normalize should produce."""
    box = trimesh.creation.box(extents=extents)
    box.apply_translation([0, extents[1] / 2, 0])
    return box


SAME_AS_UV0 = "same as UV0"


def write(
    mesh: trimesh.Trimesh,
    path: Path,
    node_transform: np.ndarray | None = None,
    lightmap: np.ndarray | str | None = SAME_AS_UV0,
) -> Path:
    """Write a GLB. Its lightmap UVs copy UV0 (valid by construction) unless
    given, or are left out with lightmap=None or when the mesh has no UVs."""
    scene = trimesh.Scene()
    scene.add_geometry(mesh, node_name="asset", geom_name="asset", transform=node_transform)
    glb = scene.export(file_type="glb")
    uv = getattr(mesh.visual, "uv", None)
    if isinstance(lightmap, str):
        lightmap = uv
    if lightmap is not None:
        glb = with_lightmap_uv(glb, lightmap)
    path.write_bytes(glb)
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
                "D1", "D2", "D3", "E1", "E2", "E3", "E4", "E5"}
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
    plain = resting_box()  # no texture coordinates, no material
    results = results_for(plain, tmp_path)
    assert not results["E1"].passed and not results["E2"].passed
    assert results["E3"].detail["missing"] == {"(no material)": list(ALL_MAPS)}
    assert not results["E4"].passed


@pytest.mark.parametrize("lacking", ALL_MAPS)
def test_e3_each_missing_map_is_named(tmp_path: Path, lacking: str) -> None:
    mesh = unwrapped(resting_box(), maps=tuple(m for m in ALL_MAPS if m != lacking))
    result = results_for(mesh, tmp_path)["E3"]
    assert not result.passed and result.severity == "hard"
    assert result.detail["missing"] == {"baked": [lacking]}


def test_e3_reads_the_json_alone() -> None:
    """Optimize re-runs E3 on packed files whose mesh data it cannot decode."""
    from assetpipe.contract.clauses.texturing import required_maps_clause

    gltf = {
        "meshes": [{"primitives": [{"attributes": {}, "material": 0}]}],
        "materials": [{"name": "m", "pbrMetallicRoughness": {"baseColorTexture": {"index": 0},
                                                              "metallicRoughnessTexture": {"index": 0}},
                       "normalTexture": {"index": 1}}],
        "textures": [{"source": 0}, {"source": 1}],
        "images": [{"bufferView": 0}, {"uri": "normal.png"}],  # the normal map is outside the file
    }
    result = required_maps_clause(gltf)
    assert not result.passed and result.detail["missing"] == {"m": ["normal"]}
    # An unreadable file reaches E3 as {}: nothing to judge must not pass.
    assert not required_maps_clause({}).passed


def test_e4_no_lightmap_uvs_is_only_a_warning(tmp_path: Path) -> None:
    path = write(unwrapped(resting_box()), tmp_path / "a.glb", lightmap=None)
    result = results_for(path, tmp_path)["E4"]
    assert not result.passed and result.severity == "warning"
    assert result.detail["reason"] == "no TEXCOORD_1"


def test_e4_overlapping_lightmap_uvs(tmp_path: Path) -> None:
    mesh = unwrapped(resting_box())
    path = write(mesh, tmp_path / "a.glb", lightmap=grid_uv(len(mesh.faces), cells_shared=4))
    results = results_for(path, tmp_path)
    assert not results["E4"].passed and results["E4"].detail["overlap_share"] > 0.001
    assert results["E2"].passed  # the texture UVs are untouched


def test_e4_lightmap_uvs_outside_the_unit_square(tmp_path: Path) -> None:
    mesh = unwrapped(resting_box())
    outside = grid_uv(len(mesh.faces)) + 0.5
    assert not results_for(write(mesh, tmp_path / "a.glb", lightmap=outside), tmp_path)["E4"].passed


def test_e5_a_well_used_texture_passes(tmp_path: Path) -> None:
    result = results_for(unwrapped(resting_box()), tmp_path)["E5"]
    assert result.passed and result.detail["used_share"] > 0.2


def test_e5_tiny_islands_only_warn(tmp_path: Path) -> None:
    """Islands shrunk into a corner: nothing overlaps or leaves the square,
    but the bake would be a blur. What TRELLIS.2 meshes first shipped as."""
    mesh = unwrapped(resting_box())
    mesh.visual.uv = mesh.visual.uv * 0.1
    results = results_for(mesh, tmp_path)
    assert not results["E5"].passed and results["E5"].severity == "warning"
    assert results["E5"].detail["used_share"] < 0.01
    assert results["E1"].passed and results["E2"].passed


def test_read_accessor_honours_stride_and_normalization() -> None:
    from assetpipe.contract.asset import read_accessor

    # Two interleaved VEC2 of normalized uint16, 8 bytes apart (4 bytes of padding each).
    binary = struct.pack("<HHxxxxHHxxxx", 0, 65535, 32768, 16384)
    gltf = {
        "bufferViews": [{"buffer": 0, "byteOffset": 0, "byteLength": len(binary), "byteStride": 8}],
        "accessors": [{"bufferView": 0, "componentType": 5123, "normalized": True, "count": 2, "type": "VEC2"}],
    }
    values = read_accessor(gltf, binary, 0)
    assert values == pytest.approx(np.array([[0, 1], [32768 / 65535, 16384 / 65535]]))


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


@pytest.mark.parametrize(
    ("source_licence", "passed"),
    [("CC-BY-4.0", True), ("LicenseRef-Own-Work", True), ("NOASSERTION", False), ("", False)],
)
def test_f1_your_own_image_needs_a_known_licence(source_licence: str, passed: bool) -> None:
    """Decision 0015: an asset from your own image needs the image's licence too."""
    result = f1_provenance_complete(dataclasses.replace(COMPLETE, source_licence=source_licence))
    assert result.passed is passed
    assert ("source_image_licence" in result.detail["missing"]) is not passed
    assert result.detail["source_licence"] == source_licence
    assert result.detail["output_licence"] == "CC0-1.0"  # the generator's, kept beside it


def test_f1_a_generated_job_has_no_image_licence_to_check() -> None:
    result = f1_provenance_complete(COMPLETE)
    assert result.passed and "source_licence" not in result.detail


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


# --- the LOD chain (D4) and results per level ----------------------------------------------

CHAIN = dataclasses.replace(PROFILE, texture_size=1024, lods=(1.0, 0.5, 0.25))


def test_lod_targets_halve_the_texture_and_stop_at_the_floor() -> None:
    from assetpipe.contract.clauses.lods import MIN_LEVEL_TRIANGLES, Target, lod_targets

    assert lod_targets(19072, CHAIN) == [Target(1, 0.5, 9536, 512), Target(2, 0.25, 4768, 256)]
    # 600 triangles: LOD1 has 300, LOD2 would have 150, under the floor
    assert MIN_LEVEL_TRIANGLES == 200
    assert lod_targets(600, CHAIN) == [Target(1, 0.5, 300, 512)]
    assert lod_targets(300, CHAIN) == []  # LOD1 would already be too small
    assert lod_targets(19072, PROFILE) == []  # one level: no chain


BOX = ((-0.5, 0.0, -0.5), (0.5, 1.0, 0.5))  # LOD0's box: a 1 m cube on the ground


def lod0_level(triangles: int = 19072):
    from assetpipe.contract.clauses.lods import Level

    return Level(0, triangles, 1024, *BOX)


def chain_levels(*levels: tuple):
    """(level, triangles, texture px), and optionally its box; LOD0's when left out."""
    from assetpipe.contract.clauses.lods import Level

    return [Level(*level) if len(level) == 5 else Level(*level, *BOX) for level in levels]


def test_d4_a_chain_near_its_targets_passes() -> None:
    from assetpipe.contract.clauses.lods import d4_lod_chain

    # 9% under and 5% over their targets of 9536 and 4768
    result = d4_lod_chain(lod0_level(), chain_levels((1, 8678, 512), (2, 5006, 256)), CHAIN)
    assert result.passed, result.detail["problems"]
    assert result.severity == "hard" and result.lod == 0
    assert [e["triangles"] for e in result.detail["expected"]] == [9536, 4768]
    assert result.detail["measured"][0] == {
        "level": 1, "triangles": 8678, "texture_px": 512, "outside": 0.0, "inside": 0.0,
    }


def test_d4_without_a_chain_passes_with_no_levels() -> None:
    from assetpipe.contract.clauses.lods import d4_lod_chain

    assert d4_lod_chain(lod0_level(), [], PROFILE).passed


def test_d4_a_level_a_little_smaller_than_lod0_passes() -> None:
    """Simplifying loses a little at the edges: 2.7% of the size on real foliage."""
    from assetpipe.contract.clauses.lods import d4_lod_chain

    shrunk = ((-0.5, 0.0, -0.473), (0.49, 0.98, 0.5))
    result = d4_lod_chain(lod0_level(), chain_levels((1, 9500, 512, *shrunk), (2, 4800, 256)), CHAIN)
    assert result.passed, result.detail["problems"]
    assert result.detail["measured"][0]["inside"] == 0.027


@pytest.mark.parametrize(
    ("levels", "problem"),
    [
        (((1, 9500, 512),), "LOD2 is missing"),
        (((1, 9500, 512), (2, 4800, 256), (3, 2400, 128)), "LOD3 was not asked for"),
        (((1, 8000, 512), (2, 4800, 256)), "16% from its target of 9536"),
        (((1, 9500, 1024), (2, 4800, 256)), "LOD1's textures are 1024 px, not 512 px"),
        (((1, 9500, 512), (2, 0, 0)), "LOD2's textures are 0 px"),
        # Moved up 2 cm: placed again, or the wrong file
        (((1, 9500, 512, (-0.5, 0.02, -0.5), (0.5, 1.02, 0.5)), (2, 4800, 256)),
         "LOD1 reaches 2.0% of the size outside LOD0's box"),
        # Its top 8 cm gone: a part lost
        (((1, 9500, 512), (2, 4800, 256, (-0.5, 0.0, -0.5), (0.5, 0.92, 0.5))),
         "LOD2 has lost 8.0% of the size at one side, more than 5%"),
    ],
)
def test_d4_names_what_breaks_the_chain(levels: tuple, problem: str) -> None:
    from assetpipe.contract.clauses.lods import d4_lod_chain

    result = d4_lod_chain(lod0_level(), chain_levels(*levels), CHAIN)
    assert not result.passed
    assert any(problem in p for p in result.detail["problems"]), result.detail["problems"]


def test_d4_a_level_no_cheaper_than_the_one_above_fails() -> None:
    from assetpipe.contract.clauses.lods import d4_lod_chain

    # A LOD0 under the floor's reach still has targets; here a tiny LOD0 whose
    # levels are within 10% but do not decrease.
    profile = dataclasses.replace(CHAIN, lods=(1.0, 0.95))
    result = d4_lod_chain(lod0_level(1000), chain_levels((1, 1000, 512)), profile)
    assert not result.passed
    assert any("not fewer than the level above (1000)" in p for p in result.detail["problems"])


def test_a_level_is_measured_from_its_file(tmp_path: Path) -> None:
    from assetpipe.contract.clauses.lods import Level

    asset = load_asset(write(unwrapped(resting_box()), tmp_path / "lod1.glb"))
    level = Level.measure(1, asset)
    assert (level.level, level.triangles) == (1, len(asset.faces))
    assert level.low == tuple(float(v) for v in asset.bounds[0])
    assert level.texture_size == max(max(size) for size in asset.image_sizes)


def test_a_level_leaves_placement_to_lod0(tmp_path: Path) -> None:
    """A1 and B1 judge where the asset sits and how big it is: a level keeps
    LOD0's origin and scale, so they run on LOD0 only and D4 checks the level."""
    asset = load_asset(write(unwrapped(resting_box()), tmp_path / "lod1.glb"))
    at_lod0 = {r.clause for r in check_mesh(asset, PROFILE, EXPECT)}
    at_lod1 = {r.clause for r in check_mesh(asset, PROFILE, EXPECT, lod=1)}
    assert {"A1", "B1"} <= at_lod0
    assert at_lod0 - at_lod1 == {"A1", "B1"}


def test_every_result_of_a_level_carries_it(tmp_path: Path) -> None:
    from assetpipe.contract.report import Verdict

    path = write(unwrapped(resting_box()), tmp_path / "lod2.glb")
    results = check_mesh(load_asset(path), PROFILE, EXPECT, lod=2)
    assert {r.lod for r in results} == {2}
    assert Verdict(tuple(results)).summary() == "passed"


def test_the_verdict_names_the_level_that_failed() -> None:
    from assetpipe.contract.report import ClauseResult, Verdict

    lod0 = ClauseResult("C1", "manifold", "hard", True)
    lod2 = ClauseResult("C1", "manifold", "hard", False, lod=2)
    warned = ClauseResult("C5", "watertight", "warning", False, lod=1)
    assert lod2.label == "C1 (LOD2)" and lod0.label == "C1"
    assert Verdict((lod0, lod2, warned)).summary() == "quarantined: C1 manifold (LOD2)"
    assert Verdict((lod0, warned)).summary() == "passed with warnings: C5 (LOD1)"


# --- grip origin and front (decision 0014) ---------------------------------------------

GRIP_PROFILE = dataclasses.replace(PROFILE, name="handheld", origin="grip", front_required=True)


def sword_mesh() -> trimesh.Trimesh:
    """Pommel 0-0.05, handle 0.05-0.25, crossguard 0.25-0.29, blade 0.29-1.0, standing on y = 0."""
    def upright_cylinder(radius: float, height: float) -> trimesh.Trimesh:
        mesh = trimesh.creation.cylinder(radius=radius, height=height, sections=12)
        mesh.apply_transform(trimesh.transformations.rotation_matrix(-np.pi / 2, [1, 0, 0]))
        return mesh

    parts = [
        (trimesh.creation.icosphere(subdivisions=2, radius=0.025), 0.0),
        (upright_cylinder(0.015, 0.20), 0.05),
        (trimesh.creation.box([0.20, 0.04, 0.04]), 0.25),
        (trimesh.creation.box([0.06, 0.71, 0.01]), 0.29),
    ]
    placed = []
    for mesh, bottom in parts:
        mesh.apply_translation([0, bottom - mesh.bounds[0][1], 0])
        placed.append(mesh)
    return trimesh.util.concatenate(placed)


def test_a1_a_grip_origin_on_the_handle_passes(tmp_path: Path) -> None:
    mesh = sword_mesh()
    mesh.apply_translation([0, -0.15, 0])  # the middle of the handle at the origin
    results = results_for(unwrapped(mesh), tmp_path, profile=GRIP_PROFILE, expect=dataclasses.replace(EXPECT, raw_front="front"))
    assert results["A1"].passed, results["A1"].detail
    assert results["A1g"].passed and results["A1g"].severity == "warning"
    assert results["A1"].title == "origin at grip"


def test_a1_a_sword_with_its_origin_at_the_pommel_fails(tmp_path: Path) -> None:
    results = results_for(unwrapped(sword_mesh()), tmp_path, profile=GRIP_PROFILE)
    assert not results["A1"].passed  # a clear handle: the base is not an excuse
    assert not results["A1g"].passed


def test_a1_an_origin_off_the_handle_sideways_fails(tmp_path: Path) -> None:
    mesh = sword_mesh()
    mesh.apply_translation([0.08, -0.15, 0])  # the right height, beside the handle
    assert not results_for(unwrapped(mesh), tmp_path, profile=GRIP_PROFILE)["A1"].passed


def test_a1_without_a_clear_handle_the_base_passes_with_a_warning(tmp_path: Path) -> None:
    ball = trimesh.creation.icosphere(subdivisions=3, radius=0.1)
    ball.apply_translation([0, 0.1, 0])  # resting on its base
    results = results_for(unwrapped(ball), tmp_path, profile=GRIP_PROFILE)
    assert results["A1"].passed, results["A1"].detail
    assert not results["A1g"].passed and results["A1g"].severity == "warning"


def test_a3_a_profile_with_a_front_needs_one_recorded(tmp_path: Path) -> None:
    mesh = unwrapped(resting_box())
    fronted = dataclasses.replace(PROFILE, front_required=True)
    assert not results_for(mesh, tmp_path, profile=fronted)["A3"].passed
    chosen = results_for(mesh, tmp_path, profile=fronted, expect=dataclasses.replace(EXPECT, raw_front="right"))["A3"]
    assert chosen.passed and chosen.severity == "hard"
    assert "A3" not in results_for(mesh, tmp_path)  # a prop's front is not checked
    assert "A1g" not in results_for(mesh, tmp_path)  # nor its grip


def test_a1g_and_a3_judge_lod0_only(tmp_path: Path) -> None:
    mesh = sword_mesh()
    mesh.apply_translation([0, -0.15, 0])
    path = write(unwrapped(mesh), tmp_path / "a.glb")
    level = {r.clause for r in check_mesh(load_asset(path), GRIP_PROFILE, EXPECT, lod=1)}
    assert not level & {"A1", "A1g", "A3", "B1"}
