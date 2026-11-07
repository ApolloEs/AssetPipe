"""The grip finder (decision 0014) on built handheld items, and normalize.py's copy
of it, which must give exactly the same answer: normalize places the origin with
its copy, and A1 judges with the contract's."""

from __future__ import annotations

import ast

import numpy as np
import pytest
import trimesh

from assetpipe.config import PROJECT_ROOT
from assetpipe.contract import grip
from assetpipe.contract.grip import edges_of, grip_band, grip_found


def stack(*parts: tuple[trimesh.Trimesh, float]) -> trimesh.Trimesh:
    """Parts stood on +Y, each starting at the given height."""
    placed = []
    for mesh, bottom in parts:
        mesh = mesh.copy()
        mesh.apply_translation([0, bottom - mesh.bounds[0][1], 0])
        placed.append(mesh)
    return trimesh.util.concatenate(placed)


def upright_cylinder(radius: float, height: float, sections: int = 12) -> trimesh.Trimesh:
    mesh = trimesh.creation.cylinder(radius=radius, height=height, sections=sections)
    mesh.apply_transform(trimesh.transformations.rotation_matrix(-np.pi / 2, [1, 0, 0]))  # z -> y
    return mesh


def sword() -> trimesh.Trimesh:
    """Pommel 0-0.05, handle 0.05-0.25, crossguard 0.25-0.29, blade 0.29-1.0."""
    return stack(
        (trimesh.creation.icosphere(subdivisions=2, radius=0.025), 0.0),
        (upright_cylinder(0.015, 0.20), 0.05),
        (trimesh.creation.box([0.20, 0.04, 0.04]), 0.25),
        (trimesh.creation.box([0.06, 0.71, 0.01]), 0.29),
    )


def hammer() -> trimesh.Trimesh:
    """Handle 0-0.30, head 0.30-0.40."""
    return stack((upright_cylinder(0.015, 0.30), 0.0), (trimesh.creation.box([0.14, 0.10, 0.06]), 0.30))


def torch() -> trimesh.Trimesh:
    """A shaft 0-0.40 thickening upwards (radius 0.015 to 0.025), under a wide cup 0.40-0.50."""
    shaft = upright_cylinder(0.02, 0.40)
    top = shaft.vertices[:, 1] > 0
    shaft.vertices[top, 0] *= 1.25
    shaft.vertices[top, 2] *= 1.25
    shaft.vertices[~top, 0] *= 0.75
    shaft.vertices[~top, 2] *= 0.75
    return stack((shaft, 0.0), (upright_cylinder(0.06, 0.10), 0.40))


def mug() -> trimesh.Trimesh:
    """As wide low as high, with a handle on its side: not a handheld item's grip."""
    handle = trimesh.creation.box([0.02, 0.06, 0.02])
    handle.apply_translation([0.05, 0, 0])
    return stack((upright_cylinder(0.04, 0.10), 0.0), (handle, 0.02))


def ball() -> trimesh.Trimesh:
    return trimesh.creation.icosphere(subdivisions=3, radius=0.1)


def band_of(mesh: trimesh.Trimesh) -> dict:
    band = grip_band(mesh.vertices, edges_of(mesh.faces), 1, 1.0)
    assert band is not None
    return band


def test_a_swords_grip_is_its_handle_not_its_pommel() -> None:
    band = band_of(sword())
    assert grip_found(band)
    assert 0.05 <= band["height"] <= 0.25
    assert band["low"] >= 0.03 and band["high"] <= 0.28
    assert np.allclose(band["centre"], [0.0, 0.0], atol=0.005)


def test_a_hammers_grip_is_low_on_its_handle() -> None:
    band = band_of(hammer())
    assert grip_found(band)
    assert 0.0 <= band["height"] <= 0.30 * 0.6 + 0.02


def test_a_torch_is_held_near_the_bottom_of_its_shaft() -> None:
    band = band_of(torch())
    assert grip_found(band)
    assert band["height"] < 0.25


@pytest.mark.parametrize("build", [ball, lambda: mug()])
def test_a_ball_or_a_mug_has_no_clear_handle(build) -> None:
    assert not grip_found(band_of(build()))


def test_the_grip_follows_the_up_axis() -> None:
    mesh = sword()
    upside = mesh.copy()
    upside.vertices[:, 1] *= -1  # handle up, along -Y
    band = grip_band(upside.vertices, edges_of(upside.faces), 1, -1.0)
    assert band is not None and 0.05 <= band["height"] <= 0.25


def test_nothing_to_find_on_a_flat_or_empty_mesh() -> None:
    assert grip_band(np.zeros((0, 3)), np.zeros((0, 2)), 1, 1.0) is None
    flat = trimesh.creation.box([1, 0, 1])
    assert grip_band(flat.vertices, edges_of(flat.faces), 1, 1.0) is None


# --- normalize.py's copy -----------------------------------------------------------


def blender_grip():
    """normalize.py's grip_band and its constants, lifted out of the script without
    running it (the script imports bpy at the top)."""
    tree = ast.parse((PROJECT_ROOT / "blender" / "normalize.py").read_text(encoding="utf-8"))
    nodes = [n for n in tree.body if (isinstance(n, ast.FunctionDef) and n.name in ("grip_band", "grip_found"))
             or (isinstance(n, ast.Assign) and any(getattr(t, "id", "").startswith("GRIP_") for t in n.targets))]
    namespace: dict = {"np": np}
    # Our own file's code, compiled alone: nothing outside the repo runs here
    exec(compile(ast.Module(nodes, type_ignores=[]), "normalize.py", "exec"), namespace)  # noqa: S102
    return namespace


def test_normalize_carries_the_same_constants() -> None:
    lifted = blender_grip()
    for name in ("GRIP_BANDS", "GRIP_LOWER_SHARE", "GRIP_RUN_SLACK", "GRIP_CLEAR_RATIO", "GRIP_MIN_BANDS"):
        assert lifted[name] == getattr(grip, name), name


@pytest.mark.parametrize("build", [sword, hammer, torch, ball, mug])
def test_normalize_finds_the_same_band(build) -> None:
    mesh = build()
    edges = edges_of(mesh.faces)
    lifted = blender_grip()
    theirs = lifted["grip_band"](mesh.vertices, edges, 1, 1.0)
    assert theirs == grip_band(mesh.vertices, edges, 1, 1.0)
    assert lifted["grip_found"](theirs) == grip_found(theirs)
