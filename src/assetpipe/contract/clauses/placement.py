"""Group A: placement. Where the asset sits and which way it faces.

An asset placed at (0, 0, 0) must land correctly without manual adjustment.
"""

from __future__ import annotations

import numpy as np

from assetpipe.contract.asset import LoadedAsset
from assetpipe.contract.profile import Profile
from assetpipe.contract.report import HARD, WARNING, ClauseResult

# The origin may be off by this share of the longest side (1.8 m -> 9 mm).
ORIGIN_TOLERANCE = 0.005

IDENTITY = np.eye(4)


def axis_vector(axis: str) -> np.ndarray:
    """A glTF axis name ("+Y") as a unit vector in glTF space."""
    vector = np.zeros(3)
    vector["XYZ".index(axis[1])] = 1.0 if axis[0] == "+" else -1.0
    return vector


def a1_origin(asset: LoadedAsset, profile: Profile, expect) -> ClauseResult:
    low, high = asset.bounds
    centre = (low + high) / 2
    if profile.origin == "base_center":
        # The bounding box's lowest face along "up", at its centre.
        up = axis_vector(profile.up_axis)
        expected_anchor = np.where(up > 0, low, np.where(up < 0, high, centre))
    else:  # bounds_center
        expected_anchor = centre
    # The origin is (0, 0, 0); the anchor point must sit there.
    offset = float(np.linalg.norm(expected_anchor))
    allowed = ORIGIN_TOLERANCE * float(asset.extent.max())
    return ClauseResult(
        "A1", f"origin at {profile.origin}", HARD, offset <= allowed,
        {"offset_m": round(offset, 6), "allowed_m": round(allowed, 6),
         "anchor": [round(v, 6) for v in expected_anchor]},
    )


def a2_up_axis_recorded(asset: LoadedAsset, profile: Profile, expect) -> ClauseResult:
    """Exact, not a guess: normalize rotated from an up axis someone stated.

    The provider reported it or the reviewer chose it at the asset gate. The
    spec's bounding-box check of orientation is a heuristic; it is A2h.
    """
    return ClauseResult(
        "A2", f"up axis matches {profile.up_axis}", HARD, expect.raw_up_axis is not None,
        {"raw_up_axis": expect.raw_up_axis, "profile_up_axis": profile.up_axis},
    )


def a2h_upright_heuristic(asset: LoadedAsset, profile: Profile, expect) -> ClauseResult:
    """Weak signal, hence a warning: most props carry their surface low.

    Measures where the surface sits along "up", weighted by triangle area.
    An upside-down chair or tree tends to put it above half its height.
    """
    triangles = asset.vertices[asset.faces]
    areas = 0.5 * np.linalg.norm(
        np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0]), axis=1
    )
    up = axis_vector(profile.up_axis)
    heights = triangles.mean(axis=1) @ up
    low, high = asset.bounds
    span = float((high - low) @ np.abs(up))
    base = float(np.min(asset.vertices @ up))
    relative = float((areas @ heights / areas.sum() - base) / span) if span > 0 else 0.0
    return ClauseResult(
        "A2h", "surface sits low (upright heuristic)", WARNING, relative <= 0.6,
        {"surface_height_share": round(relative, 3), "limit": 0.6},
    )


def a4_transforms_applied(asset: LoadedAsset, profile: Profile, expect) -> ClauseResult:
    """No node carries a translation, rotation or scale: it is all in the vertices."""
    offenders = []
    for index, node in enumerate(asset.gltf.get("nodes", [])):
        moved = any(key in node for key in ("translation", "rotation", "scale"))
        if "matrix" in node and not np.allclose(np.array(node["matrix"]).reshape(4, 4), IDENTITY):
            moved = True
        if moved:
            offenders.append(node.get("name", f"node {index}"))
    return ClauseResult(
        "A4", "all transforms applied", HARD, not offenders, {"nodes_with_transforms": offenders}
    )


CLAUSES = (a1_origin, a2_up_axis_recorded, a2h_upright_heuristic, a4_transforms_applied)
