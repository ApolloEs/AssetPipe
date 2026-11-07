"""Group A: placement. Where the asset sits and which way it faces.

An asset placed at (0, 0, 0) must land correctly without manual adjustment.
"""

from __future__ import annotations

import numpy as np

from assetpipe.contract.asset import LoadedAsset
from assetpipe.contract.grip import edges_of, grip_band, grip_found, section_box
from assetpipe.contract.profile import Profile
from assetpipe.contract.report import HARD, WARNING, ClauseResult

# The origin may be off by this share of the longest side (1.8 m -> 9 mm).
ORIGIN_TOLERANCE = 0.005
# How far past grip_found's width line A1 still accepts the base fallback
GRIP_MARGIN = 0.1

IDENTITY = np.eye(4)


def axis_vector(axis: str) -> np.ndarray:
    """A glTF axis name ("+Y") as a unit vector in glTF space."""
    vector = np.zeros(3)
    vector["XYZ".index(axis[1])] = 1.0 if axis[0] == "+" else -1.0
    return vector


def _base_anchor(asset: LoadedAsset, up_axis: str) -> np.ndarray:
    """The bounding box's lowest face along "up", at its centre."""
    low, high = asset.bounds
    up = axis_vector(up_axis)
    return np.where(up > 0, low, np.where(up < 0, high, (low + high) / 2))


def a1_origin(asset: LoadedAsset, profile: Profile, expect) -> ClauseResult:
    if profile.origin == "grip":
        return _a1_grip(asset, profile)
    low, high = asset.bounds
    if profile.origin == "base_center":
        expected_anchor = _base_anchor(asset, profile.up_axis)
    else:  # bounds_center
        expected_anchor = (low + high) / 2
    # The origin is (0, 0, 0); the anchor point must sit there.
    offset = float(np.linalg.norm(expected_anchor))
    allowed = ORIGIN_TOLERANCE * float(asset.extent.max())
    return ClauseResult(
        "A1", f"origin at {profile.origin}", HARD, offset <= allowed,
        {"offset_m": round(offset, 6), "allowed_m": round(allowed, 6),
         "anchor": [round(v, 6) for v in expected_anchor]},
    )


def _grip(asset: LoadedAsset, profile: Profile) -> dict:
    """Where the grip is on this file, and whether the origin is on it or at the base.

    The band is found again here, independently of normalize. Normalize puts
    the origin in the middle of a band at least GRIP_MIN_BANDS cuts tall, so
    "inside the band and its cross-section" holds even after a sliver is
    removed or gltfpack quantizes. Near grip_found's line the two finders may
    disagree, so each side of it is taken GRIP_MARGIN wide.
    """
    index, sign = "XYZ".index(profile.up_axis[1]), 1.0 if profile.up_axis[0] == "+" else -1.0
    edges = edges_of(asset.faces)
    band = grip_band(asset.vertices, edges, index, sign)
    allowed = ORIGIN_TOLERANCE * float(asset.extent.max())
    on_grip = no_clear_handle = band is None
    if band is not None:
        nearly_clear = grip_found({**band, "ratio": band["ratio"] - GRIP_MARGIN, "bands": band["bands"] + 1})
        no_clear_handle = not grip_found({**band, "ratio": band["ratio"] + GRIP_MARGIN})
        within = band["low"] - allowed <= 0.0 <= band["high"] + allowed
        box = section_box(asset.vertices, edges, index, sign, 0.0)
        inside = box is not None and bool(np.all(box[0] - allowed <= 0.0) and np.all(box[1] + allowed >= 0.0))
        on_grip = nearly_clear and within and inside
    at_base = float(np.linalg.norm(_base_anchor(asset, profile.up_axis))) <= allowed
    detail = {"on_grip": on_grip, "at_base": at_base, "allowed_m": round(allowed, 6)}
    if band is not None:
        detail.update(grip_low_m=round(band["low"], 6), grip_high_m=round(band["high"], 6),
                      width_share=round(band["ratio"], 3), bands=band["bands"])
    return {"on_grip": on_grip, "at_base": at_base, "no_clear_handle": no_clear_handle, "detail": detail}


def _a1_grip(asset: LoadedAsset, profile: Profile) -> ClauseResult:
    """On the grip, or at the base when there is no clear handle (normalize's
    fallback, which A1g flags). The fallback is accepted a little past
    grip_found's line, so a file that only just counts as having a handle
    here, after normalize found none, is not quarantined for it."""
    g = _grip(asset, profile)
    passed = (g["on_grip"] and not g["at_base"]) or (g["at_base"] and g["no_clear_handle"])
    return ClauseResult("A1", "origin at grip", HARD, passed, g["detail"])


def a1g_grip_found(asset: LoadedAsset, profile: Profile, expect) -> ClauseResult | None:
    """A warning: the origin is at the base because no clear handle was found."""
    if profile.origin != "grip":
        return None
    g = _grip(asset, profile)
    passed = g["on_grip"] and not g["at_base"]
    return ClauseResult("A1g", "grip found (origin not at the base)", WARNING, passed, g["detail"])


def a2_up_axis_recorded(asset: LoadedAsset, profile: Profile, expect) -> ClauseResult:
    """Exact, not a guess: normalize rotated from an up axis someone stated.

    The provider reported it or the reviewer chose it at the asset gate. The
    spec's bounding-box check of orientation is a heuristic; it is A2h.
    """
    return ClauseResult(
        "A2", f"up axis matches {profile.up_axis}", HARD, expect.raw_up_axis is not None,
        {"raw_up_axis": expect.raw_up_axis, "profile_up_axis": profile.up_axis},
    )


def a3_front_recorded(asset: LoadedAsset, profile: Profile, expect) -> ClauseResult | None:
    """Someone said which side is the front, for a profile that has one (decision 0014).

    Like A2: exact, not a guess. The reviewer or the judge chose it at the
    asset gate, and normalize turned that side to face the profile's forward.
    """
    if not profile.front_required:
        return None
    return ClauseResult(
        "A3", f"front recorded, facing {profile.forward_axis}", HARD, expect.raw_front is not None,
        {"raw_front": expect.raw_front, "profile_forward_axis": profile.forward_axis},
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


CLAUSES = (a1_origin, a1g_grip_found, a2_up_axis_recorded, a2h_upright_heuristic, a3_front_recorded,
           a4_transforms_applied)
