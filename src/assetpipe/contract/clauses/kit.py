"""Group K: a kit's part. What its plan asked of it, beyond its own profile (step 10).

A kit part is placed by its plan, not its profile: K3 replaces A1 and A1g for
it. A grid kit's part must also fill its box (K1), and say how far normalize
stretched it to get there (K2): a mesh that needed more looks visibly wrong
(decision 0016). The clauses that judge the kit as a whole, matching texel
density and every planned part shipped, need every part: the kit gate runs them.

Pure like every clause: None when the plan asked nothing of this kind.
"""

from __future__ import annotations

import numpy as np

from assetpipe.contract.asset import LoadedAsset
from assetpipe.contract.clauses.placement import ORIGIN_TOLERANCE
from assetpipe.contract.profile import Profile
from assetpipe.contract.report import HARD, WARNING, ClauseResult

# Each side within this share of its box: B1's tolerance, per side
BOX_TOLERANCE = 0.02
# The most an axis may be stretched beyond a uniform scale (decision 0016):
# over the first a warning, over the second a refusal
STRETCH_WARN = 0.08
STRETCH_HARD = 0.15
SIDES = ("width", "height", "depth")  # glTF X, Y (up), Z


def pivot_anchor(low: np.ndarray, high: np.ndarray, pivot: tuple[str, str, str]) -> np.ndarray:
    """The point on the box a pivot names: per glTF axis, its min, its middle or its max.

    z min is the back, z max the front: glTF's forward is +Z.
    """
    centre = (low + high) / 2
    return np.array([{"min": low[i], "mid": centre[i], "max": high[i]}[side] for i, side in enumerate(pivot)])


def k1_box_fit(asset: LoadedAsset, profile: Profile, expect) -> ClauseResult | None:
    if expect.box is None:
        return None
    measured = asset.extent
    errors = [abs(float(m) - b) / b for m, b in zip(measured, expect.box, strict=True)]
    return ClauseResult(
        "K1", f"fits its grid box (+/-{BOX_TOLERANCE:.0%} per side)", HARD, max(errors) <= BOX_TOLERANCE,
        {"measured_m": [round(float(m), 5) for m in measured], "box_m": list(expect.box),
         "errors": {side: round(e, 5) for side, e in zip(SIDES, errors, strict=True)}, "tolerance": BOX_TOLERANCE},
    )


def k2_stretch(asset: LoadedAsset, profile: Profile, expect) -> ClauseResult | None:
    """How far one axis was stretched beyond a uniform scale, as normalize recorded it."""
    if expect.box is None:
        return None
    stretch = expect.stretch
    if stretch is None:
        return ClauseResult("K2", "stretched to fit its box", HARD, False, {"stretch": None, "why": "not recorded"})
    severity = HARD if stretch > STRETCH_HARD else WARNING
    return ClauseResult(
        "K2", f"stretched at most {STRETCH_WARN:.0%} to fit its box", severity, stretch <= STRETCH_WARN,
        {"stretch": round(stretch, 4), "warn_over": STRETCH_WARN, "refuse_over": STRETCH_HARD},
    )


def k3_planned_pivot(asset: LoadedAsset, profile: Profile, expect) -> ClauseResult | None:
    if expect.pivot is None:
        return None
    low, high = asset.bounds
    anchor = pivot_anchor(low, high, expect.pivot)
    offset = float(np.linalg.norm(anchor))
    allowed = ORIGIN_TOLERANCE * float(asset.extent.max())
    return ClauseResult(
        "K3", "origin at the planned pivot", HARD, offset <= allowed,
        {"pivot": dict(zip("xyz", expect.pivot, strict=True)), "offset_m": round(offset, 6),
         "allowed_m": round(allowed, 6), "anchor": [round(float(v), 6) for v in anchor]},
    )


CLAUSES = (k1_box_fit, k2_stretch, k3_planned_pivot)
