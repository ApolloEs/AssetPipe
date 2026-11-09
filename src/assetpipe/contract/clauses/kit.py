"""Group K: a kit's part. What its plan asked of it, beyond its own profile (step 10).

A kit part is placed by its plan, not its profile: K3 replaces A1 and A1g for
it. A grid kit's part must also fill its box (K1), and say how far normalize
stretched it to get there (K2): a mesh that needed more looks visibly wrong
(decision 0016). The clauses that judge the kit as a whole, K4 (matching texel
density) and K5 (every planned part shipped), need every part: they run when
the kit is assembled (stages/kit_assemble.py), and the kit gate shows them.

Pure like every clause: None when the plan asked nothing of this kind.
"""

from __future__ import annotations

from collections.abc import Collection, Mapping, Sequence
from statistics import median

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


# --- the kit as a whole: run when it is assembled, shown at the kit gate --------------

# A part's texel density may be this many times off the kit's median, either way
DENSITY_SPREAD = 1.5


def texel_density(texture_px: int, longest_m: float) -> float:
    """Pixels per metre of a part's longest side: its largest texture over its size."""
    return texture_px / longest_m if longest_m > 0 else 0.0


def k4_texel_density(densities: Mapping[str, float]) -> ClauseResult:
    """Every part about as sharp as the others, measured from what shipped.

    Normalize sizes each part's texture for one kit density (kits/density.py),
    but a profile's limits can pull a part off it: a tiny bolt stays at the
    LOD floor, a vast hull at the profile's maximum. A warning: it shows, and decides nothing.
    """
    values = [d for d in densities.values() if d > 0]
    centre = median(values) if values else 0.0
    ratios = {key: (d / centre if centre and d > 0 else 0.0) for key, d in densities.items()}
    off = sorted(key for key, r in ratios.items() if r == 0.0 or max(r, 1 / r) > DENSITY_SPREAD)
    return ClauseResult(
        "K4", f"texel density within {DENSITY_SPREAD:g}x of the kit's median", WARNING, not off,
        {"median_px_per_m": round(centre, 1), "px_per_m": {k: round(d, 1) for k, d in densities.items()},
         "ratio": {k: round(r, 3) for k, r in ratios.items()}, "off": off, "spread": DENSITY_SPREAD},
    )


def k5_all_shipped(planned: Sequence[str], shipped: Collection[str]) -> ClauseResult:
    """Every part of the plan has an asset. Hard: the kit gate ships a kit with a
    part missing only when a person leaves it out, and that is recorded."""
    missing = [key for key in planned if key not in shipped]
    return ClauseResult("K5", "every planned part shipped", HARD, not missing,
                        {"planned": list(planned), "missing": missing})
