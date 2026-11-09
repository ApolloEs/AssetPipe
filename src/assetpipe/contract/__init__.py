"""The asset contract: whatever the prompt and whatever the generator did,
this is what comes out (spec 7).

Mechanical properties only; aesthetic judgement lives at the human gates.
Never imports bpy (addendum 4): it runs in the project's own Python, and
tests/unit/test_profile.py enforces that.

"""

from __future__ import annotations

from dataclasses import dataclass, replace

from assetpipe.contract.asset import LoadedAsset
from assetpipe.contract.clauses import MESH_CLAUSES
from assetpipe.contract.profile import Profile
from assetpipe.contract.report import HARD, WARNING, ClauseResult

# Stored with every validation result, so a failure-rate change can be traced
# to a rule change. Bump it whenever any clause's meaning or threshold moves.
# 2: E3 (required PBR maps) and E4 (lightmap UVs) added.
# 3: E5 (texture space used, a warning) added.
# 4: D4 (LOD chain) added; every level of the chain judged by the mesh clauses.
# 5: A1 judges a grip origin; A1g (grip found, a warning) and A3 (front
#    recorded, for profiles with a front) added (decision 0014).
# 6: F1 requires a known licence for an asset made from your own image (decision 0015).
# 7: K1 (fits its grid box), K2 (stretch to fit) and K3 (origin at the planned
#    pivot, instead of A1 and A1g) for a kit's parts (step 10).
# 8: K4 (matching texel density, a warning) and K5 (every planned part
#    shipped) for a kit as a whole, at the kit gate (step 10).
CONTRACT_VERSION = "8"

# A level of the chain is not placed: it keeps LOD0's origin and scale, which
# these judge on LOD0. D4 checks instead that each level stays where LOD0 is.
LOD0_ONLY = frozenset({"a1_origin", "a1g_grip_found", "a3_front_recorded", "b1_declared_size",
                       "k1_box_fit", "k2_stretch", "k3_planned_pivot"})
# A kit part's origin is its plan's pivot (K3), not its profile's rule
PROFILE_ORIGIN = frozenset({"a1_origin", "a1g_grip_found"})


@dataclass(frozen=True)
class Expectation:
    """What the asset should be, beyond its profile: the job's own facts."""

    declared_size_meters: float
    raw_up_axis: str | None  # the axis normalize rotated from
    mode: str = "single"
    raw_front: str | None = None  # the preview view chosen as the front, turned to face forward
    # A kit part (step 10): where its plan puts the origin (x, y, z, each min /
    # mid / max), the box a grid part fills (width, height, depth, metres), and
    # how far normalize stretched it to (beyond a uniform scale). None: a single.
    pivot: tuple[str, str, str] | None = None
    box: tuple[float, float, float] | None = None
    stretch: float | None = None


def check_mesh(
    asset: LoadedAsset, profile: Profile, expect: Expectation, *, lod: int = 0
) -> list[ClauseResult]:
    """Every mesh clause on one file: LOD0, or the level of the chain given.

    A level is judged as LOD0 is, with the same severities and the profile's
    relaxations: it ships too (decision 0011). Only the placement of the
    whole asset (LOD0_ONLY) is left to LOD0.
    """
    results = []
    for clause in MESH_CLAUSES:
        if lod and clause.__name__ in LOD0_ONLY:
            continue
        if clause.__name__ == "c6_single_component" and expect.mode != "single":
            continue  # kit parts are allowed to be several pieces
        if clause.__name__ in PROFILE_ORIGIN and expect.pivot is not None:
            continue  # K3 judges a kit part's origin
        result = clause(asset, profile, expect)
        if result is None:
            continue  # the clause does not apply to this profile (A1g, A3)
        results.append(replace(_relaxed(result, profile), lod=lod))
    return results


def _relaxed(result: ClauseResult, profile: Profile) -> ClauseResult:
    """A clause the profile relaxes is still measured and recorded, as a warning.

    The detail says who relaxed it, so a dashboard never shows a relaxed
    failure as though the clause were simply a warning everywhere.
    """
    if result.clause not in profile.relaxed or result.severity != HARD:
        return result
    return replace(result, severity=WARNING, detail={**result.detail, "relaxed_by_profile": profile.name})
