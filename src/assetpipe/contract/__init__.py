"""The asset contract: whatever the prompt and whatever the generator did,
this is what comes out (spec 7).

Mechanical properties only; aesthetic judgement lives at the human gates.
Never imports bpy (addendum 4): it runs in the project's own Python, and
tests/unit/test_profile.py enforces that.

Open, not checked yet: A3 forward axis (no reliable signal yet).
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
CONTRACT_VERSION = "3"


@dataclass(frozen=True)
class Expectation:
    """What the asset should be, beyond its profile: the job's own facts."""

    declared_size_meters: float
    raw_up_axis: str | None  # the axis normalize rotated from
    mode: str = "single"


def check_mesh(asset: LoadedAsset, profile: Profile, expect: Expectation) -> list[ClauseResult]:
    results = []
    for clause in MESH_CLAUSES:
        if clause.__name__ == "c6_single_component" and expect.mode != "single":
            continue  # kit parts are allowed to be several pieces
        results.append(_relaxed(clause(asset, profile, expect), profile))
    return results


def _relaxed(result: ClauseResult, profile: Profile) -> ClauseResult:
    """A clause the profile relaxes is still measured and recorded, as a warning.

    The detail says who relaxed it, so a dashboard never shows a relaxed
    failure as though the clause were simply a warning everywhere.
    """
    if result.clause not in profile.relaxed or result.severity != HARD:
        return result
    return replace(result, severity=WARNING, detail={**result.detail, "relaxed_by_profile": profile.name})
