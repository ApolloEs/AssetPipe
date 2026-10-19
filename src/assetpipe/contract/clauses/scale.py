"""Group B: scale. The generator cannot know real-world size; the submitter states it.

B1 also covers the spec's "1 unit = 1 metre": a longest side that measures
declared_size_meters in file units can only mean units are metres.
"""

from __future__ import annotations

from assetpipe.contract.asset import LoadedAsset
from assetpipe.contract.profile import Profile
from assetpipe.contract.report import HARD, ClauseResult

# Fixed by the spec for every asset, so not a profile setting.
SIZE_TOLERANCE = 0.02


def b1_declared_size(asset: LoadedAsset, profile: Profile, expect) -> ClauseResult:
    measured = float(asset.extent.max())
    expected = float(expect.declared_size_meters)
    error = abs(measured - expected) / expected
    return ClauseResult(
        "B1", "longest side matches declared size (+/-2%)", HARD, error <= SIZE_TOLERANCE,
        {"measured_m": round(measured, 6), "declared_m": expected, "error": round(error, 5),
         "tolerance": SIZE_TOLERANCE},
    )


CLAUSES = (b1_declared_size,)
