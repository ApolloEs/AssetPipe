"""Group D: budget. The profile's performance limits."""

from __future__ import annotations

from assetpipe.contract.asset import LoadedAsset
from assetpipe.contract.profile import Profile
from assetpipe.contract.report import HARD, WARNING, ClauseResult


def d1_triangle_budget(asset: LoadedAsset, profile: Profile, expect) -> ClauseResult:
    triangles = len(asset.faces)
    return ClauseResult(
        "D1", "triangles within budget", HARD, triangles <= profile.max_triangles,
        {"triangles": triangles, "budget": profile.max_triangles},
    )


def d2_texture_size(asset: LoadedAsset, profile: Profile, expect) -> ClauseResult:
    largest = max((max(size) for size in asset.image_sizes), default=0)
    return ClauseResult(
        "D2", "textures within maximum size", HARD, largest <= profile.max_texture_size,
        {"largest_side_px": largest, "maximum_px": profile.max_texture_size,
         "images": [list(size) for size in asset.image_sizes]},
    )


def d3_file_size(asset: LoadedAsset, profile: Profile, expect) -> ClauseResult:
    return ClauseResult(
        "D3", "file within size limit", WARNING, asset.file_bytes <= profile.max_file_bytes,
        {"bytes": asset.file_bytes, "limit_bytes": profile.max_file_bytes},
    )


CLAUSES = (d1_triangle_budget, d2_texture_size, d3_file_size)
