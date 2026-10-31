"""D4: the LOD chain. The cheaper levels normalize makes beside LOD0.

Each level is a whole file of its own, judged by every mesh clause like LOD0
(contract.check_mesh with its level). This clause judges only what makes the
files a chain: the levels the profile asks for are all there, each near its
share of LOD0's triangles, each cheaper than the one before, each baked at
half the texture of the level above, and each where LOD0 is (decision 0011).

Normalize computes the same targets inside Blender, where this module cannot
be imported; the stage passes it MIN_LEVEL_TRIANGLES, and the rounding is
Python's on both sides.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from assetpipe.contract.asset import LoadedAsset
from assetpipe.contract.profile import Profile
from assetpipe.contract.report import HARD, ClauseResult

# A level aimed under this many triangles is not worth making: the chain ends
# before it. A 600-triangle LOD0 with lods [1.0, 0.5, 0.25] gets LOD1 only.
MIN_LEVEL_TRIANGLES = 200
# How far a level may land from its target. meshoptimizer landed within 5% on
# 14 real meshes, and the cleanup after it removes slivers.
TRIANGLE_TOLERANCE = 0.10
# A level keeps LOD0's origin and scale, which A1 and B1 judge on LOD0 alone;
# here each level must stay where LOD0 is. As shares of LOD0's longest side:
# simplification only moves a vertex onto another, so a level reaches outside
# LOD0's box by rounding at most. It loses a little at the edges, up to 2.7%
# on real foliage; losing more than LEVEL_SHRINK at any side means a part is gone.
LEVEL_GROWTH = 0.001
LEVEL_SHRINK = 0.05


@dataclass(frozen=True)
class Target:
    """What a level of the chain should be."""

    level: int  # 1 for LOD1
    share: float  # of LOD0's triangles
    triangles: int
    texture_size: int  # px, the side of its square textures


@dataclass(frozen=True)
class Level:
    """What a level of the chain is, measured on its file. LOD0 is level 0."""

    level: int
    triangles: int
    texture_size: int  # px, the largest side of its images; 0 for none
    low: tuple[float, float, float]  # its bounding box, in metres
    high: tuple[float, float, float]

    @classmethod
    def measure(cls, level: int, asset: LoadedAsset) -> Level:
        low, high = asset.bounds
        return cls(
            level, len(asset.faces), max((max(size) for size in asset.image_sizes), default=0),
            tuple(float(v) for v in low), tuple(float(v) for v in high),
        )


def lod_targets(lod0_triangles: int, profile: Profile) -> list[Target]:
    """The levels after LOD0 the profile asks for, given what LOD0 became."""
    targets = []
    for level, share in enumerate(profile.lods[1:], start=1):
        triangles = round(share * lod0_triangles)
        if triangles < MIN_LEVEL_TRIANGLES:
            break  # too small to be worth a level: the chain ends here
        targets.append(Target(level, share, triangles, profile.texture_size >> level))
    return targets


def d4_lod_chain(lod0: Level, levels: Sequence[Level], profile: Profile) -> ClauseResult:
    lod0_triangles = lod0.triangles
    targets = {t.level: t for t in lod_targets(lod0_triangles, profile)}
    measured = {m.level: m for m in levels}
    problems = []
    for level in sorted(targets.keys() - measured.keys()):
        problems.append(f"LOD{level} is missing")
    for level in sorted(measured.keys() - targets.keys()):
        problems.append(f"LOD{level} was not asked for")

    previous = lod0_triangles
    for level in sorted(measured):
        m = measured[level]
        if m.triangles >= previous:
            problems.append(f"LOD{level} has {m.triangles} triangles, not fewer than the level above ({previous})")
        previous = m.triangles
        outside, inside = _drift(lod0, m)
        if outside > LEVEL_GROWTH:
            problems.append(f"LOD{level} reaches {outside:.1%} of the size outside LOD0's box")
        if inside > LEVEL_SHRINK:
            problems.append(f"LOD{level} has lost {inside:.1%} of the size at one side, more than {LEVEL_SHRINK:.0%}")
        target = targets.get(level)
        if target is None:
            continue
        error = abs(m.triangles - target.triangles) / target.triangles
        if error > TRIANGLE_TOLERANCE:
            problems.append(
                f"LOD{level} has {m.triangles} triangles, {error:.0%} from its target of {target.triangles}"
            )
        if m.texture_size != target.texture_size:
            problems.append(f"LOD{level}'s textures are {m.texture_size} px, not {target.texture_size} px")

    return ClauseResult(
        "D4", "LOD chain complete, decreasing and in place", HARD, not problems,
        {
            "lod0_triangles": lod0_triangles,
            "lods": list(profile.lods),
            "expected": [
                {"level": t.level, "triangles": t.triangles, "texture_px": t.texture_size}
                for t in targets.values()
            ],
            "measured": [_measured(lod0, m) for m in sorted(levels, key=lambda m: m.level)],
            "tolerance": TRIANGLE_TOLERANCE,
            "growth_allowed": LEVEL_GROWTH,
            "shrink_allowed": LEVEL_SHRINK,
            "problems": problems,
        },
    )


def _measured(lod0: Level, level: Level) -> dict:
    outside, inside = _drift(lod0, level)
    return {
        "level": level.level, "triangles": level.triangles, "texture_px": level.texture_size,
        "outside": round(outside, 4), "inside": round(inside, 4),
    }


def _drift(lod0: Level, level: Level) -> tuple[float, float]:
    """How far a level's box reaches outside LOD0's, and how far in its sides
    have moved, at the worst side, as shares of LOD0's longest side."""
    low0, high0 = np.array(lod0.low), np.array(lod0.high)
    low, high = np.array(level.low), np.array(level.high)
    size = float((high0 - low0).max()) or 1.0
    outside = max(float((low0 - low).max()), float((high - high0).max()), 0.0)
    inside = max(float((low - low0).max()), float((high0 - high).max()), 0.0)
    return outside / size, inside / size
