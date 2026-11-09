"""One texture detail for a whole kit: each part's texture sized to its size.

A profile bakes one texture size whatever the asset's size, so a kit's small
strut would get as many pixels as its hull: one looks sharp beside the other's
blur. Instead the kit picks one density, in pixels per metre of a part's
longest side (the median of what its parts' profiles would give them), and
each part's texture is the power of two nearest that density times its size.

Kept within what the part's profile allows: at most max_texture_size (D2),
and large enough that every LOD level, halved each time, keeps at least
MIN_LOD_TEXTURE_SIZE pixels (as the profile itself is checked).
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from statistics import median

from assetpipe.contract.profile import MIN_LOD_TEXTURE_SIZE, Profile


def kit_density(parts: Sequence[tuple[Profile, float]]) -> float:
    """Pixels per metre for the kit: the median of texture_size / size over its parts."""
    if not parts:
        raise ValueError("a kit needs at least one part")
    return median(profile.texture_size / size for profile, size in parts)


def kit_texture_size(profile: Profile, size_m: float, density: float) -> int:
    """This part's texture side: a power of two near density x size, within the profile's limits."""
    wanted = density * size_m
    side = 2 ** round(math.log2(wanted)) if wanted > 0 else profile.texture_size
    floor = MIN_LOD_TEXTURE_SIZE << (len(profile.lods) - 1)
    return max(floor, min(side, profile.max_texture_size))
