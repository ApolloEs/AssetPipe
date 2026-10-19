"""Group E: texturing. E1 and E2 in Phase 1; E3 (PBR maps, F4) and E4
(lightmap UVs, F7) stay open until those decisions are made.

UV islands are found on the vertices as stored: glTF splits a vertex at every
UV seam, so triangles sharing a stored vertex are exactly the triangles that
touch in UV space.
"""

from __future__ import annotations

import numpy as np

from assetpipe.contract.asset import LoadedAsset
from assetpipe.contract.profile import Profile
from assetpipe.contract.report import HARD, ClauseResult

UV_EPSILON = 1e-6
# E2 draws every UV triangle onto a grid this many texels square.
OVERLAP_RESOLUTION = 1024
# Texels claimed by two different islands, as a share of all covered texels.
# Absorbs islands that merely touch; a real overlap claims far more. Chosen,
# not derived: the golden meshes are what keep it honest.
OVERLAP_LIMIT = 0.001


def e1_uvs_in_unit_square(asset: LoadedAsset, profile: Profile, expect) -> ClauseResult:
    if asset.uv is None:
        return ClauseResult("E1", "UVs within 0-1", HARD, False, {"reason": "no UV coordinates"})
    low, high = asset.uv.min(axis=0), asset.uv.max(axis=0)
    inside = bool(low.min() >= -UV_EPSILON and high.max() <= 1 + UV_EPSILON)
    return ClauseResult(
        "E1", "UVs within 0-1", HARD, inside,
        {"min": [round(float(v), 6) for v in low], "max": [round(float(v), 6) for v in high]},
    )


def e2_no_overlapping_islands(asset: LoadedAsset, profile: Profile, expect) -> ClauseResult:
    """Two islands sharing texture space means painting one paints the other.

    Overlap within a single island (a folded UV) is not detected here.
    """
    if asset.uv is None:
        return ClauseResult("E2", "no overlapping UV islands", HARD, False, {"reason": "no UV coordinates"})

    islands = _island_of_each_face(len(asset.uv), asset.faces)
    owner = np.full((OVERLAP_RESOLUTION, OVERLAP_RESOLUTION), -1, dtype=np.int64)
    overlap = np.zeros_like(owner, dtype=bool)
    texels = asset.uv[asset.faces] * OVERLAP_RESOLUTION  # (m, 3, 2)

    for triangle, island in zip(texels, islands):
        covered = _covered_texels(triangle)
        if covered is None:
            continue
        rows, cols = covered
        current = owner[rows, cols]
        overlap[rows, cols] |= (current >= 0) & (current != island)
        owner[rows, cols] = np.where(current < 0, island, current)

    covered_count = int((owner >= 0).sum())
    shared = int(overlap.sum())
    share = shared / covered_count if covered_count else 0.0
    return ClauseResult(
        "E2", "no overlapping UV islands", HARD, share <= OVERLAP_LIMIT,
        {"islands": int(islands.max() + 1) if len(islands) else 0,
         "overlapping_texels": shared, "covered_texels": covered_count,
         "overlap_share": round(share, 6), "limit": OVERLAP_LIMIT,
         "resolution": OVERLAP_RESOLUTION},
    )


def _island_of_each_face(vertex_count: int, faces: np.ndarray) -> np.ndarray:
    """Label each face with its island: faces joined through shared stored vertices."""
    parent = np.arange(vertex_count)

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for a, b, c in faces:
        for x, y in ((a, b), (b, c)):
            root_x, root_y = find(x), find(y)
            if root_x != root_y:
                parent[root_x] = root_y
    roots = np.array([find(int(f[0])) for f in faces])
    _, labels = np.unique(roots, return_inverse=True)
    return labels


def _covered_texels(triangle: np.ndarray) -> tuple[np.ndarray, np.ndarray] | None:
    """Texels whose centres lie inside one UV triangle (given in texel units)."""
    (x0, y0), (x1, y1), (x2, y2) = triangle
    area = (x1 - x0) * (y2 - y0) - (x2 - x0) * (y1 - y0)
    if abs(area) < 1e-12:
        return None
    left = max(int(np.floor(min(x0, x1, x2))), 0)
    right = min(int(np.ceil(max(x0, x1, x2))), OVERLAP_RESOLUTION - 1)
    top = max(int(np.floor(min(y0, y1, y2))), 0)
    bottom = min(int(np.ceil(max(y0, y1, y2))), OVERLAP_RESOLUTION - 1)
    if left > right or top > bottom:
        return None
    xs, ys = np.meshgrid(np.arange(left, right + 1) + 0.5, np.arange(top, bottom + 1) + 0.5)
    # Barycentric weights; all three non-negative means inside.
    w0 = ((x1 - xs) * (y2 - ys) - (x2 - xs) * (y1 - ys)) / area
    w1 = ((x2 - xs) * (y0 - ys) - (x0 - xs) * (y2 - ys)) / area
    w2 = 1.0 - w0 - w1
    inside = (w0 >= 0) & (w1 >= 0) & (w2 >= 0)
    if not inside.any():
        return None
    return ys[inside].astype(np.int64), xs[inside].astype(np.int64)


CLAUSES = (e1_uvs_in_unit_square, e2_no_overlapping_islands)
