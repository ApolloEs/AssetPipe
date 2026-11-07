"""Where a handheld item is held: the grip band (decision 0014).

A handheld item stands upright, handle down. Its grip is found as the
narrowest stretch of its lower part:

1. Cut the item across "up" at GRIP_BANDS evenly spaced heights. Each cut's
   width is the widest side of the cross-section's bounding box, from where
   the cut crosses the mesh's edges: a decimated handle has no vertices
   along its shaft, so vertices alone would see nothing there.
2. Score each cut by the widest of itself and its two neighbours. A handle
   is narrow over several cuts in a row; a rounded pommel narrows only at
   its very tip, where its neighbour is already wide.
3. In the lower GRIP_LOWER_SHARE of the item, the best-scored cut is the
   grip's centre. The band runs on up and down while cuts stay within
   GRIP_RUN_SLACK of its width.

The grip point is the middle of the band, at the centre of its
cross-section. There is a clear handle (grip_found) when the band's score
is at most GRIP_CLEAR_RATIO of the widest cut and the band spans at least
GRIP_MIN_BANDS cuts: a ball or a cup narrows only at its rounded bottom, and
a cup is as wide low as high. Without one, normalize falls back to the base,
and A1g says so.

blender/normalize.py carries a copy of grip_band (it cannot import this
package); tests/unit/test_grip.py runs both on the same meshes.
Plain numpy: no bpy, no trimesh.
"""

from __future__ import annotations

import numpy as np

GRIP_BANDS = 32
GRIP_LOWER_SHARE = 0.6
GRIP_RUN_SLACK = 1.25
GRIP_CLEAR_RATIO = 0.7
GRIP_MIN_BANDS = 3  # about a tenth of the item's height


def edges_of(faces: np.ndarray) -> np.ndarray:
    """The unique edges of a triangle list, as (k, 2) vertex index pairs."""
    faces = np.asarray(faces, dtype=np.int64).reshape(-1, 3)
    pairs = np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]])
    return np.unique(np.sort(pairs, axis=1), axis=0)


def grip_band(vertices, edges, up_index: int, up_sign: float) -> dict | None:
    """The grip band of an upright item, or None for a mesh with no height.

    up_index and up_sign name the up axis (1, +1.0 for +Y). Heights are along
    up; "centre" is the cross-section's centre on the other two axes, in
    index order. Every number is in the mesh's own units.
    """
    v = np.asarray(vertices, dtype=np.float64).reshape(-1, 3)
    e = np.asarray(edges, dtype=np.int64).reshape(-1, 2)
    if len(v) == 0 or len(e) == 0:
        return None
    across = [i for i in range(3) if i != up_index]
    h = up_sign * v[:, up_index]
    low, high = float(h.min()), float(h.max())
    span = high - low
    if span <= 0:
        return None
    step = span / GRIP_BANDS
    ha, hb = h[e[:, 0]], h[e[:, 1]]
    pa, pb = v[e[:, 0]][:, across], v[e[:, 1]][:, across]

    def section(z: float):
        """The cross-section's bounding box at height z: (low corner, high corner), or None."""
        crossing = ((ha - z) * (hb - z) <= 0) & (ha != hb)
        if not crossing.any():
            return None
        t = (z - ha[crossing]) / (hb[crossing] - ha[crossing])
        points = pa[crossing] + t[:, None] * (pb[crossing] - pa[crossing])
        return points.min(axis=0), points.max(axis=0)

    widths = np.full(GRIP_BANDS, np.inf)
    for k in range(GRIP_BANDS):
        box = section(low + (k + 0.5) * step)
        if box is not None:
            widths[k] = float((box[1] - box[0]).max())
    finite = widths[np.isfinite(widths)]
    if len(finite) == 0:
        return None
    widest = float(finite.max())
    scores = np.array([widths[max(0, k - 1) : k + 2].max() for k in range(GRIP_BANDS)])

    lower = max(1, int(GRIP_LOWER_SHARE * GRIP_BANDS))
    best = int(np.argmin(scores[:lower]))
    narrowest = float(scores[best])
    start = end = best
    limit = GRIP_RUN_SLACK * narrowest
    while start > 0 and widths[start - 1] <= limit:
        start -= 1
    while end + 1 < lower and widths[end + 1] <= limit:
        end += 1

    band_low, band_high = low + start * step, low + (end + 1) * step
    height = (band_low + band_high) / 2
    box = section(height) or section(low + (best + 0.5) * step)
    centre = (box[0] + box[1]) / 2 if box is not None else np.zeros(2)
    return {
        "low": band_low,
        "high": band_high,
        "height": height,
        "centre": [float(c) for c in centre],
        "width": narrowest,
        "widest": widest,
        "ratio": narrowest / widest if widest > 0 else 1.0,
        "bands": end - start + 1,
        "step": step,
    }


def grip_found(band: dict | None) -> bool:
    """Whether a band is a clear handle, narrow and long enough to hold."""
    return band is not None and band["ratio"] <= GRIP_CLEAR_RATIO and band["bands"] >= GRIP_MIN_BANDS


def section_box(vertices, edges, up_index: int, up_sign: float, height: float):
    """The cross-section's bounding box at one height, on the two other axes; None if the cut misses."""
    v = np.asarray(vertices, dtype=np.float64).reshape(-1, 3)
    e = np.asarray(edges, dtype=np.int64).reshape(-1, 2)
    across = [i for i in range(3) if i != up_index]
    h = up_sign * v[:, up_index]
    ha, hb = h[e[:, 0]], h[e[:, 1]]
    crossing = ((ha - height) * (hb - height) <= 0) & (ha != hb)
    if not crossing.any():
        return None
    pa, pb = v[e[crossing, 0]][:, across], v[e[crossing, 1]][:, across]
    t = (height - ha[crossing]) / (hb[crossing] - ha[crossing])
    points = pa + t[:, None] * (pb - pa)
    return points.min(axis=0), points.max(axis=0)
