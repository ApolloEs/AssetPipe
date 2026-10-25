"""A UV rasterizer in plain PyTorch: what o-voxel's GLB export needed nvdiffrast for.

o_voxel.postprocess.to_glb bakes a texture by drawing the new mesh's UV layout
into the texel grid, then giving every covered texel a 3D position to sample
the voxels at. It did both with nvdiffrast, whose licence allows research and
evaluation only (decision 0005). This module answers the same two calls, with
nvdiffrast's conventions, so the patch to o-voxel is one import
(gpu/o-voxel-uvraster.patch; gpu/setup.sh copies this file in and applies it):

    rasterize(ctx, pos, tri, resolution) -> (rast, None)
    interpolate(attr, rast, tri)         -> (out, None)

Only what to_glb uses: one flat layout (z is ignored), no derivatives, no
antialiasing. Texel centres sit at i + 0.5, and row 0 is the bottom of clip
space (v = 0). rast holds (b0, b1, 0, triangle id + 1), b0 and b1 being the
weights of the triangle's first two vertices, and zeros where nothing covers
the texel. Where triangles share a texel (an edge through its centre, or
overlapping islands), the higher id wins.

Coverage follows nvdiffrast's CUDA rasterizer exactly: vertices snap to 1/16
of a texel, the test is in integers, and a centre right on an edge belongs to
one side only, by its tie rule. Without that, texels within a few hundredths
of a texel of an edge go the other way. The weights, like nvdiffrast's, come
from the vertices as given, not snapped.

Any device; the tests run it on the CPU (tests/unit/test_uvraster.py).
"""

from __future__ import annotations

import torch

# Vertices snap to 1/16 texel, as nvdiffrast's cudaraster does (CR_SUBPIXEL_LOG2 = 4)
SUBPIXELS = 16
# Texel candidates (each triangle's bounding box, packed) tested at once.
# About 100 bytes each while tested: 2^22 keeps it near 0.4 GB.
MAX_CANDIDATES = 1 << 22


class RasterizeCudaContext:
    """Stands in for nvdiffrast's context: there is nothing to hold."""

    def __init__(self, device=None) -> None:
        self.device = device


def rasterize(ctx, pos: torch.Tensor, tri: torch.Tensor, resolution, *,
              max_candidates: int = MAX_CANDIDATES) -> tuple[torch.Tensor, None]:
    """The texels whose centres lie inside each triangle.

    pos: (1, V, 4) clip-space positions; tri: (F, 3) vertex indices;
    resolution: (height, width). Returns ((1, height, width, 4), None).
    """
    if pos.dim() != 3 or pos.shape[0] != 1:
        raise ValueError(f"pos must be (1, V, 4), one layout; got {tuple(pos.shape)}")
    height, width = int(resolution[0]), int(resolution[1])
    xy = pos[0, :, :2] / pos[0, :, 3:]
    # Clip space to subpixels from the bottom-left corner, rounded as cudaraster
    # rounds (to nearest, ties to even): x = -1 is the left edge of column 0
    half = torch.tensor([width * SUBPIXELS // 2, height * SUBPIXELS // 2], device=xy.device)
    snapped = (torch.round(xy * half.to(xy.dtype)).long() + half)[tri.long()]  # (F, 3, 2)

    winner = _winners(snapped, height, width, max_candidates)
    rast = torch.zeros(height * width, 4, dtype=torch.float32, device=pos.device)
    hit = winner.nonzero().squeeze(1)
    face = winner[hit] - 1
    # Weights in texel units, unsnapped; texel i's centre is i + 0.5
    texel = (xy + 1) * 0.5 * torch.tensor([width, height], dtype=xy.dtype, device=xy.device)
    corners = texel[tri.long()[face]]
    centres = torch.stack([hit % width, hit // width], 1).to(xy.dtype) + 0.5
    b0, b1 = _barycentrics(corners, centres)
    rast[hit, 0] = b0.float()
    rast[hit, 1] = b1.float()
    rast[hit, 3] = (face + 1).float()
    return rast.view(1, height, width, 4), None


def interpolate(attr: torch.Tensor, rast: torch.Tensor, tri: torch.Tensor) -> tuple[torch.Tensor, None]:
    """Each covered texel's attribute, blended from its triangle's vertices; zeros elsewhere.

    attr: (1, V, C) or (V, C); rast: what rasterize returned. Returns ((1, H, W, C), None).
    """
    values = attr[0] if attr.dim() == 3 else attr
    if tri.shape[0] == 0:
        return torch.zeros(*rast.shape[:-1], values.shape[-1], dtype=values.dtype, device=values.device), None
    face = rast[..., 3].long() - 1
    covered = face >= 0
    corners = values[tri.long()[face.clamp(min=0)]]  # (1, H, W, 3, C)
    b0, b1 = rast[..., 0:1], rast[..., 1:2]
    out = b0 * corners[..., 0, :] + b1 * corners[..., 1, :] + (1 - b0 - b1) * corners[..., 2, :]
    return torch.where(covered[..., None], out, torch.zeros_like(out)), None


def _winners(corners: torch.Tensor, height: int, width: int, max_candidates: int) -> torch.Tensor:
    """Per texel (row-major), the id + 1 of the highest triangle covering its centre; 0 for none."""
    device = corners.device
    winner = torch.zeros(height * width, dtype=torch.long, device=device)
    if corners.shape[0] == 0:
        return winner
    limit = torch.tensor([width - 1, height - 1], device=device)
    # Texel i's centre is subpixel 16i + 8: the box is the texels whose centres fall in the bounds
    first = torch.div(corners.amin(1) - SUBPIXELS // 2 + SUBPIXELS - 1, SUBPIXELS, rounding_mode="floor").clamp(min=0)
    last = torch.minimum(torch.div(corners.amax(1) - SUBPIXELS // 2, SUBPIXELS, rounding_mode="floor"), limit)
    span = (last - first + 1).clamp(min=0)  # (F, 2): columns, rows
    a, b, c = corners.unbind(1)
    count = span[:, 0] * span[:, 1]
    count[_cross(b - a, c - a) == 0] = 0  # degenerate once snapped: covers nothing
    ends = count.cumsum(0)  # each triangle's candidates end here, packed

    ends_cpu = ends.cpu()
    start, faces = 0, corners.shape[0]
    while start < faces:
        base = int(ends_cpu[start - 1]) if start else 0
        stop = max(int(torch.searchsorted(ends_cpu, base + max_candidates, side="right")), start + 1)
        ids = torch.arange(start, stop, device=device).repeat_interleave(count[start:stop])
        if ids.numel():
            local = torch.arange(base, base + ids.numel(), device=device) - (ends[ids] - count[ids])
            cols = first[ids, 0] + local % span[ids, 0]
            rows = first[ids, 1] + local // span[ids, 0]
            inside = _inside(corners[ids], _centres(cols, rows))
            winner.scatter_reduce_(0, (rows * width + cols)[inside], ids[inside] + 1, reduce="amax")
        start = stop
    return winner


def _centres(cols: torch.Tensor, rows: torch.Tensor) -> torch.Tensor:
    """Texel centres in subpixels."""
    return torch.stack([cols, rows], 1) * SUBPIXELS + SUBPIXELS // 2


def _inside(corners: torch.Tensor, points: torch.Tensor) -> torch.Tensor:
    """Exact, in integer subpixels, either winding. A point on an edge is inside
    unless that edge, walked counter-clockwise, goes up, or goes left level:
    cudaraster's tie rule, so a centre on a shared edge belongs to one side."""
    a, b, c = corners.unbind(1)
    sign = torch.sign(_cross(b - a, c - a))
    inside = torch.ones(points.shape[0], dtype=torch.bool, device=points.device)
    for u, v in ((a, b), (b, c), (c, a)):
        side = _cross(v - u, points - u) * sign  # > 0 inside
        d = (v - u) * sign[:, None]
        tie_excluded = (d[:, 1] > 0) | ((d[:, 1] == 0) & (d[:, 0] < 0))
        inside &= (side > 0) | ((side == 0) & ~tie_excluded)
    return inside


def _barycentrics(corners: torch.Tensor, points: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """The weights of each triangle's first two vertices at each point (one point per triangle)."""
    a, b, c = corners.double().unbind(1)
    points = points.double()
    area = _cross(b - a, c - a)
    return _cross(c - b, points - b) / area, _cross(a - c, points - c) / area


def _cross(u: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    return u[:, 0] * v[:, 1] - u[:, 1] * v[:, 0]
