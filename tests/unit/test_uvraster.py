"""gpu/uvraster.py, the PyTorch stand-in for nvdiffrast in o-voxel's GLB export.

It needs torch, which only the GPU environment has, so here it is skipped. It
runs on the CPU inside the GPU image:

    docker run --rm -v <repo>:/repo <GPU_IMAGE> bash -c \
      "pip install -q pytest && cd /repo && python -m pytest -p no:cacheprovider tests/unit/test_uvraster.py"
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")

spec = importlib.util.spec_from_file_location("uvraster", Path(__file__).parents[2] / "gpu" / "uvraster.py")
uvraster = importlib.util.module_from_spec(spec)
spec.loader.exec_module(uvraster)


def clip(uv: torch.Tensor) -> torch.Tensor:
    """UVs as o-voxel's to_glb hands them over: clip space, z = 0, w = 1."""
    return torch.cat([uv * 2 - 1, torch.zeros_like(uv[:, :1]), torch.ones_like(uv[:, :1])], -1)[None]


def rasterize(uv, tri, size, **kwargs) -> torch.Tensor:
    uv, tri = torch.as_tensor(uv, dtype=torch.float64), torch.as_tensor(tri, dtype=torch.int32)
    rast, db = uvraster.rasterize(uvraster.RasterizeCudaContext(), clip(uv), tri, resolution=[size, size], **kwargs)
    assert db is None
    return rast


def reference(uv: np.ndarray, tri: np.ndarray, size: int) -> np.ndarray:
    """Texel by texel, every triangle: the id + 1 of the highest covering its centre,
    with the vertices snapped to 1/16 texel as nvdiffrast snaps them."""
    half = size * 8
    snapped = np.round((uv * 2 - 1) * half).astype(np.int64) + half  # subpixels; ties to even
    centre = (np.stack(np.meshgrid(np.arange(size), np.arange(size)), -1) * 16 + 8).reshape(-1, 2)
    winner = np.zeros(len(centre), dtype=np.int64)

    def cross(u, v):
        return u[..., 0] * v[..., 1] - u[..., 1] * v[..., 0]

    for f, (i, j, k) in enumerate(tri):
        a, b, c = snapped[i], snapped[j], snapped[k]
        sign = np.sign(cross(b - a, c - a))
        if sign == 0:
            continue
        inside = np.ones(len(centre), dtype=bool)
        for u, v in ((a, b), (b, c), (c, a)):
            side = cross(v - u, centre - u) * sign
            dx, dy = (v - u) * sign  # walked counter-clockwise
            tie_ok = not (dy > 0 or (dy == 0 and dx < 0))
            inside &= (side > 0) | ((side == 0) & tie_ok)
        winner[inside] = f + 1
    return winner.reshape(size, size)


def test_vertices_snap_to_a_sixteenth_of_a_texel() -> None:
    # The centre of texel 2 is at 2.5; an edge 1/50 texel right of it snaps onto
    # it, and a left edge (walked down) keeps the centres on it
    edge = (2.5 + 0.02) / 8
    covered = rasterize([[edge, 1], [edge, 0], [1, 0]], [[0, 1, 2]], 8)[0, 0, :, 3] > 0
    assert covered.tolist() == [False, False, True, True, True, True, True, True]


def test_a_centre_on_an_edge_goes_to_one_side_by_the_tie_rule() -> None:
    e = 2.5 / 8  # an upright edge through the centres of column 2
    uv = [[0, 0], [e, 0], [e, 1], [1, 0]]
    left = rasterize(uv, [[0, 1, 2]], 8)[0, ..., 3] > 0  # the edge is its right one, walked up
    right = rasterize(uv, [[2, 1, 3]], 8)[0, ..., 3] > 0  # its left one, walked down
    assert not left[:, 2].any() and right[:, 2].any()
    assert not (left & right).any()


def test_a_quad_covers_every_texel_once_with_valid_weights() -> None:
    uv = [[0, 0], [1, 0], [1, 1], [0, 1]]
    rast = rasterize(uv, [[0, 1, 2], [0, 2, 3]], 8)
    face = rast[0, ..., 3]
    assert set(face.unique().tolist()) == {1.0, 2.0}
    b0, b1 = rast[0, ..., 0], rast[0, ..., 1]
    assert (b0 >= 0).all() and (b1 >= 0).all() and (b0 + b1 <= 1 + 1e-6).all()
    assert (rast[0, ..., 2] == 0).all()
    # The diagonal runs through the centres of (row, col) = (i, i): the tie rule
    # gives them to the lower-right triangle, whose diagonal is walked down
    assert (face.diagonal() == 1).all()


def test_row_zero_is_v_zero() -> None:
    rast = rasterize([[0, 0], [1, 0], [0.5, 0.3]], [[0, 1, 2]], 8)
    rows = rast[0, ..., 3].nonzero()[:, 0]
    assert rows.min() == 0 and rows.max() <= 2  # v < 0.3 is rows 0-2 of 8


def test_the_weights_are_those_of_vertices_0_and_1_as_in_nvdiffrast() -> None:
    uv = torch.tensor([[0.1, 0.1], [0.9, 0.2], [0.3, 0.8]], dtype=torch.float64)
    tri = torch.tensor([[0, 1, 2]], dtype=torch.int32)
    rast = rasterize(uv, tri, 16)
    one_hot, _ = uvraster.interpolate(torch.eye(3, dtype=torch.float32)[None], rast, tri)
    covered = rast[0, ..., 3] > 0
    assert torch.allclose(one_hot[0, ..., 0][covered], rast[0, ..., 0][covered])
    assert torch.allclose(one_hot[0, ..., 1][covered], rast[0, ..., 1][covered])
    # Interpolating the UVs themselves lands on each texel's centre, give or take the snap
    at, _ = uvraster.interpolate(uv.float()[None], rast, tri)
    rows, cols = covered.nonzero().unbind(1)
    centres = torch.stack([cols, rows], 1).float() + 0.5
    assert torch.allclose(at[0][covered] * 16, centres, atol=1 / 16)
    assert (at[0][~covered] == 0).all()


def test_winding_does_not_matter() -> None:
    uv = [[0.1, 0.1], [0.9, 0.2], [0.3, 0.8]]
    forward = rasterize(uv, [[0, 1, 2]], 16)[0, ..., 3] > 0
    backward = rasterize(uv, [[0, 2, 1]], 16)[0, ..., 3] > 0
    assert forward.any() and torch.equal(forward, backward)


def test_it_matches_a_texel_by_texel_reference() -> None:
    generator = np.random.default_rng(7)
    uv = generator.uniform(-0.1, 1.1, size=(90, 2))  # some off the square
    tri = generator.integers(0, 90, size=(60, 3))
    tri[0] = [4, 4, 5]  # degenerate
    uv[10:13] = [[0.2, 0.2], [0.2000001, 0.2], [0.2, 0.9]]  # a sliver
    tri[1] = [10, 11, 12]
    rast = rasterize(uv, tri, 32)
    assert np.array_equal(rast[0, ..., 3].long().numpy(), reference(uv, tri, 32))


def test_chunks_change_nothing() -> None:
    generator = np.random.default_rng(3)
    uv = generator.uniform(0, 1, size=(200, 2))
    tri = generator.integers(0, 200, size=(150, 3))
    whole = rasterize(uv, tri, 64)
    chunked = rasterize(uv, tri, 64, max_candidates=50)  # smaller than most boxes
    assert torch.equal(whole, chunked)


def test_an_empty_mesh_covers_nothing() -> None:
    tri = torch.zeros((0, 3), dtype=torch.int32)
    rast = rasterize(np.zeros((0, 2)), tri, 8)
    assert rast.shape == (1, 8, 8, 4) and (rast == 0).all()
    out, _ = uvraster.interpolate(torch.zeros((1, 0, 3)), rast, tri)
    assert out.shape == (1, 8, 8, 3) and (out == 0).all()


def test_a_batch_of_layouts_is_refused() -> None:
    with pytest.raises(ValueError, match="one layout"):
        uvraster.rasterize(None, torch.zeros((2, 3, 4)), torch.zeros((1, 3), dtype=torch.int32), [8, 8])
