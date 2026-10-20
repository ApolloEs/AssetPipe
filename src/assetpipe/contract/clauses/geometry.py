"""Group C: geometry health. Judged on the welded surface (see contract.asset),
except C3, which is about the vertices as stored.

Edges are counted on triangles whose three corners are distinct points; a
triangle with a repeated corner is C2's business and would otherwise add
nonsense edges from a point to itself.
"""

from __future__ import annotations

import numpy as np

from assetpipe.contract.asset import LoadedAsset
from assetpipe.contract.profile import Profile
from assetpipe.contract.report import HARD, WARNING, ClauseResult

# A triangle smaller than this share of (longest side)^2 has no area worth
# rendering: on a 1.8 m prop, about 3 square micrometres.
DEGENERATE_AREA_SHARE = 1e-12


def _proper_faces(faces: np.ndarray) -> np.ndarray:
    distinct = (faces[:, 0] != faces[:, 1]) & (faces[:, 1] != faces[:, 2]) & (faces[:, 0] != faces[:, 2])
    return faces[distinct]


def _directed_edges(faces: np.ndarray) -> np.ndarray:
    return np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]])


def _edge_counts(faces: np.ndarray) -> np.ndarray:
    """How many triangles share each undirected edge."""
    _, counts = np.unique(np.sort(_directed_edges(faces), axis=1), axis=0, return_counts=True)
    return counts


def c1_manifold(asset: LoadedAsset, profile: Profile, expect) -> ClauseResult:
    """No edge is shared by more than two triangles (stacked faces, fins).

    An edge used only once is a hole, not a manifold failure: that is C5.
    """
    counts = _edge_counts(_proper_faces(asset.welded.faces))
    shared_by_more = int((counts > 2).sum())
    return ClauseResult(
        "C1", "manifold", HARD, shared_by_more == 0,
        {"edges_shared_by_3_or_more": shared_by_more},
    )


def c2_no_degenerate_faces(asset: LoadedAsset, profile: Profile, expect) -> ClauseResult:
    triangles = asset.vertices[asset.faces]
    areas = 0.5 * np.linalg.norm(
        np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0]), axis=1
    )
    floor = DEGENERATE_AREA_SHARE * float(asset.extent.max()) ** 2
    welded = asset.welded.faces
    collapsed = (welded[:, 0] == welded[:, 1]) | (welded[:, 1] == welded[:, 2]) | (welded[:, 0] == welded[:, 2])
    degenerate = int(((areas <= floor) | collapsed).sum())
    return ClauseResult(
        "C2", "no degenerate (zero-area) faces", HARD, degenerate == 0,
        {"degenerate_faces": degenerate, "area_floor_m2": floor},
    )


def c3_no_duplicate_vertices(asset: LoadedAsset, profile: Profile, expect) -> ClauseResult:
    """Two vertices are duplicates only if every stored attribute is identical.

    glTF must repeat a position wherever any attribute differs (every UV
    seam, lightmap seam, tangent change), so position alone would fail every
    textured asset. Compared exactly, as stored: an unmerged copy is
    bit-identical, while vertices whose normals differ in the fifth decimal
    are genuinely distinct.

    The attributes read from the glTF itself (lightmap UVs, tangents) join
    only when they line up with trimesh's vertices one for one.
    """
    named = [
        ("position", asset.vertices), ("normal", asset.normals), ("uv", asset.uv),
        ("lightmap_uv", asset.lightmap_uv), ("tangent", asset.tangents),
    ]
    compared = [(name, values) for name, values in named
                if values is not None and len(values) == len(asset.vertices)]
    rows = np.hstack([values for _, values in compared])
    duplicates = len(rows) - len(np.unique(rows, axis=0))
    return ClauseResult(
        "C3", "no duplicate vertices", HARD, duplicates == 0,
        {"duplicate_vertices": int(duplicates), "compared": [name for name, _ in compared]},
    )


def c4_normals_outward(asset: LoadedAsset, profile: Profile, expect) -> ClauseResult:
    """Neighbouring triangles agree on winding, and the winding faces outward.

    Two triangles sharing an edge must walk it in opposite directions; the
    same direction twice means one of them is flipped. Outward: the signed
    volume is positive (exact for closed meshes, a strong signal otherwise).
    """
    faces = _proper_faces(asset.welded.faces)
    _, directed_counts = np.unique(_directed_edges(faces), axis=0, return_counts=True)
    flipped_edges = int((directed_counts > 1).sum())
    v = asset.welded.vertices[faces]
    signed_volume = float(np.einsum("ij,ij->i", v[:, 0], np.cross(v[:, 1], v[:, 2])).sum() / 6.0)
    return ClauseResult(
        "C4", "normals face outward", HARD, flipped_edges == 0 and signed_volume > 0,
        {"inconsistently_wound_edges": flipped_edges, "signed_volume_m3": round(signed_volume, 9)},
    )


def c5_watertight(asset: LoadedAsset, profile: Profile, expect) -> ClauseResult:
    """A warning, not a failure (spec 9.1): a small hole is invisible in a game prop."""
    open_edges = int((_edge_counts(_proper_faces(asset.welded.faces)) == 1).sum())
    return ClauseResult("C5", "watertight", WARNING, open_edges == 0, {"open_edges": open_edges})


def c6_single_component(asset: LoadedAsset, profile: Profile, expect) -> ClauseResult:
    """Single mode expects one connected piece. Wheels on axles often are not."""
    components = _component_count(asset.welded.vertices.shape[0], _proper_faces(asset.welded.faces))
    return ClauseResult(
        "C6", "single connected component", WARNING, components == 1, {"components": components}
    )


def _component_count(vertex_count: int, faces: np.ndarray) -> int:
    """Pieces connected through shared vertices (union-find, path halving)."""
    parent = np.arange(vertex_count)

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for a, b in np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]]]):
        root_a, root_b = find(a), find(b)
        if root_a != root_b:
            parent[root_a] = root_b
    used = np.unique(faces)
    return len({find(int(i)) for i in used})


CLAUSES = (
    c1_manifold,
    c2_no_degenerate_faces,
    c3_no_duplicate_vertices,
    c4_normals_outward,
    c5_watertight,
    c6_single_component,
)
