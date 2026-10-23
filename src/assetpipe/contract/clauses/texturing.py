"""Group E: texturing.

E1/E2 judge the texture UVs (TEXCOORD_0), E3 the material's maps, E4 the
lightmap UVs (TEXCOORD_1), E5 how much of the texture the UVs actually use. Normalize bakes every asset onto fresh UVs, so a
failure here is a normalize bug, never the generator's.

UV islands are found on the vertices as stored: glTF splits a vertex at every
UV seam, so triangles sharing a stored vertex are exactly the triangles that
touch in UV space.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from assetpipe.contract.asset import LoadedAsset
from assetpipe.contract.profile import Profile
from assetpipe.contract.report import HARD, WARNING, ClauseResult

UV_EPSILON = 1e-6
# E2 draws every UV triangle onto a grid this many texels square.
OVERLAP_RESOLUTION = 1024
# Texels claimed by two different islands, as a share of all covered texels.
# Absorbs islands that merely touch; a real overlap claims far more. Chosen,
# not derived: the golden meshes are what keep it honest.
OVERLAP_LIMIT = 0.001
# E5 warns when the texture UVs cover less of the square than this. Fixture
# assets sit near 46% and real generator meshes near 30%; the 0.3% that first
# shipped from TRELLIS.2 output (decision 0003) is what it exists to catch.
MIN_TEXTURE_USE = 0.10

# F4: what every shipped material carries. The same for every asset, so it
# lives here and not in the profiles.
REQUIRED_MAPS = (
    ("base_color", ("pbrMetallicRoughness", "baseColorTexture")),
    ("metallic_roughness", ("pbrMetallicRoughness", "metallicRoughnessTexture")),
    ("normal", ("normalTexture",)),
)


def e1_uvs_in_unit_square(asset: LoadedAsset, profile: Profile, expect) -> ClauseResult:
    if asset.uv is None:
        return ClauseResult("E1", "UVs within 0-1", HARD, False, {"reason": "no UV coordinates"})
    inside, detail = _within_unit_square(asset.uv)
    return ClauseResult("E1", "UVs within 0-1", HARD, inside, detail)


def e2_no_overlapping_islands(asset: LoadedAsset, profile: Profile, expect) -> ClauseResult:
    """Two islands sharing texture space means painting one paints the other.

    Overlap within a single island (a folded UV) is not detected here.
    """
    if asset.uv is None:
        return ClauseResult("E2", "no overlapping UV islands", HARD, False, {"reason": "no UV coordinates"})
    detail = overlap_detail(asset.uv, asset.faces)
    return ClauseResult(
        "E2", "no overlapping UV islands", HARD, detail["overlap_share"] <= OVERLAP_LIMIT, detail
    )


def e3_required_maps(asset: LoadedAsset, profile: Profile, expect) -> ClauseResult:
    return required_maps_clause(asset.gltf)


def required_maps_clause(gltf: dict[str, Any]) -> ClauseResult:
    """Every material in use has every required map, embedded in the file.

    Reads the glTF JSON only, so optimize can re-run it on packed output whose
    mesh data is quantized.
    """
    missing = _missing_maps(gltf)
    return ClauseResult(
        "E3", "required PBR maps present", HARD, not missing,
        {"required": [name for name, _ in REQUIRED_MAPS], "missing": missing},
    )


def e4_lightmap_uvs(asset: LoadedAsset, profile: Profile, expect) -> ClauseResult:
    """A second UV set for baked lighting: present, inside 0-1, not overlapping."""
    title = "lightmap UVs present (TEXCOORD_1)"
    if asset.lightmap_uv is None:
        return ClauseResult("E4", title, WARNING, False, {"reason": "no TEXCOORD_1"})
    inside, bounds = _within_unit_square(asset.lightmap_uv)
    overlap = overlap_detail(asset.lightmap_uv, asset.lightmap_faces)
    passed = inside and overlap["overlap_share"] <= OVERLAP_LIMIT
    return ClauseResult("E4", title, WARNING, passed, {**bounds, **overlap})


def overlap_detail(uv: np.ndarray, faces: np.ndarray) -> dict[str, Any]:
    """How much texture space distinct islands share, drawn on a texel grid."""
    islands = _island_of_each_face(len(uv), faces)
    owner = np.full((OVERLAP_RESOLUTION, OVERLAP_RESOLUTION), -1, dtype=np.int64)
    overlap = np.zeros_like(owner, dtype=bool)
    texels = uv[faces] * OVERLAP_RESOLUTION  # (m, 3, 2)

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
    return {
        "islands": int(islands.max() + 1) if len(islands) else 0,
        "overlapping_texels": shared, "covered_texels": covered_count,
        "overlap_share": round(share, 6), "limit": OVERLAP_LIMIT,
        "resolution": OVERLAP_RESOLUTION,
    }


def _within_unit_square(uv: np.ndarray) -> tuple[bool, dict[str, Any]]:
    low, high = uv.min(axis=0), uv.max(axis=0)
    inside = bool(low.min() >= -UV_EPSILON and high.max() <= 1 + UV_EPSILON)
    return inside, {
        "min": [round(float(v), 6) for v in low], "max": [round(float(v), 6) for v in high],
    }


def _missing_maps(gltf: dict[str, Any]) -> dict[str, list[str]]:
    """Per material in use (by name or index): the required maps it lacks."""
    materials = gltf.get("materials", [])
    textures = gltf.get("textures", [])
    images = gltf.get("images", [])
    missing: dict[str, list[str]] = {}

    used = set()
    for mesh in gltf.get("meshes", []):
        for primitive in mesh["primitives"]:
            used.add(primitive.get("material"))  # None: no material at all
    if not used:
        # Nothing to judge is not a pass: an unreadable file reads as empty.
        return {"(no mesh)": [name for name, _ in REQUIRED_MAPS]}
    for index in sorted(used, key=lambda i: -1 if i is None else i):
        if index is None:
            missing["(no material)"] = [name for name, _ in REQUIRED_MAPS]
            continue
        material = materials[index]
        label = material.get("name") or f"material {index}"
        for name, path in REQUIRED_MAPS:
            ref: Any = material
            for key in path:
                ref = ref.get(key, {}) if isinstance(ref, dict) else {}
            if not _embedded_texture(ref.get("index"), textures, images):
                missing.setdefault(label, []).append(name)
    return missing


def _embedded_texture(index: int | None, textures: list, images: list) -> bool:
    """The texture exists and its image travels inside the file."""
    if index is None or not 0 <= index < len(textures):
        return False
    source = textures[index].get("source")
    return source is not None and 0 <= source < len(images) and "bufferView" in images[source]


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


def e5_texture_space_used(asset: LoadedAsset, profile: Profile, expect) -> ClauseResult:
    """The texture UVs cover a fair share of the square.

    A warning: a mesh whose islands use a sliver of the texture still has
    every map and no overlap (E2, E3 pass), but its bake is blurry. Measured
    on the same texel grid as E2.
    """
    title = "texture space used"
    if asset.uv is None:
        return ClauseResult("E5", title, WARNING, False, {"reason": "no UV coordinates"})
    covered = overlap_detail(asset.uv, asset.faces)["covered_texels"]
    share = covered / OVERLAP_RESOLUTION**2
    return ClauseResult(
        "E5", title, WARNING, share >= MIN_TEXTURE_USE,
        {"used_share": round(share, 4), "minimum": MIN_TEXTURE_USE, "resolution": OVERLAP_RESOLUTION},
    )


CLAUSES = (
    e1_uvs_in_unit_square, e2_no_overlapping_islands, e3_required_maps, e4_lightmap_uvs,
    e5_texture_space_used,
)
