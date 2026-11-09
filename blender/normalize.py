"""Normalize a raw mesh to its contract profile. Runs inside Blender only:

    blender --background --factory-startup --python-exit-code 1 \
            --python blender/normalize.py -- job.json

Blender's Python cannot see the project's environment, so everything comes in
through job.json, written by stages/normalize.py:

    {
      "input":  "raw.glb",                 the mesh as the generator returned it
      "output_glb": "normalized.glb",      LOD0
      "output_fbx": "normalized.fbx",      every level, as one LOD group
      "output_lods": ["normalized_lod1.glb", ...],   optional: one per level after LOD0
      "min_level_triangles": 200,          optional: a level aimed under this is not made
      "gltfpack": "gltfpack.exe",          needed when there are levels: it simplifies them
      "result": "result.json",             written here on success
      "declared_size_meters": 1.8,         longest bounding-box side, in metres
      "up_axis": "+Z",                     where "up" points in the raw file (glTF axes)
      "front": "right",                    optional: the preview view showing the front;
                                           that side is turned to face the profile's forward
      "profile": {"up_axis": "+Y", "origin": "base_center", "max_triangles": 20000,
                  "lods": [1.0, 0.5, 0.25], ...},
      "diagnose": true,                    optional: topology after every operation, in result.json
      "kit": {                             optional: a kit part (step 10)
        "pivot": {"x": "mid", "y": "min", "z": "mid"},   where its origin goes, on its box
        "box_m": [3.0, 2.0, 0.25],         a grid part: the width, height and depth it fills
        "square_up_degrees": 5             a grid part turned this little is squared to the axes
      }
    }

A fixed list of operations, in order. Each fixes one generator defect; none
makes an aesthetic judgement. The validator checks the result independently.

The LOD chain (decision 0011): each cheaper level is LOD0 simplified further
by meshoptimizer (gltfpack, named in the job), then unwrapped and baked from
the full-detail source on its own, at half the texture of the level above.
Levels are never placed again, so they keep LOD0's origin and scale exactly
and nothing jumps when an engine switches.

Axes: job files speak glTF (Y up). Blender is Z up, and its glTF importer and
exporter convert between the two, so axes are mapped once, on the way in.
"""

from __future__ import annotations

import json
import math
import subprocess
import sys
import time
from contextlib import contextmanager
from pathlib import Path

import bmesh
import bpy
import numpy as np  # bundled with Blender
from mathutils import Matrix, Quaternion, Vector

MERGE_DISTANCE = 1e-6  # metres, after the raw file's unit-box scale
# The contract welds positions to this grid before judging topology (C1, C4,
# C5, C6): WELD_DECIMALS = 6 in src/assetpipe/contract/asset.py, which a test
# keeps equal. The final mesh must already agree with that weld.
CONTRACT_WELD_M = 1e-6
FLAT_AREA_SHARE = 1e-11  # faces below this share of size^2 are deleted (contract C2: 1e-12)
# A zero-thickness sheet (paper, canvas, a leaf) becomes a closed solid this
# thick, as a share of the mesh's longest side: 0.35 mm on a 35 cm typewriter.
SHEET_THICKNESS_SHARE = 1e-3
# How far apart the copies of a split edge are moved, as a share of the
# mesh's size: ten times the merge distance, still far below a texel.
SPLIT_NUDGE_SHARE = 1e-5
DECIMATE_MARGIN = 0.97  # aim a little under the budget: collapse is not exact
DECIMATE_PASSES = 12  # an upper bound; a pass that removes too little ends it
DECIMATE_MIN_PROGRESS = 0.01  # a pass removing under 1% of the faces counts as stalled
# Neighbouring faces whose normals point more than about 170 degrees apart: a fold
FOLD_DOT = -0.985
# How far meshoptimizer may move a cheaper level's surface, as a share of the
# mesh's size. Its default of 1% stopped props' LOD2 at up to 1.9x its target;
# at 5% all 14 real meshes landed within 5% of every target.
SIMPLIFY_ERROR = 0.05
# A level that lands further than this from its target is simplified again
# (make_level says why), at most this many times.
SIMPLIFY_CLOSE = 0.05
SIMPLIFY_TRIES = 4
# Faces more than this far from an island's direction start a new island. At
# 66 degrees a real generator's crumpled detail (a typewriter's keys) curled
# back over itself inside one island: 0.25% of the texels overlapped (E2).
# At 45 it was 0.035%, with the same texture coverage.
UV_ANGLE_LIMIT = math.radians(45.0)
# Gaps between UV islands, in pixels of the texture they are packed for. A
# margin given as a share of UV space (Smart UV Project's own) is paid once
# per island: on a real generator's mesh, with thousands of islands, it ate
# the texture and left the islands 0.3% of it.
UV_GAP_PX = 2  # the bake bleeds colour 16 px into empty space, so 2 px never shows a seam
LIGHTMAP_GAP_PX = 2  # at LIGHTMAP_SIZE; 3 px already overflowed on a 7,000-island mesh
LIGHTMAP_SIZE = 512  # the lightmap resolution the gaps are measured for
# The bake. Distances are shares of the asset's declared size: the decimated
# surface strays from the source by far less than this.
BAKE_EXTRUSION = 0.005
BAKE_RAY_DISTANCE = 0.01
BAKE_MARGIN_PX = 16  # colour bled past island edges, so mipmaps never show seams
BAKE_SAMPLES = 4  # antialiasing only: the colour passes carry no lighting noise


def axis_vector(axis: str) -> Vector:
    """A glTF axis name ("+Y") as a direction in Blender space.

    The glTF importer maps glTF (x, y, z) to Blender (x, -z, y).
    """
    sign = 1.0 if axis[0] == "+" else -1.0
    gltf = {"X": (1, 0, 0), "Y": (0, 1, 0), "Z": (0, 0, 1)}[axis[1]]
    x, y, z = (sign * c for c in gltf)
    return Vector((x, -z, y))


def triangle_count(mesh: bpy.types.Mesh) -> int:
    return sum(len(polygon.vertices) - 2 for polygon in mesh.polygons)


def mesh_objects() -> list[bpy.types.Object]:
    return [obj for obj in bpy.context.scene.objects if obj.type == "MESH"]


def topology(obj: bpy.types.Object) -> dict[str, int]:
    """What the contract's geometry clauses will see, counted on the mesh as it is.

    For diagnosing which operation damages a mesh, not for deciding anything:
    the contract measures the exported file independently.
    """
    bm = bmesh.new()
    bm.from_mesh(obj.data)
    bm.normal_update()
    counts = {"faces": len(bm.faces), "non_manifold_edges": 0, "open_edges": 0,
              "inconsistent_edges": 0, "folded_pairs": 0, "zero_area_faces": 0}
    for edge in bm.edges:
        faces = len(edge.link_faces)
        if faces == 1:
            counts["open_edges"] += 1
        elif faces > 2:
            counts["non_manifold_edges"] += 1
        elif faces == 2:
            a, b = edge.link_loops
            if a.vert is b.vert:  # both faces run along the edge the same way
                counts["inconsistent_edges"] += 1
            elif a.face.normal.dot(b.face.normal) < -0.98:  # neighbours facing opposite ways
                counts["folded_pairs"] += 1
    counts["zero_area_faces"] = sum(1 for f in bm.faces if f.calc_area() <= 0.0)
    # Pieces: faces reachable from each other across shared edges
    seen: set[int] = set()
    pieces = 0
    for face in bm.faces:
        if face.index in seen:
            continue
        pieces += 1
        stack = [face]
        seen.add(face.index)
        while stack:
            for edge in stack.pop().edges:
                for other in edge.link_faces:
                    if other.index not in seen:
                        seen.add(other.index)
                        stack.append(other)
    counts["pieces"] = pieces
    bm.free()
    return counts


# --- the operations ------------------------------------------------------------


def import_raw(path: str) -> None:
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.import_scene.gltf(filepath=path)
    if not mesh_objects():
        raise RuntimeError(f"{path} contains no mesh")


def apply_transforms() -> None:
    """Bake every node's transform into its vertices (the x100 node scale, etc.)."""
    for obj in mesh_objects():
        if obj.data.users > 1:  # instanced data would be transformed twice
            obj.data = obj.data.copy()
        world = obj.matrix_world.copy()
        obj.parent = None
        obj.data.transform(world)
        obj.matrix_world = Matrix.Identity(4)
    # Parents (empties) are no longer needed once every mesh is in world space.
    for obj in list(bpy.context.scene.objects):
        if obj.type != "MESH":
            bpy.data.objects.remove(obj, do_unlink=True)


def merge_objects() -> bpy.types.Object:
    """One asset, one object. Material slots are kept by join."""
    objects = mesh_objects()
    target = objects[0]
    for obj in bpy.context.scene.objects:
        obj.select_set(obj in objects)
    bpy.context.view_layer.objects.active = target
    if len(objects) > 1:
        bpy.ops.object.join()
    target.name = "asset"
    return target


def clean_geometry(obj: bpy.types.Object) -> dict[str, int]:
    """Merge duplicate vertices, drop zero-area and stacked duplicate faces,
    give zero-thickness sheets a hairline thickness, and point every normal outward."""
    bm = bmesh.new()
    bm.from_mesh(obj.data)
    vertices_before = len(bm.verts)

    # A zero-thickness sheet, a generator's way of modelling a thin part
    # (paper, canvas, a leaf), is two faces on the same points facing opposite
    # ways. The merge below keeps only one of them, leaving a one-sided flap on
    # an edge it shares with the body: three faces on one edge (C1), which
    # decimation then folds. So the pairs are found first, by position, and
    # tagged; whichever side survives the merge carries the tag.
    sheet_tag = bm.faces.layers.int.new("sheet")
    sheet_pairs = _tag_sheets(bm, sheet_tag)

    bmesh.ops.remove_doubles(bm, verts=bm.verts, dist=MERGE_DISTANCE)
    bmesh.ops.dissolve_degenerate(bm, dist=MERGE_DISTANCE, edges=bm.edges)
    bm.verts.index_update()  # the merge leaves indices stale; the keys below rely on them

    # Faces still on the same vertices: stacked duplicates (dirty.py makes
    # these), or both sides of a sheet if the merge kept them. All but one go;
    # a sheet's survivor keeps its tag.
    first: dict[frozenset, bmesh.types.BMFace] = {}
    stacked = []
    for face in bm.faces:
        if first.setdefault(frozenset(face.verts), face) is not face:
            stacked.append(face)
    if stacked:
        bmesh.ops.delete(bm, geom=stacked, context="FACES_ONLY")
    sheets = _thicken_sheets(bm, [f for f in bm.faces if f[sheet_tag]])
    bm.faces.layers.int.remove(sheet_tag)  # never exported

    # Surfaces that only touch along a line (sides of a thin part that do not
    # match triangle for triangle) still put three or more faces on one edge.
    crowded = _split_crowded_edges(bm, SPLIT_NUDGE_SHARE * _longest_side(bm))

    # Degenerate faces can leave vertices with nothing attached.
    loose = [v for v in bm.verts if not v.link_faces]
    if loose:
        bmesh.ops.delete(bm, geom=loose, context="VERTS")

    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    report = {
        "vertices_merged": vertices_before - len(bm.verts),
        "stacked_faces_removed": len(stacked),
        "sheet_pairs_found": sheet_pairs,
        "sheet_faces_thickened": sheets,
        "crowded_edges_split": crowded,
    }
    bm.to_mesh(obj.data)
    bm.free()
    obj.data.update()
    return report


def _make_winding_consistent(bm: bmesh.types.BMesh) -> int:
    """Flip faces that disagree with their neighbours, keeping each piece's facing.

    Blender's recalc also decides which way is out for every connected piece,
    by a guess that fails on a piece with holes: it turned a whole decimated
    typewriter inside out (C4: negative volume). The facing was settled
    reliably in clean, on the nearly closed mesh. So after the recalc, any
    piece where most faces flipped is flipped back: only local flips stay fixed.
    Returns how many pieces were flipped back.
    """
    bm.normal_update()
    before = {face: face.normal.copy() for face in bm.faces}
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    bm.normal_update()
    restored = 0
    seen: set = set()
    for start in bm.faces:
        if start in seen:
            continue
        piece, stack = [], [start]
        seen.add(start)
        while stack:
            face = stack.pop()
            piece.append(face)
            for edge in face.edges:
                for other in edge.link_faces:
                    if other not in seen:
                        seen.add(other)
                        stack.append(other)
        flipped = sum(1 for face in piece if face.normal.dot(before[face]) < 0)
        if flipped * 2 > len(piece):
            bmesh.ops.reverse_faces(bm, faces=piece)
            restored += 1
    return restored


def _longest_side(bm: bmesh.types.BMesh) -> float:
    low = Vector((min(v.co[i] for v in bm.verts) for i in range(3)))
    high = Vector((max(v.co[i] for v in bm.verts) for i in range(3)))
    return max(high - low)


def _split_crowded_edges(bm: bmesh.types.BMesh, nudge: float) -> int:
    """Split every edge shared by three or more faces. Returns how many.

    That trades a hard C1 failure for a small open seam, which C5 reports as a
    warning.
    """
    return _split_apart(bm, [e for e in bm.edges if len(e.link_faces) > 2], nudge)


def _split_apart(bm: bmesh.types.BMesh, edges: list, nudge: float) -> int:
    """Split the edges given, and move the copies apart. Returns how many.

    A split alone leaves the copies in one place, and anything that welds by
    position (our final merge, the contract's own C1, C3 and C4) joins them
    again, so each copy is nudged into its own faces, each by a different
    number of hairlines. Equal steps were not enough: where copies' faces lie
    on the same side, as in a fold, they moved the same way and the
    contract's weld joined them again (62 pairs in a typewriter's LOD1, 104
    in another's LOD2).
    """
    if not edges:
        return 0
    bmesh.ops.split_edges(bm, edges=edges)
    together: dict[tuple, list] = {}
    for vert in bm.verts:
        key = tuple(round(c / MERGE_DISTANCE) for c in vert.co)
        together.setdefault(key, []).append(vert)
    for verts in together.values():
        if len(verts) < 2:
            continue
        for hairlines, vert in enumerate(verts, start=1):
            vert.co += _into_faces(vert) * nudge * hairlines
    return len(edges)


def _into_faces(vert: bmesh.types.BMVert) -> Vector:
    """The unit direction from a vertex to the middle of its faces; zero without any."""
    if not vert.link_faces:
        return Vector()
    centre = sum((f.calc_center_median() for f in vert.link_faces), Vector()) / len(vert.link_faces)
    direction = centre - vert.co
    return direction.normalized() if direction.length > 0 else Vector()


def _walked_one_way(edge: bmesh.types.BMEdge) -> bool:
    """Two faces on an edge, winding along it in the same direction."""
    loops = edge.link_loops
    return len(loops) == 2 and loops[0].vert == loops[1].vert


def _tag_sheets(bm: bmesh.types.BMesh, tag) -> int:
    """Tag both faces of every back-to-back pair. Returns how many pairs.

    Faces are compared by their corners' positions on the merge grid, before
    any merging. Two faces on the same corners face opposite ways exactly
    when their corners, read in order, run round in opposite directions.
    """
    groups: dict[frozenset, list] = {}
    for face in bm.faces:
        corners = [tuple(round(c / MERGE_DISTANCE) for c in v.co) for v in face.verts]
        groups.setdefault(frozenset(corners), []).append((face, corners))
    pairs = 0
    for members in groups.values():
        if len(members) > 1 and len({_cyclic(corners) for _, corners in members}) > 1:
            pairs += 1
            for face, _ in members:
                face[tag] = 1
    return pairs


def _cyclic(items: list) -> tuple:
    """The sequence rotated to start at its smallest item: two faces on the same
    corners face the same way exactly when these are equal."""
    start = items.index(min(items))
    return tuple(items[start:] + items[:start])


def _thicken_sheets(bm: bmesh.types.BMesh, faces: list) -> int:
    """Turn zero-thickness sheets into thin closed solids. Returns faces thickened.

    The sheet is split off whatever it touches, so no edge is shared by three
    faces any more, then given a hairline thickness with rims (bmesh solidify),
    which makes it a closed shell that decimation and the bake treat like any
    thin solid. The thickness is a share of the mesh's size: invisible, but far
    above the merge distance, so the two sides never weld back together.
    """
    if not faces:
        return 0
    split = bmesh.ops.split(bm, geom=faces, use_only_faces=True)
    sheet = [g for g in split["geom"] if isinstance(g, bmesh.types.BMFace)]
    bmesh.ops.recalc_face_normals(bm, faces=sheet)
    thickness = SHEET_THICKNESS_SHARE * _longest_side(bm)
    bmesh.ops.solidify(bm, geom=sheet, thickness=thickness)
    return len(sheet)


def final_cleanup(obj: bpy.types.Object, size: float, *, keep_facing: bool = False) -> int:
    """Decimation leaves paper-thin slivers; remove them at the final scale.

    dissolve_degenerate removes zero-length edges and zero-area faces below
    the distance given, here a micrometre per metre of asset.
    Returns how many faces it removed. Ends with a triangles-only mesh.

    keep_facing, for a level of the chain: every face keeps the way it faces
    and is never turned to agree with its neighbours (see below).
    """
    bm = bmesh.new()
    bm.from_mesh(obj.data)
    before = len(bm.faces)
    # Merge again at the final scale: the first merge ran on the unit-box mesh,
    # and decimation brings new near-coincident points.
    # Never finer than the contract's weld: two points it would join must
    # already be one here, or it judges edges this mesh does not have.
    merge = max(size * MERGE_DISTANCE, 2 * CONTRACT_WELD_M)
    bmesh.ops.remove_doubles(bm, verts=bm.verts, dist=merge)
    bmesh.ops.dissolve_degenerate(bm, dist=merge, edges=bm.edges)
    # dissolve_degenerate only handles short edges. A triangle whose corners
    # lie on one line has long edges and no area; it covers nothing, so it is
    # deleted (a zero-width crack at most, which C5 reports as a warning).
    # Ten times the contract's floor, so rounding never leaves one at the line.
    flat = [f for f in bm.faces if f.calc_area() <= FLAT_AREA_SHARE * size * size]
    if flat:
        bmesh.ops.delete(bm, geom=flat, context="FACES_ONLY")
    loose = [v for v in bm.verts if not v.link_faces]
    if loose:
        bmesh.ops.delete(bm, geom=loose, context="VERTS")
    removed = before - len(bm.faces)
    # dissolve_degenerate can merge triangles into larger polygons. glTF
    # stores triangles anyway, and the exporter computes tangents (which the
    # normal map needs) only on triangles and quads: it skips them silently
    # for a mesh with any larger polygon.
    bmesh.ops.triangulate(bm, faces=[f for f in bm.faces if len(f.verts) > 3])
    # The merge above can bring a thin part's sides back onto one edge
    _split_crowded_edges(bm, max(SPLIT_NUDGE_SHARE * size, 10 * CONTRACT_WELD_M))
    # Decimation and fold removal can each leave a face flipped against its
    # neighbours (C4); orientation was last settled before them, in clean.
    # Not for a level: meshoptimizer keeps the winding of every LOD0 face it
    # keeps, so each face already faces the way LOD0 does there, and turning
    # pieces to agree turned half of a typewriter's LOD1 inside out.
    if not keep_facing:
        _make_winding_consistent(bm)
    # Faces that disagree all the same: a piece joined to itself the wrong
    # way round, like a twisted strip, or a level's faces where they meet
    # unlike LOD0's. Some edge is walked the same way by both its faces (C4,
    # hard for a prop): simplifying made one in a siege engine's LOD2, and
    # decimation one in a lantern (decision 0010). Split it apart as a
    # crowded edge is: a hairline seam, which C5 only warns about.
    nudge = max(SPLIT_NUDGE_SHARE * size, 10 * CONTRACT_WELD_M)
    _split_apart(bm, [e for e in bm.edges if _walked_one_way(e)], nudge)
    bm.to_mesh(obj.data)
    bm.free()
    obj.data.update()
    return removed


def decimate(obj: bpy.types.Object, budget: int, record=lambda name: None) -> dict[str, int]:
    """Collapse edges until under the profile's triangle budget.

    Each pass aims straight for the budget; a stubborn mesh gets more passes,
    for as long as each still removes a real share of the faces. After every
    pass, folds are removed (see _remove_folds).
    """
    passes = folds = 0
    while (current := triangle_count(obj.data)) > budget:
        modifier = obj.modifiers.new("decimate", "DECIMATE")
        modifier.decimate_type = "COLLAPSE"
        modifier.ratio = budget * DECIMATE_MARGIN / current
        modifier.use_collapse_triangulate = True
        bake_modifiers(obj)
        folds += _remove_folds(obj)
        passes += 1
        record(f"decimate pass {passes}")
        if triangle_count(obj.data) > current * (1 - DECIMATE_MIN_PROGRESS) or passes == DECIMATE_PASSES:
            if triangle_count(obj.data) > budget:
                raise RuntimeError(
                    f"decimation stalled at {triangle_count(obj.data)} triangles "
                    f"after {passes} passes (budget {budget})"
                )
    return {"passes": passes, "folds_removed": folds}


def _remove_folds(obj: bpy.types.Object) -> int:
    """Delete triangles that collapse decimation tucked back under a neighbour. Returns how many.

    A fold covers next to nothing, but it breaks three things: its UVs overlap
    the neighbour's (E2), its tangent cancels the neighbour's (format), and
    Smart UV Project starts a new island at it. Of each folded pair the
    smaller face goes; at most a pinhole is left, which C5 only warns about.
    """
    bm = bmesh.new()
    bm.from_mesh(obj.data)
    bm.normal_update()
    folded = set()
    for edge in bm.edges:
        if len(edge.link_faces) != 2:
            continue
        a, b = edge.link_faces
        if a.normal.dot(b.normal) < FOLD_DOT and a not in folded and b not in folded:
            folded.add(a if a.calc_area() < b.calc_area() else b)
    if folded:
        bmesh.ops.delete(bm, geom=list(folded), context="FACES_ONLY")
        loose = [v for v in bm.verts if not v.link_faces]
        if loose:
            bmesh.ops.delete(bm, geom=loose, context="VERTS")
        bm.to_mesh(obj.data)
        obj.data.update()
    bm.free()
    return len(folded)


def bake_modifiers(obj: bpy.types.Object) -> None:
    """Apply the modifier stack by replacing the mesh with its evaluated form.

    Done through data, not bpy.ops.object.modifier_apply, which depends on UI context.
    """
    depsgraph = bpy.context.evaluated_depsgraph_get()
    baked = bpy.data.meshes.new_from_object(obj.evaluated_get(depsgraph))
    old = obj.data
    obj.modifiers.clear()
    obj.data = baked
    bpy.data.meshes.remove(old)


def orient(obj: bpy.types.Object, raw_up: str, target_up: str) -> Matrix:
    """Rotate so the asset's real up points where the profile wants it.

    Always a multiple of 90 degrees about a principal axis, so the bounding box
    stays axis-aligned and the other two sides keep their directions.
    Returns the rotation, for the kept source to follow.
    """
    source, target = axis_vector(raw_up), axis_vector(target_up)
    if source.dot(target) < -0.5:
        # Exactly opposite: any half-turn about a horizontal axis would do, and
        # rotation_difference picks an arbitrary one, possibly a diagonal that
        # swaps length and width. Flip about a fixed principal axis instead.
        pivot = Vector((1.0, 0.0, 0.0)) if abs(source.x) < 0.5 else Vector((0.0, 0.0, 1.0))
        rotation = Quaternion(pivot, math.pi)
    else:
        rotation = source.rotation_difference(target)
    matrix = rotation.to_matrix().to_4x4()
    obj.data.transform(matrix)
    return matrix


def bounds(obj: bpy.types.Object) -> tuple[Vector, Vector]:
    coords = [v.co for v in obj.data.vertices]
    low = Vector((min(c.x for c in coords), min(c.y for c in coords), min(c.z for c in coords)))
    high = Vector((max(c.x for c in coords), max(c.y for c in coords), max(c.z for c in coords)))
    return low, high


def scale_to_size(obj: bpy.types.Object, size: float) -> Matrix:
    """Longest bounding-box side becomes declared_size_meters. 1 unit = 1 metre."""
    low, high = bounds(obj)
    longest = max(high - low)
    if longest <= 0:
        raise RuntimeError("the mesh has no extent")
    matrix = Matrix.Scale(size / longest, 4)
    obj.data.transform(matrix)
    return matrix


# Which preview view shows the front -> the quarter turn about up that brings
# that side round to face the profile's forward (decision 0014). The preview's
# camera orbits counter-clockwise seen from above, starting at the forward
# side (blender/turntable.py), so the right view's side is a quarter turn on.
FRONT_TURNS = {"front": 0.0, "right": -90.0, "back": 180.0, "left": 90.0}


def turn_front(obj: bpy.types.Object, front: str | None, up: Vector) -> Matrix:
    """Turn about up so the side the reviewer chose faces forward. None: as generated."""
    if front not in (None, *FRONT_TURNS):
        raise RuntimeError(f"unknown front {front!r}")
    matrix = Matrix.Rotation(math.radians(FRONT_TURNS.get(front or "front", 0.0)), 4, up)
    obj.data.transform(matrix)
    return matrix


# --- a kit part (step 10) --------------------------------------------------------------
# Blender axes for the glTF names a plan uses, with +Y up (every profile so far):
# width is glTF X (Blender X), height glTF Y (Blender Z), depth glTF Z (Blender -Y).
BOX_AXES = (0, 2, 1)  # the Blender axis of the box's width, height and depth
SLIVER_AREA_SHARE = 0.01  # a loose piece under this share of the surface may be a sliver...
SLIVER_REACH_SHARE = 0.02  # ...if dropping it shrinks the box this much on some side (F25)
QUARTER_TURN_RATIO = 1.2  # a box clearly longer one way than the mesh: a quarter turn first


def footprint_yaw(obj: bpy.types.Object) -> float:
    """The turn about up (Blender Z), in degrees from -45 to 45, giving the smallest footprint."""
    xy = np.array([(v.co.x, v.co.y) for v in obj.data.vertices])
    best, best_area = 0.0, float("inf")
    for tenth in range(-450, 450, 5):  # half a degree apart
        angle = math.radians(tenth / 10)
        c, s = math.cos(angle), math.sin(angle)
        turned = xy @ np.array([[c, s], [-s, c]])
        area = float(np.prod(turned.max(axis=0) - turned.min(axis=0)))
        if area < best_area - 1e-12:
            best, best_area = tenth / 10, area
    return best


def drop_box_slivers(obj: bpy.types.Object) -> int:
    """F25 for a grid part: drop small loose pieces whose removal shrinks the box.

    One stray strand stretches the bounding box, and a box fit would squash
    the whole part to make room for it. A small piece inside the box (a door
    handle) is kept: only one that reaches out is a sliver.
    """
    bm = bmesh.new()
    bm.from_mesh(obj.data)
    bm.faces.ensure_lookup_table()
    pieces, seen = [], set()
    for face in bm.faces:
        if face.index in seen:
            continue
        piece, stack = [], [face]
        seen.add(face.index)
        while stack:
            f = stack.pop()
            piece.append(f)
            for edge in f.edges:
                for other in edge.link_faces:
                    if other.index not in seen:
                        seen.add(other.index)
                        stack.append(other)
        pieces.append(piece)
    if len(pieces) < 2:
        bm.free()
        return 0
    total = sum(f.calc_area() for f in bm.faces) or 1.0
    coords = np.array([v.co[:] for v in bm.verts])
    low, high = coords.min(axis=0), coords.max(axis=0)
    span = np.maximum(high - low, 1e-9)
    doomed: dict[int, bmesh.types.BMFace] = {}
    for piece in pieces:
        if sum(f.calc_area() for f in piece) / total >= SLIVER_AREA_SHARE:
            continue
        mine = np.zeros(len(coords), dtype=bool)
        mine[[v.index for f in piece for v in f.verts]] = True
        rest = coords[~mine]
        if not len(rest):
            continue
        shrink = np.maximum(rest.min(axis=0) - low, high - rest.max(axis=0)) / span
        if shrink.max() > SLIVER_REACH_SHARE:
            doomed.update({f.index: f for f in piece})
    if doomed:
        bmesh.ops.delete(bm, geom=list(doomed.values()), context="FACES")
        bm.to_mesh(obj.data)
    bm.free()
    return len(doomed)


def fit_to_box(obj: bpy.types.Object, box_m: list, square_up_degrees: float, report: dict) -> Matrix:
    """A grid part fills its box exactly (K1). Returns the whole move, for the source to follow.

    In order: squared to the axes when the mesh is turned only a little (a
    larger turn is left: K2 then shows the cost); a quarter turn when the box
    is clearly long the other way; slivers dropped; then each axis scaled to
    its side. The stretch beyond a uniform scale is reported for K2.
    """
    up = Vector((0.0, 0.0, 1.0))
    matrix = Matrix.Identity(4)
    yaw = footprint_yaw(obj)
    squared = bool(yaw) and abs(yaw) <= square_up_degrees
    if squared:
        turn = Matrix.Rotation(math.radians(yaw), 4, up)
        obj.data.transform(turn)
        matrix = turn @ matrix
    report["yaw_found_degrees"] = yaw
    report["squared_up"] = squared

    width, depth = box_m[0], box_m[2]
    low, high = bounds(obj)
    extent = high - low
    box_long = max(width, depth) / max(min(width, depth), 1e-9)
    mesh_long = max(extent.x, extent.y) / max(min(extent.x, extent.y), 1e-9)
    quarter = (box_long >= QUARTER_TURN_RATIO and mesh_long >= QUARTER_TURN_RATIO
               and (width > depth) != (extent.x > extent.y))
    if quarter:
        turn = Matrix.Rotation(math.radians(90.0), 4, up)
        obj.data.transform(turn)
        matrix = turn @ matrix
    report["quarter_turned"] = quarter

    report["box_slivers_removed"] = drop_box_slivers(obj)
    low, high = bounds(obj)
    extent = high - low
    blender_scale = [1.0, 1.0, 1.0]
    scales = []
    for side, axis in zip(box_m, BOX_AXES):
        if extent[axis] <= 0:
            raise RuntimeError("the mesh is flat along one side of its box")
        scales.append(side / extent[axis])
        blender_scale[axis] = side / extent[axis]
    scale_matrix = Matrix.Diagonal((*blender_scale, 1.0))
    obj.data.transform(scale_matrix)
    uniform = math.prod(scales) ** (1 / 3)
    stretch = [scale / uniform - 1 for scale in scales]
    report["stretch"] = {side: round(v, 4) for side, v in zip(("width", "height", "depth"), stretch)}
    report["stretch_worst"] = round(max(abs(v) for v in stretch), 4)
    return scale_matrix @ matrix


def place_pivot(obj: bpy.types.Object, pivot: dict) -> Matrix:
    """The plan's pivot on the box lands on (0, 0, 0): x and y by name, z min is the back.

    glTF's back (z min) is Blender's +Y side, since Blender Y is glTF -Z.
    """
    low, high = bounds(obj)
    centre = (low + high) / 2
    pick = {"min": low, "mid": centre, "max": high}
    flipped = {"min": high, "mid": centre, "max": low}
    anchor = Vector((pick[pivot["x"]].x, flipped[pivot["z"]].y, pick[pivot["y"]].z))
    matrix = Matrix.Translation(-anchor)
    obj.data.transform(matrix)
    return matrix


# --- the grip (decision 0014) ---------------------------------------------------------
# A copy of src/assetpipe/contract/grip.py, which A1 judges with: this script
# cannot import the package, so tests/unit/test_grip.py runs both.

GRIP_BANDS = 32
GRIP_LOWER_SHARE = 0.6
GRIP_RUN_SLACK = 1.25
GRIP_CLEAR_RATIO = 0.7
GRIP_MIN_BANDS = 3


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


def grip_anchor(obj: bpy.types.Object, up: Vector, report: dict) -> Vector | None:
    """The middle of the handle, or None when there is no clear one."""
    mesh = obj.data
    vertices = np.empty(len(mesh.vertices) * 3)
    mesh.vertices.foreach_get("co", vertices)
    edges = np.empty(len(mesh.edges) * 2, dtype=np.int32)
    mesh.edges.foreach_get("vertices", edges)
    index = max(range(3), key=lambda i: abs(up[i]))
    sign = 1.0 if up[index] > 0 else -1.0
    band = grip_band(vertices.reshape(-1, 3), edges.reshape(-1, 2), index, sign)
    found = grip_found(band)
    report["grip"] = {"found": found, **({k: round(v, 6) if isinstance(v, float) else v
                                          for k, v in band.items()} if band else {})}
    if not found:
        return None
    anchor = Vector((0.0, 0.0, 0.0))
    anchor[index] = sign * band["height"]
    for i, value in zip((i for i in range(3) if i != index), band["centre"], strict=True):
        anchor[i] = value
    return anchor


def place_origin(obj: bpy.types.Object, rule: str, up: Vector, report: dict | None = None) -> Matrix:
    """Move the geometry so the profile's origin point lands on (0, 0, 0).

    grip falls back to base_center when the item has no clear handle; the
    report says which was used.
    """
    anchor = None
    if rule == "grip":
        anchor = grip_anchor(obj, up, report if report is not None else {})
        rule = "grip" if anchor is not None else "base_center"
    low, high = bounds(obj)
    centre = (low + high) / 2
    if rule == "grip":
        pass  # anchor found above
    elif rule == "bounds_center":
        anchor = centre
    elif rule == "base_center":
        # The bounding box's lowest face along "up", at its centre.
        anchor = centre.copy()
        for i in range(3):
            if up[i] > 0.5:
                anchor[i] = low[i]
            elif up[i] < -0.5:
                anchor[i] = high[i]
    else:
        raise RuntimeError(f"unknown origin rule {rule!r}")
    matrix = Matrix.Translation(-anchor)
    obj.data.transform(matrix)
    return matrix


def keep_source(obj: bpy.types.Object) -> bpy.types.Object:
    """A copy of the cleaned, full-detail mesh with its own UVs and materials.

    The bake reads colour and surface detail from it once the asset itself
    has been decimated and re-unwrapped. It follows every transform the asset
    gets, so the two always occupy the same place.
    """
    source = obj.copy()
    source.data = obj.data.copy()
    source.name = "source"
    bpy.context.scene.collection.objects.link(source)
    return source


def smart_project(obj: bpy.types.Object, layer: str, margin: float) -> None:
    """Unwrap into `layer`, then pack the islands `margin` apart (a share of UV space).

    With thousands of islands the gaps can add up to more than the square, and
    the packer then spills past 1 instead of shrinking the islands (E1, E4).
    So the result is checked, and packed again with half the gap until it fits.
    """
    obj.data.uv_layers.active = obj.data.uv_layers[layer]
    # Edit mode takes in every selected mesh: only the asset may be unwrapped.
    for other in bpy.context.scene.objects:
        other.select_set(other is obj)
    bpy.context.view_layer.objects.active = obj
    bpy.ops.object.mode_set(mode="EDIT")
    bpy.ops.mesh.select_all(action="SELECT")
    bpy.ops.uv.smart_project(angle_limit=UV_ANGLE_LIMIT, island_margin=0.0)
    for _ in range(4):
        bpy.ops.uv.select_all(action="SELECT")
        bpy.ops.uv.pack_islands(rotate=True, margin_method="FRACTION", margin=margin)
        bpy.ops.object.mode_set(mode="OBJECT")  # UV data reaches the mesh only in object mode
        uvs = np.empty(len(obj.data.loops) * 2)
        obj.data.uv_layers[layer].data.foreach_get("uv", uvs)
        if uvs.min() >= 0.0 and uvs.max() <= 1.0:
            return
        margin /= 2
        bpy.ops.object.mode_set(mode="EDIT")
    raise RuntimeError(f"UV islands of {layer!r} do not fit inside 0-1 even with a gap of {margin:.6f}")


def unwrap(obj: bpy.types.Object, texture_size: int) -> None:
    """Fresh, non-overlapping texture UVs inside 0-1 (contract E1/E2), then a
    second set for lightmaps (E4) with wider margins, so baked lighting at low
    resolution does not bleed between islands.

    The source's own UVs are discarded here; the bake carries its texture over.
    """
    mesh = obj.data
    if not mesh.uv_layers:
        mesh.uv_layers.new(name="UVMap")
    # Only the texture set and the lightmap set ship; a source with several
    # UV sets would otherwise export them all.
    while len(mesh.uv_layers) > 1:
        mesh.uv_layers.remove(mesh.uv_layers[-1])
    # Layers are looked up by name each time: adding a layer can leave
    # earlier Python references to the collection pointing at stale data.
    texture = mesh.uv_layers[0].name
    smart_project(obj, texture, UV_GAP_PX / texture_size)
    smart_project(obj, mesh.uv_layers.new(name="lightmap").name, LIGHTMAP_GAP_PX / LIGHTMAP_SIZE)
    mesh.uv_layers.active = mesh.uv_layers[texture]
    mesh.uv_layers[texture].active_render = True


def export_glb(obj: bpy.types.Object, glb: str) -> None:
    """One level, alone in its file, with only its own material and images."""
    for other in bpy.context.scene.objects:
        other.select_set(other is obj)
    # Tangents travel with the file, so a viewer decodes the normal map in
    # the same MikkTSpace basis the bake wrote it in.
    bpy.ops.export_scene.gltf(
        filepath=glb, export_format="GLB", export_yup=True, export_tangents=True,
        use_selection=True,
    )


def export_fbx(fbx: str, levels: list[bpy.types.Object]) -> None:
    """Every level in one file. With a chain, the levels become an LOD group.

    Unity makes an LOD Group from children named <name>_LOD0, _LOD1...; Unreal
    reads the FBX LodGroup node, which Blender's exporter writes for an empty
    whose fbx_type property says so. With one level the file is as before:
    one mesh named "asset".
    """
    types = {"MESH"}
    if len(levels) > 1:
        for level, obj in enumerate(levels):
            obj.name = f"asset_LOD{level}"
        group = bpy.data.objects.new("asset", None)  # an empty, at the origin
        group["fbx_type"] = "LodGroup"
        bpy.context.scene.collection.objects.link(group)
        for obj in levels:
            obj.parent = group  # both at identity: nothing moves
        types.add("EMPTY")
    # FBX conventions still need verifying against consuming engines (spec Q8);
    # these are Blender's documented defaults plus scale applied to the data.
    # The baked images are embedded, so the FBX is one self-contained file.
    bpy.ops.export_scene.fbx(
        filepath=fbx,
        object_types=types,
        axis_forward="-Z",
        axis_up="Y",
        apply_scale_options="FBX_SCALE_ALL",
        path_mode="COPY",
        embed_textures=True,
    )


def fix_zero_tangents(glb: Path) -> int:
    """Give every zero-length tangent in the exported GLB a valid one. Returns how many.

    glTF requires unit tangents (the format clause). On a real generator's
    mesh the exporter's MikkTSpace leaves a handful of corners at zero: sliver
    triangles whose UVs give no direction, or whose tangent cancels against
    its neighbours'. Each such corner gets a unit vector perpendicular to its
    normal. Only those corners change, and the normal map under a sliver
    covers next to no texels, so nothing visible moves.
    """
    data = bytearray(glb.read_bytes())
    json_length = int.from_bytes(data[12:16], "little")
    gltf = json.loads(data[20:20 + json_length])
    binary = 20 + json_length + 8  # the BIN chunk's data starts after its own header

    def view(index: int, components: int) -> tuple[np.ndarray, int]:
        accessor = gltf["accessors"][index]
        buffer_view = gltf["bufferViews"][accessor["bufferView"]]
        if buffer_view.get("byteStride", components * 4) != components * 4:
            raise RuntimeError("interleaved tangents: not written by Blender's exporter")
        start = binary + buffer_view.get("byteOffset", 0) + accessor.get("byteOffset", 0)
        count = accessor["count"]
        array = np.frombuffer(bytes(data[start:start + count * components * 4]), dtype="<f4")
        return array.reshape(count, components).copy(), start

    fixed = 0
    for mesh in gltf.get("meshes", []):
        for primitive in mesh["primitives"]:
            attributes = primitive["attributes"]
            if "TANGENT" not in attributes:
                continue
            tangents, start = view(attributes["TANGENT"], 4)
            normals, _ = view(attributes["NORMAL"], 3)
            for i in np.flatnonzero(np.linalg.norm(tangents[:, :3], axis=1) < 0.5):
                normal = Vector(normals[i].tolist())
                # Any direction perpendicular to the normal is a valid basis
                helper = Vector((1.0, 0.0, 0.0)) if abs(normal.x) < 0.9 else Vector((0.0, 1.0, 0.0))
                tangent = normal.cross(helper).normalized()
                tangents[i] = (tangent.x, tangent.y, tangent.z, 1.0)
                fixed += 1
            data[start:start + tangents.nbytes] = tangents.astype("<f4").tobytes()
    if fixed:
        glb.write_bytes(bytes(data))
    return fixed


# --- the bake (F4, F5) -------------------------------------------------------------


def bake(
    source: bpy.types.Object, obj: bpy.types.Object, size: int, extent: float, suffix: str = ""
) -> dict:
    """Carry the source's surface onto the asset's new UVs, as one material.

    `suffix` keeps each level's material and images apart ("_LOD1"); LOD0's
    keep their plain names ("asset", "base_color").

    Selected-to-active: rays leave the asset's surface (pushed out a little
    along its normals) and read whatever the source shows where they land.
    The two meshes occupy the same place, so the rays stay short.

    Bakes base colour (with alpha when the source has cutouts), roughness
    and metallic packed as glTF expects, and a tangent-space normal map that
    keeps the detail decimation removed. Every pass but roughness and normal
    goes through _emitting: Cycles has no pass that returns those inputs as
    they are.
    """
    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    scene.cycles.device = "CPU"
    scene.cycles.samples = BAKE_SAMPLES

    sources = [slot.material for slot in source.material_slots if slot.material]
    has_alpha = any(_uses_alpha(material) for material in sources)
    double_sided = any(not material.use_backface_culling for material in sources) or not sources

    images = {
        "base_color": _new_image("base_color" + suffix, size, colour=True),
        "metallic_roughness": _new_image("metallic_roughness" + suffix, size, colour=False),
        "normal": _new_image("normal" + suffix, size, colour=False),
    }
    scratch = _new_image("scratch" + suffix, size, colour=False)
    material, nodes = _target_material(obj, "asset" + suffix, {**images, "scratch": scratch})

    for other in bpy.context.scene.objects:
        other.select_set(other in (source, obj))
    bpy.context.view_layer.objects.active = obj

    def run(role: str, kind: str, **settings) -> float:
        started = time.monotonic()
        material.node_tree.nodes.active = nodes[role]
        bpy.ops.object.bake(
            type=kind,
            use_selected_to_active=True,
            cage_extrusion=BAKE_EXTRUSION * extent,
            max_ray_distance=BAKE_RAY_DISTANCE * extent,
            margin=BAKE_MARGIN_PX,
            margin_type="EXTEND",
            use_clear=True,
            target="IMAGE_TEXTURES",
            **settings,
        )
        return round(time.monotonic() - started, 2)

    seconds = {}
    # Base colour is read straight from the Principled input, not from
    # Cycles' diffuse-colour pass: that pass is black wherever a material is
    # metallic, while glTF keeps a metal's colour in the same base colour.
    with _emitting(sources, "Base Color", default=1.0):
        seconds["base_color"] = run("base_color", "EMIT")
    colour = _pixels(images["base_color"])
    if has_alpha:
        with _emitting(sources, "Alpha", default=1.0):
            seconds["alpha"] = run("scratch", "EMIT")
        colour[:, 3] = _pixels(scratch)[:, 0]
    else:
        colour[:, 3] = 1.0
    _set_pixels(images["base_color"], colour)

    seconds["roughness"] = run("scratch", "ROUGHNESS")
    packed = np.ones((size * size, 4), dtype=np.float32)
    packed[:, 1] = _pixels(scratch)[:, 0]  # glTF: roughness in G
    with _emitting(sources, "Metallic", default=0.0):
        seconds["metallic"] = run("scratch", "EMIT")
    packed[:, 2] = _pixels(scratch)[:, 0]  # metallic in B
    _set_pixels(images["metallic_roughness"], packed)

    seconds["normal"] = run("normal", "NORMAL", normal_space="TANGENT")

    material.node_tree.nodes.remove(nodes.pop("scratch"))
    bpy.data.images.remove(scratch)
    _wire_for_export(material, nodes, images, has_alpha, double_sided, obj.data.uv_layers[0].name)
    for image in images.values():
        image.pack()  # so the GLB embeds them
    return {"size": size, "alpha": has_alpha, "double_sided": double_sided, "seconds": seconds}


def _new_image(name: str, size: int, *, colour: bool) -> bpy.types.Image:
    image = bpy.data.images.new(name, size, size, alpha=True)
    image.colorspace_settings.name = "sRGB" if colour else "Non-Color"
    image.file_format = "PNG"
    return image


def _target_material(obj, name: str, images: dict) -> tuple[bpy.types.Material, dict[str, bpy.types.Node]]:
    """The asset's one material: an image node per bake target, not yet wired,
    keyed by its role ("base_color", "scratch").

    Unwired while baking, so no pass can read the image it is writing.
    """
    material = bpy.data.materials.new(name)  # Blender 5: always a node tree
    nodes = {}
    for i, (role, image) in enumerate(images.items()):
        node = material.node_tree.nodes.new("ShaderNodeTexImage")
        node.image = image
        node.location = (-700, 300 - 300 * i)
        nodes[role] = node
    obj.data.materials.clear()
    obj.data.materials.append(material)
    return material, nodes


def _uses_alpha(material: bpy.types.Material) -> bool:
    bsdf = _principled(material)
    if bsdf is None:
        return False
    alpha = bsdf.inputs["Alpha"]
    return alpha.is_linked or alpha.default_value < 1.0


def _principled(material: bpy.types.Material):
    if material.node_tree is None:
        return None
    return next((n for n in material.node_tree.nodes if n.type == "BSDF_PRINCIPLED"), None)


@contextmanager
def _emitting(materials, input_name: str, default: float):
    """Make every source material emit one of its Principled inputs as colour.

    An EMIT bake of this reads the input exactly, unlit and unshaded: what
    feeds it (an image, a factor, a node chain) is evaluated as the material
    itself would. The original wiring is restored afterwards.
    """
    restore = []
    for material in materials:
        tree = material.node_tree
        output = next(
            (n for n in tree.nodes if n.type == "OUTPUT_MATERIAL" and n.is_active_output), None
        )
        if output is None:
            continue
        surface = output.inputs["Surface"]
        before = surface.links[0].from_socket if surface.is_linked else None
        emission = tree.nodes.new("ShaderNodeEmission")
        emission.inputs["Strength"].default_value = 1.0
        bsdf = _principled(material)
        value = bsdf.inputs[input_name] if bsdf is not None else None
        if value is not None and value.is_linked:
            tree.links.new(value.links[0].from_socket, emission.inputs["Color"])
        elif value is not None and hasattr(value.default_value, "__len__"):
            emission.inputs["Color"].default_value = tuple(value.default_value)  # a colour
        else:
            v = value.default_value if value is not None else default
            emission.inputs["Color"].default_value = (v, v, v, 1.0)
        tree.links.new(emission.outputs["Emission"], surface)
        restore.append((tree, emission, surface, before))
    try:
        yield
    finally:
        for tree, emission, surface, before in restore:
            tree.nodes.remove(emission)
            if before is not None:
                tree.links.new(before, surface)


def _pixels(image: bpy.types.Image) -> np.ndarray:
    values = np.empty(len(image.pixels), dtype=np.float32)
    image.pixels.foreach_get(values)
    return values.reshape(-1, 4)


def _set_pixels(image: bpy.types.Image, values: np.ndarray) -> None:
    image.pixels.foreach_set(values.astype(np.float32).ravel())
    image.update()


def _wire_for_export(material, nodes, images, has_alpha: bool, double_sided: bool, uv_name: str) -> None:
    """Connect the baked images the way the glTF exporter recognises them:
    base colour (and alpha), metallic-roughness through Separate Color (G, B),
    normal through a Normal Map node on the texture UVs."""
    tree = material.node_tree
    bsdf = _principled(material)
    links = tree.links

    base = nodes["base_color"]
    links.new(base.outputs["Color"], bsdf.inputs["Base Color"])
    if has_alpha:
        # Rounding the alpha is the exporter's sign for alpha clip:
        # alphaMode MASK with cutoff 0.5. Leaf cards are cut out, not blended.
        clip = tree.nodes.new("ShaderNodeMath")
        clip.operation = "ROUND"
        links.new(base.outputs["Alpha"], clip.inputs[0])
        links.new(clip.outputs["Value"], bsdf.inputs["Alpha"])

    split = tree.nodes.new("ShaderNodeSeparateColor")
    links.new(nodes["metallic_roughness"].outputs["Color"], split.inputs["Color"])
    links.new(split.outputs["Green"], bsdf.inputs["Roughness"])
    links.new(split.outputs["Blue"], bsdf.inputs["Metallic"])

    normal_map = tree.nodes.new("ShaderNodeNormalMap")
    normal_map.space = "TANGENT"
    normal_map.uv_map = uv_name
    links.new(nodes["normal"].outputs["Color"], normal_map.inputs["Color"])
    links.new(normal_map.outputs["Normal"], bsdf.inputs["Normal"])

    material.use_backface_culling = not double_sided


# --- the LOD chain (decision 0011) ----------------------------------------------------


def level_targets(lod0_triangles: int, lods: list, texture_size: int, floor: int) -> list[dict]:
    """The levels after LOD0 to make, given what LOD0 became.

    The contract's own rule (lod_targets in src/assetpipe/contract/clauses/lods.py),
    which D4 judges against; it cannot be imported here, so a test runs both.
    Plain Python on purpose: no bpy, so that test can run it outside Blender.
    """
    targets = []
    for level, share in enumerate(lods[1:], start=1):
        triangles = round(share * lod0_triangles)
        if triangles < floor:
            break  # too small to be worth a level: the chain ends here
        targets.append(
            {"level": level, "share": share, "target": triangles, "texture_size": texture_size >> level}
        )
    return targets


def export_shape(obj: bpy.types.Object, glb: Path) -> None:
    """The triangles alone, for gltfpack: no normals, UVs or materials it would keep apart."""
    for other in bpy.context.scene.objects:
        other.select_set(other == obj)
    bpy.ops.export_scene.gltf(
        filepath=str(glb), export_format="GLB", use_selection=True,
        export_normals=False, export_texcoords=False, export_materials="NONE",
    )


def make_level(
    shape: Path, level: int, share: float, target: int, size: float, gltfpack: str
) -> tuple[bpy.types.Object, dict]:
    """LOD0 simplified to its target by meshoptimizer and cleaned like LOD0, not yet unwrapped.

    meshoptimizer (through gltfpack), not Blender's collapse: on real
    generator meshes collapse stalled at 55-90% of LOD0 on 11 of 14, refusing
    the edges along the slits _split_crowded_edges cuts for C1. It only ever
    moves a vertex onto another, so a level keeps LOD0's coordinates (and so
    its origin and scale) and never reaches outside it. Simplified from LOD0
    rather than from the level above, so errors never pile up.

    It folds both sides of a thin sheet onto the same points, and Blender
    drops such duplicate faces on import: up to 17% of a level on real
    foliage. So a level that lands short is asked for again, its share scaled
    by how short it fell. Like collapse, it leaves folds, which overlap UVs
    (E2) and are removed the same way; and it may put three faces on one
    edge or flip a face against its neighbours, which final_cleanup splits
    and turns back, as it does for LOD0.
    """
    asked = share
    for tries in range(1, SIMPLIFY_TRIES + 1):
        obj = _simplified(shape, level, asked, gltfpack)
        folds = _remove_folds(obj)  # as after every pass of LOD0's decimation
        landed = triangle_count(obj.data)
        if abs(landed - target) <= SIMPLIFY_CLOSE * target or tries == SIMPLIFY_TRIES:
            break
        mesh = obj.data
        bpy.data.objects.remove(obj, do_unlink=True)
        bpy.data.meshes.remove(mesh)
        asked = min(1.0, asked * target / max(landed, 1))
    obj.name = f"asset_LOD{level}"
    return obj, {
        "share_asked": round(asked, 4),
        "simplify_tries": tries,
        "folds_removed": folds,
        "slivers_removed": final_cleanup(obj, size, keep_facing=True),
    }


def _simplified(shape: Path, level: int, share: float, gltfpack: str) -> bpy.types.Object:
    """gltfpack's simplification of the shape at a share, imported as one object in place."""
    simplified = shape.with_name(f"shape_lod{level}.glb")
    run = subprocess.run(
        [gltfpack, "-i", str(shape), "-o", str(simplified),
         "-si", str(share), "-sp", "-se", str(SIMPLIFY_ERROR), "-noq"],
        capture_output=True, text=True, check=False,
    )
    if run.returncode != 0 or not simplified.is_file():
        raise RuntimeError(f"gltfpack could not simplify LOD{level}: {(run.stderr or run.stdout)[-500:]}")
    before = set(bpy.data.objects)
    bpy.ops.import_scene.gltf(filepath=str(simplified))
    simplified.unlink()
    imported = [o for o in bpy.data.objects if o not in before]
    meshes = [o for o in imported if o.type == "MESH"]
    if len(meshes) != 1:
        raise RuntimeError(f"gltfpack's LOD{level} holds {len(meshes)} meshes, not 1")
    obj = meshes[0]
    obj.data.transform(obj.matrix_world)  # gltfpack may move a transform onto the node
    obj.parent = None
    obj.matrix_world = Matrix.Identity(4)
    # The file has no normals, so Blender imported it flat-shaded, and every
    # face would export with vertices of its own: faceted, and 3 vertices a triangle.
    obj.data.shade_smooth()
    for other in imported:
        if other is not obj:
            bpy.data.objects.remove(other, do_unlink=True)
    return obj


# --- main ------------------------------------------------------------------------


def run(job: dict) -> dict:
    profile = job["profile"]
    import_raw(job["input"])
    apply_transforms()
    obj = merge_objects()
    triangles_before = triangle_count(obj.data)

    size = job["declared_size_meters"]

    diagnosis: list[dict] = []

    def record(after: str) -> None:
        if job.get("diagnose"):
            diagnosis.append({"after": after, **topology(obj)})
            # Written as it grows, so a run that fails midway still shows how far it got
            Path(job["result"] + ".diagnosis.json").write_text(
                json.dumps(diagnosis, indent=2), encoding="utf-8"
            )

    record("import")
    cleaned = clean_geometry(obj)
    record("clean")
    source = keep_source(obj)
    decimation = decimate(obj, profile["max_triangles"], record)
    record("decimate")
    # Placement is decided on the asset; the source follows each move exactly.
    placement: dict = {}
    kit = job.get("kit")
    fit: dict = {}
    if kit and profile["up_axis"] != "+Y":
        raise RuntimeError("a kit part's box and pivot assume the profile's up is +Y")
    box = kit.get("box_m") if kit else None
    for step in (
        lambda: orient(obj, job["up_axis"], profile["up_axis"]),
        lambda: turn_front(obj, job.get("front"), axis_vector(profile["up_axis"])),
        (lambda: fit_to_box(obj, box, kit.get("square_up_degrees", 0), fit)) if box
        else (lambda: scale_to_size(obj, size)),
        (lambda: place_pivot(obj, kit["pivot"])) if kit
        else (lambda: place_origin(obj, profile["origin"], axis_vector(profile["up_axis"]), placement)),
    ):
        source.data.transform(step())
    slivers_removed = final_cleanup(obj, size)
    record("final cleanup")

    # The cheaper levels start from LOD0 as it now stands: decimated, placed
    # and clean, before any UVs. Each gets its own unwrap and bake below.
    lods, outputs = profile.get("lods", [1.0]), job.get("output_lods", [])
    if len(outputs) != len(lods) - 1:
        raise RuntimeError(f"the profile has {len(lods)} LOD levels but output_lods names {len(outputs)} files")
    levels = []
    targets = level_targets(triangle_count(obj.data), lods, profile["texture_size"], job.get("min_level_triangles", 0))
    if targets:
        if not job.get("gltfpack"):
            raise RuntimeError("the profile asks for LOD levels but the job names no gltfpack")
        shape = Path(job["output_glb"]).with_name("shape_lod0.glb")
        export_shape(obj, shape)
        for target in targets:
            level, made = make_level(
                shape, target["level"], target["share"], target["target"], size, job["gltfpack"]
            )
            levels.append((level, {**target, **made}))
        shape.unlink()

    unwrap(obj, profile["texture_size"])
    baked = bake(source, obj, profile["texture_size"], size)
    for level, made in levels:
        unwrap(level, made["texture_size"])
        made["bake"] = bake(source, level, made["texture_size"], size, suffix=f"_LOD{made['level']}")
    bpy.data.objects.remove(source, do_unlink=True)

    export_glb(obj, job["output_glb"])
    tangents_fixed = fix_zero_tangents(Path(job["output_glb"]))
    for level, made in levels:
        made["glb"] = outputs[made["level"] - 1]
        export_glb(level, made["glb"])
        made["zero_tangents_fixed"] = fix_zero_tangents(Path(made["glb"]))
        made["triangles"] = triangle_count(level.data)
    export_fbx(job["output_fbx"], [obj, *(level for level, _ in levels)])

    low, high = bounds(obj)
    return {
        "triangles_before": triangles_before,
        "triangles_after": triangle_count(obj.data),
        "decimate_passes": decimation["passes"],
        "folds_removed": decimation["folds_removed"],
        "slivers_removed": slivers_removed,
        "extent_meters": [round(v, 6) for v in (high - low)],  # Blender axes (Z up)
        "bake": baked,
        "zero_tangents_fixed": tangents_fixed,
        # The levels made after LOD0, in order; fewer than asked for when the
        # floor ended the chain early.
        "lods": [made for _, made in levels],
        "front": job.get("front"),
        **({"fit": fit} if fit else {}),  # a grid part: how it was fitted to its box (K2)
        **placement,  # the grip band, for a grip origin
        **cleaned,
        **({"diagnosis": diagnosis} if job.get("diagnose") else {}),
    }


def main() -> None:
    args = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else []
    if len(args) != 1:
        raise SystemExit("usage: blender ... --python blender/normalize.py -- job.json")
    job = json.loads(Path(args[0]).read_text(encoding="utf-8"))
    result = run(job)
    Path(job["result"]).write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(f"normalize: done {json.dumps(result)}")


if __name__ == "__main__":
    main()
