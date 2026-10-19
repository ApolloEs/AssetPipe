"""Normalize a raw mesh to its contract profile. Runs inside Blender only:

    blender --background --factory-startup --python-exit-code 1 \
            --python blender/normalize.py -- job.json

Blender's Python cannot see the project's environment, so everything comes in
through job.json, written by stages/normalize.py:

    {
      "input":  "raw.glb",                 the mesh as the generator returned it
      "output_glb": "normalized.glb",
      "output_fbx": "normalized.fbx",
      "result": "result.json",             written here on success
      "declared_size_meters": 1.8,         longest bounding-box side, in metres
      "up_axis": "+Z",                     where "up" points in the raw file (glTF axes)
      "profile": {"up_axis": "+Y", "origin": "base_center", "max_triangles": 20000, ...}
    }

A fixed list of operations, in order. Each fixes one generator defect; none
makes an aesthetic judgement. The validator checks the result independently.

Axes: job files speak glTF (Y up). Blender is Z up, and its glTF importer and
exporter convert between the two, so axes are mapped once, on the way in.
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import bmesh
import bpy
from mathutils import Matrix, Quaternion, Vector

MERGE_DISTANCE = 1e-6  # metres, after the raw file's unit-box scale
FLAT_AREA_SHARE = 1e-11  # faces below this share of size^2 are deleted (contract C2: 1e-12)
DECIMATE_MARGIN = 0.97  # aim a little under the budget: collapse is not exact
DECIMATE_PASSES = 4
UV_ANGLE_LIMIT = math.radians(66.0)
UV_ISLAND_MARGIN = 0.02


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
    and point every normal outward."""
    bm = bmesh.new()
    bm.from_mesh(obj.data)
    vertices_before = len(bm.verts)

    bmesh.ops.remove_doubles(bm, verts=bm.verts, dist=MERGE_DISTANCE)
    bmesh.ops.dissolve_degenerate(bm, dist=MERGE_DISTANCE, edges=bm.edges)

    seen: set[frozenset[int]] = set()
    stacked = []
    for face in bm.faces:
        key = frozenset(v.index for v in face.verts)
        if key in seen:
            stacked.append(face)
        else:
            seen.add(key)
    if stacked:
        bmesh.ops.delete(bm, geom=stacked, context="FACES_ONLY")

    # Degenerate faces can leave vertices with nothing attached.
    loose = [v for v in bm.verts if not v.link_faces]
    if loose:
        bmesh.ops.delete(bm, geom=loose, context="VERTS")

    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    report = {
        "vertices_merged": vertices_before - len(bm.verts),
        "stacked_faces_removed": len(stacked),
    }
    bm.to_mesh(obj.data)
    bm.free()
    obj.data.update()
    return report


def final_cleanup(obj: bpy.types.Object, size: float) -> int:
    """Decimation leaves paper-thin slivers; remove them at the final scale.

    dissolve_degenerate removes zero-length edges and zero-area faces below
    the distance given, here a micrometre per metre of asset.
    Returns how many faces it removed.
    """
    bm = bmesh.new()
    bm.from_mesh(obj.data)
    before = len(bm.faces)
    # Merge again at the final scale: the first merge ran on the unit-box mesh,
    # and decimation brings new near-coincident points.
    bmesh.ops.remove_doubles(bm, verts=bm.verts, dist=size * MERGE_DISTANCE)
    bmesh.ops.dissolve_degenerate(bm, dist=size * MERGE_DISTANCE, edges=bm.edges)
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
    bm.to_mesh(obj.data)
    bm.free()
    obj.data.update()
    return removed


def decimate(obj: bpy.types.Object, budget: int) -> int:
    """Collapse edges until under the profile's triangle budget. Returns passes used."""
    for attempt in range(DECIMATE_PASSES):
        current = triangle_count(obj.data)
        if current <= budget:
            return attempt
        modifier = obj.modifiers.new("decimate", "DECIMATE")
        modifier.decimate_type = "COLLAPSE"
        modifier.ratio = budget * DECIMATE_MARGIN / current
        modifier.use_collapse_triangulate = True
        bake_modifiers(obj)
    if triangle_count(obj.data) > budget:
        raise RuntimeError(
            f"still {triangle_count(obj.data)} triangles after {DECIMATE_PASSES} passes "
            f"(budget {budget})"
        )
    return DECIMATE_PASSES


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


def orient(obj: bpy.types.Object, raw_up: str, target_up: str) -> None:
    """Rotate so the asset's real up points where the profile wants it.

    Always a multiple of 90 degrees about a principal axis, so the bounding box
    stays axis-aligned and the other two sides keep their directions.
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
    obj.data.transform(rotation.to_matrix().to_4x4())


def bounds(obj: bpy.types.Object) -> tuple[Vector, Vector]:
    coords = [v.co for v in obj.data.vertices]
    low = Vector((min(c.x for c in coords), min(c.y for c in coords), min(c.z for c in coords)))
    high = Vector((max(c.x for c in coords), max(c.y for c in coords), max(c.z for c in coords)))
    return low, high


def scale_to_size(obj: bpy.types.Object, size: float) -> None:
    """Longest bounding-box side becomes declared_size_meters. 1 unit = 1 metre."""
    low, high = bounds(obj)
    longest = max(high - low)
    if longest <= 0:
        raise RuntimeError("the mesh has no extent")
    obj.data.transform(Matrix.Scale(size / longest, 4))


def place_origin(obj: bpy.types.Object, rule: str, up: Vector) -> None:
    """Move the geometry so the profile's origin point lands on (0, 0, 0)."""
    low, high = bounds(obj)
    centre = (low + high) / 2
    if rule == "bounds_center":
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
    obj.data.transform(Matrix.Translation(-anchor))


def unwrap(obj: bpy.types.Object) -> None:
    """Fresh, non-overlapping UVs inside 0-1 (contract E1/E2).

    Texture handling (F5) is still open: images authored for the old UVs no
    longer line up with these. That is known and accepted until F5 is decided.
    """
    bpy.context.view_layer.objects.active = obj
    bpy.ops.object.mode_set(mode="EDIT")
    bpy.ops.mesh.select_all(action="SELECT")
    bpy.ops.uv.smart_project(angle_limit=UV_ANGLE_LIMIT, island_margin=UV_ISLAND_MARGIN)
    bpy.ops.object.mode_set(mode="OBJECT")


def export(glb: str, fbx: str) -> None:
    bpy.ops.export_scene.gltf(filepath=glb, export_format="GLB", export_yup=True)
    # FBX conventions still need verifying against consuming engines (spec Q8);
    # these are Blender's documented defaults plus scale applied to the data.
    bpy.ops.export_scene.fbx(
        filepath=fbx,
        object_types={"MESH"},
        axis_forward="-Z",
        axis_up="Y",
        apply_scale_options="FBX_SCALE_ALL",
    )


# --- main ------------------------------------------------------------------------


def run(job: dict) -> dict:
    profile = job["profile"]
    import_raw(job["input"])
    apply_transforms()
    obj = merge_objects()
    triangles_before = triangle_count(obj.data)

    cleaned = clean_geometry(obj)
    passes = decimate(obj, profile["max_triangles"])
    orient(obj, job["up_axis"], profile["up_axis"])
    scale_to_size(obj, job["declared_size_meters"])
    place_origin(obj, profile["origin"], axis_vector(profile["up_axis"]))
    slivers_removed = final_cleanup(obj, job["declared_size_meters"])
    unwrap(obj)
    export(job["output_glb"], job["output_fbx"])

    low, high = bounds(obj)
    return {
        "triangles_before": triangles_before,
        "triangles_after": triangle_count(obj.data),
        "decimate_passes": passes,
        "slivers_removed": slivers_removed,
        "extent_meters": [round(v, 6) for v in (high - low)],  # Blender axes (Z up)
        **cleaned,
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
