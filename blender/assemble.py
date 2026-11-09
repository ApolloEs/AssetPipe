"""Put a kit's shipped parts together in one file, kit.glb. Runs inside Blender only:

    blender --background --factory-startup --python-exit-code 1 \
            --python blender/assemble.py -- job.json

job.json, written by stages/kit_assemble.py:

    {
      "parts": [{"key": "thruster", "glb": ".../asset.glb",
                 "placements": [{"x": 1.0, "y": 0.0, "z": -1.0, "turn": 90.0}, ...]}],
      "layout": "placed",          or "line": side by side along +X, each part once
      "output": "kit.glb",
      "result": "assembly.json"     what was measured, for the stage
    }

placed: each part goes where its plan's placements say, in metres on glTF's
axes, turned about up by `turn` degrees. A part's origin is its plan's pivot
(K3), so a placement says where that pivot goes. A part used four times is one
mesh placed four times: its copies share their mesh data, which the glTF
exporter writes once, so kit.glb holds each part's mesh and textures once.

line: no placements in the plan, or not for every part. Each part stands on
the floor beside the last, a gap apart, at its true size, so the kit gate
always has something to show and the parts' sizes compare at a glance.

assembly.json, per part: its measured size (width, height, depth along glTF's
X, Y, Z), its largest texture's side in pixels (K4 reads both), and how many
times it was placed.
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import bpy
from mathutils import Matrix, Vector

GAP_SHARE = 0.2  # line: the gap between parts, as a share of the largest part's longest side
MIN_GAP_M = 0.05


def import_part(path: str) -> tuple[list[bpy.types.Object], int]:
    """The part's objects, as the glTF importer made them, and its largest texture side."""
    objects_before, images_before = set(bpy.data.objects), set(bpy.data.images)
    bpy.ops.import_scene.gltf(filepath=path)  # reads KHR_mesh_quantization too
    objects = [o for o in bpy.data.objects if o not in objects_before]
    if not any(o.type == "MESH" for o in objects):
        raise RuntimeError(f"{path} contains no mesh")
    images = [i for i in bpy.data.images if i not in images_before]
    texture = max((max(i.size) for i in images), default=0)
    return objects, texture


def roots(objects: list[bpy.types.Object]) -> list[bpy.types.Object]:
    members = set(objects)
    return [o for o in objects if o.parent not in members]


def world_bounds(objects: list[bpy.types.Object]) -> tuple[Vector, Vector]:
    """The box around every mesh, in world space (Blender's axes, Z up)."""
    bpy.context.view_layer.update()
    corners = [o.matrix_world @ Vector(c) for o in objects if o.type == "MESH" for c in o.bound_box]
    low = Vector((min(c.x for c in corners), min(c.y for c in corners), min(c.z for c in corners)))
    high = Vector((max(c.x for c in corners), max(c.y for c in corners), max(c.z for c in corners)))
    return low, high


def linked_copy(objects: list[bpy.types.Object]) -> list[bpy.types.Object]:
    """Another use of the part: new objects sharing the originals' mesh data, parents kept."""
    copies = {o: o.copy() for o in objects}  # copy() shares obj.data: an instance, not a duplicate
    collection = bpy.context.scene.collection
    for original, copy in copies.items():
        if original.parent in copies:
            copy.parent = copies[original.parent]
            copy.matrix_parent_inverse = original.matrix_parent_inverse.copy()
        collection.objects.link(copy)
    return [copies[o] for o in objects]


def placement_matrix(placement: dict) -> Matrix:
    """A placement on glTF's axes as a Blender transform.

    glTF (x, y, z) is Blender (x, -z, y), a proper rotation, so a turn about
    glTF's up (+Y) is the same turn about Blender's up (+Z).
    """
    location = Vector((placement["x"], -placement["z"], placement["y"]))
    turn = Matrix.Rotation(math.radians(placement.get("turn", 0.0)), 4, "Z")
    return Matrix.Translation(location) @ turn


def place(objects: list[bpy.types.Object], start: list[Matrix], matrix: Matrix) -> None:
    """Move a use of the part: its roots from where they were imported, by matrix.

    A copy's roots come in the originals' order (linked_copy keeps it), so
    start, the originals' imported transforms, lines up with either.
    """
    for root, imported_at in zip(roots(objects), start, strict=True):
        root.matrix_world = matrix @ imported_at


def gltf_size(low: Vector, high: Vector) -> list[float]:
    """Blender's box as glTF's width (X), height (Y, up) and depth (Z)."""
    extent = high - low
    return [round(extent.x, 6), round(extent.z, 6), round(extent.y, 6)]


def assemble(job: dict) -> dict:
    bpy.ops.wm.read_factory_settings(use_empty=True)
    imported = []
    for part in job["parts"]:
        objects, texture = import_part(part["glb"])
        start = [o.matrix_world.copy() for o in roots(objects)]
        imported.append((part, objects, texture, start, world_bounds(objects)))

    measured = {}
    if job["layout"] == "placed":
        for part, objects, texture, start, bounds in imported:
            placements = part["placements"]
            uses = [objects] + [linked_copy(objects) for _ in placements[1:]]
            for use, placement in zip(uses, placements, strict=True):
                place(use, start, placement_matrix(placement))
            measured[part["key"]] = {"size_m": gltf_size(*bounds), "texture_px": texture, "uses": len(uses)}
    else:
        largest = max(max(high - low) for *_, (low, high) in imported)
        gap = max(MIN_GAP_M, GAP_SHARE * largest)
        cursor = 0.0
        for part, objects, texture, start, (low, high) in imported:
            # Its left side at the cursor, centred front to back, standing on the floor
            shift = Vector((cursor - low.x, -(low.y + high.y) / 2, -low.z))
            place(objects, start, Matrix.Translation(shift))
            measured[part["key"]] = {"size_m": gltf_size(low, high), "texture_px": texture, "uses": 1,
                                     "at_m": [round(shift.x, 6), round(shift.z, 6), round(-shift.y, 6)]}
            cursor += (high.x - low.x) + gap

    bpy.ops.object.select_all(action="SELECT")
    bpy.ops.export_scene.gltf(filepath=job["output"], export_format="GLB", export_yup=True, use_selection=True)
    low, high = world_bounds(list(bpy.context.scene.objects))
    return {"layout": job["layout"], "parts": measured, "size_m": gltf_size(low, high)}


def main() -> None:
    args = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else []
    if len(args) != 1:
        raise SystemExit("usage: blender ... --python blender/assemble.py -- job.json")
    job = json.loads(Path(args[0]).read_text(encoding="utf-8"))
    result = assemble(job)
    Path(job["result"]).write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(f"assemble: {len(result['parts'])} part(s), {job['layout']}")


if __name__ == "__main__":
    main()
