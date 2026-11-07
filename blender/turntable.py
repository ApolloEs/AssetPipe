"""Render a turntable of a finished asset. Runs inside Blender only:

    blender --background --factory-startup --python-exit-code 1 \
            --python blender/turntable.py -- job.json

job.json, written by stages/catalog.py:

    {
      "input": "asset.glb",        the optimized file, as it ships
      "frames_dir": "frames",      frame_0.png ... frame_<n-1>.png are written here
      "frames": 8,                 views evenly spaced around the asset
      "size": 256,                 square, in pixels
      "samples": 32,               Cycles samples per pixel (denoised)
      "up_axis": "+Z"              optional: where up points in the file (glTF
                                   axes). The raw mesh's preview passes the
                                   generator's; a finished asset is upright.
    }

Rendered with the asset's own baked materials, so the catalog shows what the
download contains and a bad bake is visible at a glance. Cycles on the CPU
(addendum 5): no GPU is needed anywhere in Phase 1. Transparent background,
so the catalog page can show it on any colour.
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import bpy
from mathutils import Matrix, Quaternion, Vector

ELEVATION = math.radians(25.0)  # a three-quarter view from slightly above
FIELD_OF_VIEW = math.radians(40.0)
FRAMING_MARGIN = 1.15  # room around the asset so it never touches the edge


def import_asset(path: str) -> None:
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.import_scene.gltf(filepath=path)  # reads KHR_mesh_quantization too
    if not any(obj.type == "MESH" for obj in bpy.context.scene.objects):
        raise RuntimeError(f"{path} contains no mesh")


def axis_vector(axis: str) -> Vector:
    """A glTF axis name ("+Y") as a direction in Blender space, as in normalize.py.

    The glTF importer maps glTF (x, y, z) to Blender (x, -z, y).
    """
    sign = 1.0 if axis[0] == "+" else -1.0
    gltf = {"X": (1, 0, 0), "Y": (0, 1, 0), "Z": (0, 0, 1)}[axis[1]]
    x, y, z = (sign * c for c in gltf)
    return Vector((x, -z, y))


def stand_upright(up_axis: str) -> None:
    """Turn the whole scene so the file's up points up (Blender +Z).

    The same quarter turns as normalize.py's orient(), applied to the root
    objects only: children follow their parents.
    """
    source, target = axis_vector(up_axis), Vector((0.0, 0.0, 1.0))
    if source.dot(target) < -0.5:  # upside down: a fixed half-turn, never a diagonal
        rotation = Quaternion(Vector((1.0, 0.0, 0.0)), math.pi)
    else:
        rotation = source.rotation_difference(target)
    matrix: Matrix = rotation.to_matrix().to_4x4()
    for obj in bpy.context.scene.objects:
        if obj.parent is None:
            obj.matrix_world = matrix @ obj.matrix_world
    bpy.context.view_layer.update()  # matrix_world of the children, for world_bounds


def world_bounds() -> tuple[Vector, float]:
    """Centre and radius of a sphere around every mesh, in world space.

    World space matters: the optimized file keeps its de-quantizing scale on
    the node, so the raw vertex coordinates alone are meaningless.
    """
    corners = [
        obj.matrix_world @ Vector(corner)
        for obj in bpy.context.scene.objects
        if obj.type == "MESH"
        for corner in obj.bound_box
    ]
    low = Vector((min(c.x for c in corners), min(c.y for c in corners), min(c.z for c in corners)))
    high = Vector((max(c.x for c in corners), max(c.y for c in corners), max(c.z for c in corners)))
    centre = (low + high) / 2
    return centre, max((high - low).length / 2, 1e-6)


def setup_look(samples: int, size: int) -> None:
    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    scene.cycles.device = "CPU"
    scene.cycles.samples = samples
    scene.cycles.use_denoising = True
    scene.render.resolution_x = size
    scene.render.resolution_y = size
    scene.render.resolution_percentage = 100
    scene.render.film_transparent = True
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGBA"

    # No material override: the asset is shown in the materials it ships with.
    world = bpy.data.worlds.new("studio")
    world.use_nodes = True
    world.node_tree.nodes["Background"].inputs["Color"].default_value = (0.8, 0.8, 0.82, 1.0)
    world.node_tree.nodes["Background"].inputs["Strength"].default_value = 0.6
    scene.world = world

    sun = bpy.data.objects.new("sun", bpy.data.lights.new("sun", "SUN"))
    sun.data.energy = 3.0
    sun.rotation_euler = (math.radians(50), 0, math.radians(30))
    scene.collection.objects.link(sun)


def add_camera() -> bpy.types.Object:
    camera = bpy.data.objects.new("camera", bpy.data.cameras.new("camera"))
    camera.data.angle = FIELD_OF_VIEW
    bpy.context.scene.collection.objects.link(camera)
    bpy.context.scene.camera = camera
    return camera


def render_frames(frames_dir: Path, frames: int) -> None:
    centre, radius = world_bounds()
    # Far enough that the whole bounding sphere fits the field of view.
    distance = FRAMING_MARGIN * radius / math.sin(FIELD_OF_VIEW / 2)
    camera = add_camera()
    frames_dir.mkdir(parents=True, exist_ok=True)

    for i in range(frames):
        angle = 2 * math.pi * i / frames  # orbit around Blender's up axis (Z)
        offset = Vector((
            math.cos(ELEVATION) * math.sin(angle),
            -math.cos(ELEVATION) * math.cos(angle),
            math.sin(ELEVATION),
        ))
        camera.location = centre + distance * offset
        camera.rotation_euler = (centre - camera.location).to_track_quat("-Z", "Y").to_euler()
        bpy.context.scene.render.filepath = str(frames_dir / f"frame_{i}.png")
        bpy.ops.render.render(write_still=True)


def main() -> None:
    args = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else []
    if len(args) != 1:
        raise SystemExit("usage: blender ... --python blender/turntable.py -- job.json")
    job = json.loads(Path(args[0]).read_text(encoding="utf-8"))
    import_asset(job["input"])
    if job.get("up_axis"):
        stand_upright(job["up_axis"])
    setup_look(job.get("samples", 32), job.get("size", 256))
    render_frames(Path(job["frames_dir"]), job.get("frames", 8))
    print(f"turntable: rendered {job.get('frames', 8)} frames")


if __name__ == "__main__":
    main()
