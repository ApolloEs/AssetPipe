"""blender/normalize.py's seams, run in the real Blender: the edges it splits
so that the contract's weld (positions to a micrometre) finds what Blender left.

Two shapes simplifying made in real meshes (decision 0011): a piece joined to
itself the wrong way round, which no flipping can wind consistently (C4), and
a fold, both of whose faces lie on the same side of the edge between them.
"""

from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path

import pytest

from assetpipe.config import PROJECT_ROOT

pytestmark = pytest.mark.blender

BLENDER = os.environ.get("BLENDER_BIN", "")
if not BLENDER or not Path(BLENDER).is_file():
    pytest.skip("BLENDER_BIN is not set to a Blender executable", allow_module_level=True)

# Loads normalize.py as a module (its main() runs only as a script), builds a
# mesh, runs one of its steps and prints what the contract's weld would see.
HARNESS = """
import bmesh, bpy, importlib.util, json, math, sys
from mathutils import Vector
spec = importlib.util.spec_from_file_location("normalize", sys.argv[-2])
normalize = importlib.util.module_from_spec(spec)
spec.loader.exec_module(normalize)
bpy.ops.wm.read_factory_settings(use_empty=True)

def mobius(n=24):
    verts, faces = [], []
    for i in range(n):
        u = 2 * math.pi * i / n
        for v in (-0.2, 0.2):
            r = 1 + v * math.cos(u / 2)
            verts.append((r * math.cos(u), r * math.sin(u), v * math.sin(u / 2)))
    for i in range(n):
        a, b = 2 * i, 2 * i + 1
        c, d = (2 * i + 2, 2 * i + 3) if i < n - 1 else (1, 0)  # the twist: top meets bottom
        faces += [(a, c, b), (b, c, d)]
    return verts, faces

def fold():
    # Two triangles on the same side of the edge (0, 1), wound so that each
    # walks it in the opposite direction: consistent, yet folded onto each
    # other, nearly flat. Moved only into their faces, the copies of 0 and 1
    # would end 0.16 micrometres apart: one point to the contract's weld.
    return [(0, 0, 0), (1, 0, 0), (0.5, 1, 0), (0.52, 0.98, 0.0001)], [(0, 1, 2), (1, 0, 3)]

def report(bm):
    weld = {}
    for vert in bm.verts:
        weld.setdefault(tuple(round(c, 6) for c in vert.co), []).append(vert)
    copies = [vs for vs in weld.values() if len(vs) > 1]
    return {
        "one_way": sum(normalize._walked_one_way(e) for e in bm.edges),
        "welded_together": len(copies),
        "faces": len(bm.faces),
    }

shape, step = sys.argv[-1].split(":")
verts, faces = {"mobius": mobius, "fold": fold}[shape]()
mesh = bpy.data.meshes.new(shape)
mesh.from_pydata(verts, [], faces)
obj = bpy.data.objects.new(shape, mesh)
bpy.context.scene.collection.objects.link(obj)
bm = bmesh.new()
bm.from_mesh(mesh)
before = report(bm)
if step == "split":
    bm.edges.ensure_lookup_table()
    edge = next(e for e in bm.edges if {v.index for v in e.verts} == {0, 1})
    normalize._split_apart(bm, [edge], 1e-5)
    after = report(bm)
else:
    bm.free()
    normalize.final_cleanup(obj, 1.0)
    bm = bmesh.new()
    bm.from_mesh(obj.data)
    after = report(bm)
print("SEAMS " + json.dumps({"before": before, "after": after}))
"""


def run(shape: str, step: str) -> dict:
    completed = subprocess.run(
        [BLENDER, "--background", "--factory-startup", "--python-exit-code", "1",
         "--python-expr", HARNESS, "--", str(PROJECT_ROOT / "blender" / "normalize.py"), f"{shape}:{step}"],
        capture_output=True, text=True, timeout=120, check=False,
    )
    assert completed.returncode == 0, completed.stdout[-2000:] + completed.stderr[-2000:]
    line = next(line for line in completed.stdout.splitlines() if line.startswith("SEAMS "))
    return json.loads(line.removeprefix("SEAMS "))


def test_a_twisted_strip_is_split_where_no_winding_fits() -> None:
    """A Möbius strip: whichever way its faces turn, one edge stays walked one
    way by both. final_cleanup splits it into a seam (C5, a warning) instead
    of shipping a C4 failure."""
    seen = run("mobius", "cleanup")
    assert seen["after"]["one_way"] == 0
    assert seen["after"]["welded_together"] == 0  # and the contract's weld does not rejoin it
    assert seen["after"]["faces"] == seen["before"]["faces"]  # nothing deleted


def test_a_folds_split_copies_move_apart() -> None:
    """Both faces on one side: moved only into their faces, the copies went
    the same way and stayed within the contract's weld of each other."""
    seen = run("fold", "split")
    assert seen["before"]["welded_together"] == 0
    assert seen["after"]["welded_together"] == 0
