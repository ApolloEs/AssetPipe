"""Apply the generator defects to the clean fixture meshes, deterministically

    uv run python fixtures/dirty.py                 # every asset
    uv run python fixtures/dirty.py cannon-mobile   # just one

Reads fixtures/source/<name>.glb                    Clean CC0 originals (external textures)
Writes fixtures/generated/<name>.glb                self-contained, textures embedded

Real generator output arrives broken in the same ways every time. The fixture provider
serves these files so every later stage sees the same problems without a GPU. Each defect is
one the normalise stage must repair and the validator must catch

Deterministic: every random choice is seeded from the asset's name, so the same input always produces the same output
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import trimesh
from trimesh import remesh, transformations
from trimesh.visual import TextureVisuals


ROOT = Path(__file__).resolve().parent
SOURCE = ROOT / "source"
GENERATED = ROOT / "generated"

TARGET_TRIANGLES = 100_000  # subdivide until the total is at least this
DAMAGE_FRACTION = 0.002     # share each of the part's faces removed and duplicated
NODE_SCALE = 100.0          # left on the node instead of applied to the vertices

# Where the asset's real "up" ends up. glTF is Y-up, so every one is wrong
UP_AXIS_ROTATIONS = {
    "+Z": transformations.rotation_matrix(np.pi / 2, [1, 0, 0]),
    "-Z": transformations.rotation_matrix(-np.pi / 2, [1, 0, 0]),
    "+X": transformations.rotation_matrix(-np.pi / 2, [0, 0, 1]),
    "-Y": transformations.rotation_matrix(np.pi, [1, 0, 0]),
}

def seed_for(name: str) -> int:
    # Not hash(): Python salts string hashes per process so it changes every run
    return int(hashlib.sha256(name.encode()).hexdigest()[:16], 16)

def uv_of(mesh: trimesh.Trimesh) -> np.ndarray | None:
    return getattr(mesh.visual, "uv", None)

def rebuild(
        like: trimesh.Trimesh, vertices: np.ndarray, faces: np.ndarray, uv: np.ndarray | None
) -> trimesh.Trimesh:
    visual = TextureVisuals(uv=uv, material=like.visual.material) if uv is not None else None
    # process=False, by default trimesh merges vertices and drops bad faces
    # quietly repairing the defects this script exists to create
    return trimesh.Trimesh(vertices=vertices, faces=faces, visual=visual, process=False)

def load_parts(path: Path) -> list[trimesh.Trimesh]:
    """Every mesh in the file, with its node transform baked in"""
    scene = trimesh.load(path, force="scene")   # also loads Textures/ beside the file
    parts = scene.dump(concatenate=False)
    keep_unlit_as_plain(path, parts)
    return parts

def keep_unlit_as_plain(path: Path, parts: list[trimesh.Trimesh]) -> None:
    """Not a defect: undo a loss trimesh would otherwise cause.

    Several Kenney materials are KHR_materials_unlit (flat colour, no metal).
    trimesh drops that extension and writes no metallicFactor, and glTF's
    default metallic is 1, so the material would turn into chrome. A rough,
    non-metal surface is the PBR material closest to unlit.
    """
    data = path.read_bytes()
    length = int.from_bytes(data[12:16], "little")
    materials = json.loads(data[20 : 20 + length]).get("materials", [])
    unlit = {m.get("name") for m in materials if "KHR_materials_unlit" in m.get("extensions", {})}
    for part in parts:
        material = getattr(part.visual, "material", None)
        if material is not None and getattr(material, "name", None) in unlit:
            material.metallicFactor = 0.0
            material.roughnessFactor = 1.0

def inflate(parts: list[trimesh.Trimesh]) -> list[trimesh.Trimesh]:
    """Defect: far too many triangles. subdivide every part until over target"""
    while sum(len(p.faces) for p in parts) < TARGET_TRIANGLES:
        subdivided = []
        for p in parts:
            uv = uv_of(p)
            if uv is None:
                v, f = remesh.subdivide(p.vertices, p.faces)
                subdivided.append(rebuild(p, v, f, None))
            else:
                # Interpolate UVs at the new vertices or the texture mapping is lost
                v, f, attrs = remesh.subdivide(p.vertices, p.faces, vertex_attributes={"uv": uv})
                subdivided.append(rebuild(p, v, f, attrs["uv"]))
        parts = subdivided
    return parts

def misplace(parts: list[trimesh.Trimesh], up_axis: str) -> None:
    """Defects: unit-box scale, origin at the center, wrong up-axis"""
    bounds = np.vstack([p.bounds for p in parts])
    low, high = bounds.min(axis=0), bounds.max(axis=0)
    matrix = (
        UP_AXIS_ROTATIONS[up_axis]
        @ transformations.scale_matrix(1.0 / (high - low).max())
        @ transformations.translation_matrix(-(low+high) / 2)
    )
    for p in parts:
        p.apply_transform(matrix)

def damage(parts: list[trimesh.Trimesh], rng: np.random.Generator) -> list[trimesh.Trimesh]:
    """Defects: holes, stacked duplicate faces (non-manifold), zero-area faces"""
    damaged = []
    for p in parts:
        count = max(1, int(len(p.faces) * DAMAGE_FRACTION))
        faces = np.delete(p.faces, rng.choice(len(p.faces), count, replace=False), axis=0)
        stacked = faces[rng.choice(len(faces), count, replace=False)]
        corners = faces[rng.choice(len(faces), count, replace=False)]
        degenerate = np.column_stack([corners[:, 0], corners[:, 0], corners[:, 1]])
        damaged.append(rebuild(p, p.vertices, np.vstack([faces, stacked, degenerate]), uv_of(p)))

    return damaged

def write(parts: list[trimesh.Trimesh], path: Path) -> None:
    """Defect: a scale left on each node instead of applied to the vertices"""
    scene = trimesh.Scene()
    node = transformations.scale_matrix(NODE_SCALE)
    for i, p in enumerate(parts):
        p.apply_transform(transformations.scale_matrix(1.0 / NODE_SCALE))
        scene.add_geometry(p, geom_name=f"part-{i}", node_name=f"part-{i}", transform=node)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(scene.export(file_type="glb"))

def up_axis_for(name: str) -> str:
    """Where this fixture's real up is rotated to. Chosen once, from the name."""
    return sorted(UP_AXIS_ROTATIONS)[seed_for(name) % len(UP_AXIS_ROTATIONS)]


def write_sidecar(name: str, up_axis: str) -> None:
    """What a real generator knows about its own output: its up convention.

    The fixture provider reports this, as a real provider would report its
    fixed convention, so normalize never has to guess.
    """
    sidecar = GENERATED / f"{name}.json"
    sidecar.write_text(json.dumps({"up_axis": up_axis}, indent=2) + "\n", encoding="utf-8")


def dirty(name: str) -> None:
    seed = seed_for(name)
    up_axis = up_axis_for(name)

    parts = load_parts(SOURCE / f"{name}.glb")
    before = sum(len(p.faces) for p in parts)
    parts = inflate(parts)
    misplace(parts, up_axis)
    parts = damage(parts, np.random.default_rng(seed))
    write(parts, GENERATED / f"{name}.glb")
    write_sidecar(name, up_axis)

    after = sum(len(p.faces) for p in parts)
    print(f"{name}: {before:,} -> {after:,} triangles, {len(parts)} parts, up is now {up_axis}")


def main(names: list[str]) -> None:
    for name in names or sorted(p.stem for p in SOURCE.glob("*.glb")):
        dirty(name)

if __name__ == "__main__":
    main(sys.argv[1:])