"""The kit spike (step 10, chunk 0): three questions before any kit code is written.

1. Do parts drawn from one anchor match in style, and does each come out alone?
   Finding F24 is the danger: with a reference image, FLUX.2 [klein] keeps the
   composition, so "draw the thruster" may redraw the whole ship.
2. How far must a mesh stretch to fit a grid box, and does it come out square
   to the axes? It is drawn at a three-quarter view, and normalize only turns
   in quarter turns.
3. Do wall pieces, each fitted to its box and set side by side, read as one wall?

Three phases, each writing under --out:

    draw   every kit's anchor, then each part by each method           (GPU, ~4 min)
    mesh   the images picked, as raw meshes                            (GPU, ~2 min each)
    fit    measures the meshes, assembles the walls, renders them      (no GPU, repeatable)

A throwaway: it calls the provider directly and touches no table. Its calls are
not tasks, so the gpu-manager does not see them as work: keep a job at a gate
and GPU_GATE_GRACE_MINUTES long enough, or the rental is released mid-run.

    python kit_spike.py draw --out /data/storage/spike/kit
    python kit_spike.py mesh --out /data/storage/spike/kit --method both --pick wall.door=text/1
    python kit_spike.py fit  --out /data/storage/spike/kit

--provider fixture rehearses all of it offline, for free.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import trimesh
from PIL import Image, ImageDraw

from assetpipe.config import PROJECT_ROOT, get_settings
from assetpipe.providers import build_providers
from assetpipe.providers.base import MeshParams, Provider
from assetpipe.stages.normalize import blender_command, blender_executable

SEED = 4242
CANDIDATES = 2  # per part and method, and per anchor
THUMB = 256
LABEL = 22
PIPELINE_TYPE = "512"  # the default for every profile (decision 0010)
TARGET_TRIANGLES = 200_000
METHODS = ("text", "reference", "both")
TURNTABLE = PROJECT_ROOT / "blender" / "turntable.py"
YAW_STEP_DEGREES = 1
TILE_GAP = 0.0  # pieces touch, as a grid kit's would


@dataclass(frozen=True)
class Part:
    key: str
    prompt: str
    box: tuple[float, float, float] | None = None  # width, height, depth in metres: a grid part


@dataclass(frozen=True)
class Kit:
    key: str
    anchor: str
    style: str  # the shared style phrase: what the text method has instead of an image
    parts: tuple[Part, ...]


KITS = (
    Kit(
        "ship",
        "a small stubby cargo spaceship with a rounded hull, a glass canopy, two rear thrusters and landing struts",
        "stylised sci-fi, white painted metal panels with orange trim and worn grey steel",
        (
            Part("hull", "the main hull of a small cargo spaceship, without thrusters or landing struts"),
            Part("thruster", "a single rocket thruster engine with a round nozzle"),
            Part("strut", "a single spaceship landing strut with a round foot pad"),
        ),
    ),
    Kit(
        "wall",
        "a section of a medieval castle: a straight grey stone wall with an arched wooden door and a small window",
        "medieval castle, rough grey stone blocks with dark mortar and aged oak wood",
        (
            # 3 x 2: the shape these prompts draw. The first try, 2 x 3, asked for 35-50% stretch.
            Part("plain", "a straight flat rectangular section of plain stone wall", (3.0, 2.0, 0.4)),
            Part("door", "a straight flat rectangular section of stone wall with an arched wooden door",
                 (3.0, 2.0, 0.4)),
            Part("window", "a straight flat rectangular section of stone wall with a small window",
                 (3.0, 2.0, 0.4)),
        ),
    ),
)


def only_this_part(part: Part) -> str:
    return f"Draw only this one part, on its own, with nothing else from the image: {part.prompt}"


def draw_part(provider: Provider, kit: Kit, part: Part, method: str, anchor: Path, out: Path) -> list[Path]:
    """One part by one method. All parts of a kit share the seed: the plan's "same-seed variants"."""
    if method == "text":
        images = provider.generate_concepts(f"{part.prompt}, {kit.style}", CANDIDATES, SEED, out)
    elif method == "reference":
        images = provider.edit_concepts(anchor, only_this_part(part), part.prompt, CANDIDATES, SEED, out)
    else:
        images = provider.edit_concepts(anchor, only_this_part(part), f"{part.prompt}, {kit.style}",
                                        CANDIDATES, SEED, out)
    return [image.path for image in images]


def draw(provider: Provider, out: Path, anchor_index: int) -> None:
    seconds = 0.0
    for kit in KITS:
        kit_dir = out / kit.key
        anchors = provider.generate_concepts(f"{kit.anchor}, {kit.style}", CANDIDATES, SEED, kit_dir / "anchor")
        seconds += sum(image.gpu_seconds for image in anchors)
        anchor = anchors[anchor_index].path
        rows: dict[str, dict[str, list[str]]] = {}
        for part in kit.parts:
            rows[part.key] = {}
            for method in METHODS:
                print(f"{kit.key}.{part.key}: {method}", flush=True)
                paths = draw_part(provider, kit, part, method, anchor, kit_dir / part.key / method)
                rows[part.key][method] = [str(p) for p in paths]
        contact_sheet(anchor, rows, kit_dir / "style.png")
        print(f"wrote {kit_dir / 'style.png'}", flush=True)
    print(f"anchors alone: {seconds:.0f} GPU-seconds")


def contact_sheet(anchor: Path, rows: dict[str, dict[str, list[str]]], target: Path) -> None:
    """One row per part: the anchor, then each method's candidates."""
    columns = 1 + len(METHODS) * CANDIDATES
    sheet = Image.new("RGB", (columns * THUMB, len(rows) * (THUMB + LABEL)), "white")
    pen = ImageDraw.Draw(sheet)
    for y, (key, methods) in enumerate(rows.items()):
        top = y * (THUMB + LABEL)
        pen.text((4, top + 4), f"{key}: anchor", fill="black")
        _paste(sheet, anchor, 0, top + LABEL)
        x = 1
        for method in METHODS:
            for i, path in enumerate(methods[method]):
                pen.text((x * THUMB + 4, top + 4), f"{method}/{i}", fill="black")
                _paste(sheet, Path(path), x, top + LABEL)
                x += 1
    sheet.save(target)


def _paste(sheet: Image.Image, path: Path, column: int, top: int) -> None:
    with Image.open(path) as image:
        sheet.paste(image.convert("RGB").resize((THUMB, THUMB)), (column * THUMB, top))


def mesh(provider: Provider, out: Path, method: str, picks: dict[str, str]) -> None:
    """Each part's picked image as a raw mesh. `--pick wall.door=text/1` overrides the method and candidate."""
    for kit in KITS:
        for part in kit.parts:
            name = f"{kit.key}.{part.key}"
            chosen_method, candidate = picks.get(name, f"{method}/0").split("/")
            folder = out / kit.key / part.key
            images = sorted((folder / chosen_method).glob("*.png"))
            target = folder / "mesh"
            if (target / "raw.glb").is_file():
                print(f"{name}: already meshed", flush=True)
                continue
            made = provider.generate_mesh(
                images[int(candidate)],
                MeshParams(seed=SEED, target_triangles=TARGET_TRIANGLES, pipeline_type=PIPELINE_TYPE),
                target,
            )
            (target / "made.json").write_text(json.dumps(
                {"from": str(images[int(candidate)]), "gpu_seconds": made.gpu_seconds, "stats": made.stats},
                indent=2), encoding="utf-8")
            print(f"{name}: {made.gpu_seconds:.0f} GPU-seconds", flush=True)


def footprint_yaw(vertices: np.ndarray) -> float:
    """The turn about up (+Y) giving the smallest footprint, in degrees from -45 to 45.

    0 means the object is square to the axes. A wall meshed turned 30 degrees
    has no box that fits it, whatever the stretch.
    """
    xz = vertices[:, [0, 2]]
    best, best_area = 0.0, float("inf")
    for degrees in range(-45, 45, YAW_STEP_DEGREES):
        angle = np.radians(degrees)
        c, s = np.cos(angle), np.sin(angle)
        turned = xz @ np.array([[c, -s], [s, c]])
        area = float(np.prod(turned.max(axis=0) - turned.min(axis=0)))
        if area < best_area:
            best, best_area = float(degrees), area
    return best


def turn(vertices: np.ndarray, degrees: float) -> np.ndarray:
    """vertices turned about +Y by the angle footprint_yaw found."""
    angle = np.radians(degrees)
    c, s = np.cos(angle), np.sin(angle)
    return vertices @ np.array([[c, 0, -s], [0, 1, 0], [s, 0, c]])


def stretch_to_box(extent: np.ndarray, box: tuple[float, float, float]) -> dict[str, float]:
    """The scale per axis to fit `box`, beyond the best uniform scale.

    The longer horizontal side is taken as the box's width. 0.10 on an axis
    means that axis stretched 10% more than a uniform scale would.
    """
    width, depth = sorted((float(extent[0]), float(extent[2])), reverse=True)
    wanted = np.array(box)
    scale = wanted / np.array([width, float(extent[1]), depth])
    relative = scale / np.prod(scale) ** (1 / 3)
    return {"width": round(float(relative[0] - 1), 3), "height": round(float(relative[1] - 1), 3),
            "depth": round(float(relative[2] - 1), 3), "worst": round(float(np.abs(relative - 1).max()), 3)}


def end_faces(vertices: np.ndarray, extent: np.ndarray) -> dict[str, float]:
    """How flat each end is, where two pieces would meet: the share of the end's
    height the vertices within 2% of the width reach. 1.0 reaches the full height."""
    axis = 0 if extent[0] >= extent[2] else 2
    low, high = vertices[:, axis].min(), vertices[:, axis].max()
    near = 0.02 * (high - low)
    height = max(float(extent[1]), 1e-9)

    def reach(mask: np.ndarray) -> float:
        heights = vertices[mask, 1]
        return round(float((heights.max() - heights.min()) / height), 3) if len(heights) else 0.0

    return {"low_end": reach(vertices[:, axis] <= low + near), "high_end": reach(vertices[:, axis] >= high - near)}


def load_vertices(path: Path) -> np.ndarray:
    scene = trimesh.load(path, force="scene")
    meshes = [g.copy().apply_transform(scene.graph.get(node)[0])
              for node in scene.graph.nodes_geometry
              for g in [scene.geometry[scene.graph.get(node)[1]]]]
    return np.vstack([m.vertices for m in meshes])


def measure(glb: Path, box: tuple[float, float, float] | None) -> dict[str, Any]:
    vertices = load_vertices(glb)
    yaw = footprint_yaw(vertices)
    square = turn(vertices, yaw)
    extent = vertices.max(axis=0) - vertices.min(axis=0)
    square_extent = square.max(axis=0) - square.min(axis=0)
    # A stray sliver stretches the box (F25): what the extent is without the far 0.5% each way
    trimmed = np.percentile(square, 99.5, axis=0) - np.percentile(square, 0.5, axis=0)
    report: dict[str, Any] = {
        "yaw_degrees": yaw,
        "extent": [round(float(v), 4) for v in extent],
        "square_extent": [round(float(v), 4) for v in square_extent],
        "sliver_share": round(float((square_extent / np.maximum(trimmed, 1e-9)).max() - 1), 3),
    }
    if box:
        report["stretch_as_generated"] = stretch_to_box(extent, box)
        report["stretch_once_squared"] = stretch_to_box(square_extent, box)
        report["end_faces"] = end_faces(square, square_extent)
    return report


def fitted_piece(glb: Path, box: tuple[float, float, float], yaw: float, x: float) -> trimesh.Scene:
    """The mesh turned square, scaled to its box and set with its low corner at (x, 0, 0)."""
    scene = trimesh.load(glb, force="scene")
    turned = trimesh.transformations.rotation_matrix(np.radians(yaw), [0, 1, 0])
    flat = scene.copy()
    flat.apply_transform(turned)
    low, high = flat.bounds
    extent = high - low
    swap = extent[2] > extent[0]  # the wall's long side runs along Z: a quarter turn puts it along X
    if swap:
        flat.apply_transform(trimesh.transformations.rotation_matrix(np.pi / 2, [0, 1, 0]))
        low, high = flat.bounds
        extent = high - low
    scale = np.diag([box[0] / extent[0], box[1] / extent[1], box[2] / extent[2], 1.0])
    flat.apply_transform(trimesh.transformations.translation_matrix(-low))
    flat.apply_transform(scale)
    flat.apply_transform(trimesh.transformations.translation_matrix([x, 0, 0]))
    return flat


def assemble(pieces: list[tuple[Path, tuple[float, float, float], float]], target: Path) -> None:
    """The pieces side by side along +X, touching, each fitted to its box."""
    assembled = trimesh.Scene()
    x = 0.0
    for glb, box, yaw in pieces:
        assembled.add_geometry(fitted_piece(glb, box, yaw, x))
        x += box[0] + TILE_GAP
    assembled.export(target)


def render(glb: Path, target: Path, blender: str) -> None:
    """Four views of `glb` in one strip, by the catalog's own turntable script."""
    frames = 4
    size = 384
    with tempfile.TemporaryDirectory() as folder:
        job = Path(folder) / "job.json"
        job.write_text(json.dumps({"input": str(glb), "frames_dir": str(Path(folder) / "frames"),
                                   "frames": frames, "size": size, "samples": 16}), encoding="utf-8")
        subprocess.run(blender_command(blender, TURNTABLE, job), check=True, capture_output=True, timeout=600)
        strip = Image.new("RGB", (size * frames, size), "lightgrey")
        for i in range(frames):
            with Image.open(Path(folder) / "frames" / f"frame_{i}.png") as image:
                frame = image.convert("RGBA")  # a transparent background: dark assets stay visible
                strip.paste(frame, (size * i, 0), frame)
    strip.save(target)


def fit(out: Path, blender: str | None) -> None:
    report: dict[str, Any] = {}
    for kit in KITS:
        pieces = []
        for part in kit.parts:
            glb = out / kit.key / part.key / "mesh" / "raw.glb"
            if not glb.is_file():
                continue
            measured = measure(glb, part.box)
            report[f"{kit.key}.{part.key}"] = measured
            if part.box:
                pieces.append((glb, part.box, measured["yaw_degrees"]))
            if blender:
                render(glb, glb.with_name("views.png"), blender)
        if pieces:
            whole = out / kit.key / "assembled.glb"
            assemble(pieces, whole)
            if blender:
                render(whole, whole.with_suffix(".png"), blender)
    (out / "fit.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("phase", choices=("draw", "mesh", "fit"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--provider", default="trellis2")
    parser.add_argument("--anchor", type=int, default=0, help="which anchor candidate the parts are drawn from")
    parser.add_argument("--method", choices=METHODS, default="both")
    parser.add_argument("--pick", action="append", default=[], help="kit.part=method/candidate, e.g. wall.door=text/1")
    parser.add_argument("--no-render", action="store_true", help="fit: measure only, skip Blender")
    args = parser.parse_args()

    settings = get_settings()
    args.out.mkdir(parents=True, exist_ok=True)
    if args.phase == "fit":
        fit(args.out, None if args.no_render else blender_executable(settings))
        return
    provider = build_providers(settings)[args.provider]
    health = provider.health()
    if not health.ok:
        raise SystemExit(f"{args.provider} is not ready: {health.detail}")
    if args.phase == "draw":
        draw(provider, args.out, args.anchor)
    else:
        mesh(provider, args.out, args.method, dict(pick.split("=", 1) for pick in args.pick))


if __name__ == "__main__":
    main()
