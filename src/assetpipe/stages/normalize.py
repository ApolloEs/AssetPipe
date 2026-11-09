"""Normalize stage: the accepted raw mesh -> a mesh that meets its profile.

Runs blender/normalize.py in Blender as a subprocess (spec: subprocess, never
`import bpy`, so the project's Python is not pinned to Blender's). Everything
the script needs goes in a job file in the attempt's workdir; everything it
produces comes back there, along with a result file.

run_subprocess kills Blender the moment the lease is lost (addendum 3b), and
the worker then deletes the workdir, so a half-written export never survives.

The turntable is not rendered here but in the catalog stage, so that only
assets that pass validation pay for a Cycles render.
"""

from __future__ import annotations

import json
import logging
import shutil
from dataclasses import replace
from pathlib import Path

from sqlalchemy import Connection, text

from assetpipe.config import PROJECT_ROOT, Settings
from assetpipe.contract.clauses.lods import MIN_LEVEL_TRIANGLES
from assetpipe.contract.profile import load_profile
from assetpipe.kits.density import kit_density, kit_texture_size
from assetpipe.parts import PROFILE, SIZE
from assetpipe.queue.tasks import NewTask, Outcome
from assetpipe.stages.optimize import gltfpack_executable
from assetpipe.worker.stage import StageContext, run_subprocess

log = logging.getLogger(__name__)

BLENDER_SCRIPT = PROJECT_ROOT / "blender" / "normalize.py"
# Fixtures take ~15 s; this only catches a Blender that has hung.
BLENDER_TIMEOUT_SECONDS = 600.0
# A grid part turned no more than this is squared to the axes before its box
# fit: 1 degree cost the spike's door 6% of extra depth (decision 0016)
SQUARE_UP_DEGREES = 5.0


class NormalizeFailed(RuntimeError):
    """Blender ran but did not produce what the script promises."""


def blender_executable(settings: Settings) -> str:
    """BLENDER_BIN as a path or a name on PATH, or a clear message."""
    found = shutil.which(settings.blender_bin) or (
        settings.blender_bin if Path(settings.blender_bin).is_file() else None
    )
    if found is None:
        raise NormalizeFailed(
            f"Blender not found at {settings.blender_bin!r}: set BLENDER_BIN in .env"
        )
    return found


def blender_command(blender: str, script: Path, job_file: Path) -> list[str]:
    return [
        blender,
        "--background",
        "--factory-startup",  # ignore the user's own Blender settings and add-ons
        "--python-exit-code", "1",  # otherwise a script that raises still exits 0
        "--python", str(script),
        "--", str(job_file),
    ]


def normalize(ctx: StageContext) -> Outcome:
    part_id, job_id = ctx.lease.part_job_id, ctx.lease.job_id
    with ctx.engine.connect() as conn:
        part = conn.execute(
            text(
                f"""
                SELECT p.raw_mesh_path, p.raw_up_axis, p.raw_front, p.kit_part, {SIZE} AS declared_size_meters,
                       {PROFILE} AS profile
                FROM part_jobs p JOIN jobs j ON j.id = p.job_id
                WHERE p.id = :id
                """
            ),
            {"id": part_id},
        ).one()
        # A kit's parts share one texture detail: every part still in it counts
        siblings = conn.execute(
            text("SELECT profile, declared_size_meters FROM part_jobs WHERE job_id = :job "
                 "AND kit_part IS NOT NULL AND status NOT IN ('REJECTED', 'KILLED')"),
            {"job": job_id},
        ).all() if part.kit_part is not None else []

    if part.raw_up_axis is None:
        # Only a part accepted before migration 0003 can be here. Never guess:
        # send it back to the asset gate, where the reviewer chooses.
        return Outcome(apply=lambda conn: _back_to_review(conn, part_id))

    profile = load_profile(part.profile, ctx.settings.profiles_dir)
    kit = None
    if part.kit_part is not None:
        # A kit part: its plan's pivot, its grid box if any, and a texture
        # sized to its share of the kit's one density (kits/density.py)
        density = kit_density([(load_profile(row.profile, ctx.settings.profiles_dir), row.declared_size_meters)
                               for row in siblings] or [(profile, part.declared_size_meters)])
        profile = replace(profile, texture_size=kit_texture_size(profile, part.declared_size_meters, density))
        box = part.kit_part.get("box_m")
        kit = {
            "pivot": part.kit_part["pivot"],
            "box_m": [box["width"], box["height"], box["depth"]] if box else None,
            "square_up_degrees": SQUARE_UP_DEGREES,
        }
    blender = blender_executable(ctx.settings)
    outputs = {
        "output_glb": ctx.workdir / "normalized.glb",
        "output_fbx": ctx.workdir / "normalized.fbx",
        "result": ctx.workdir / "result.json",
    }
    # One file per level after LOD0 the profile asks for. A mesh too small for
    # some of them gets fewer; result.json says which were made (decision 0011).
    level_files = [ctx.workdir / f"normalized_lod{n}.glb" for n in range(1, len(profile.lods))]
    job_file = ctx.workdir / "job.json"
    job_file.write_text(
        json.dumps(
            {
                "input": str(ctx.absolute(part.raw_mesh_path)),
                **{key: str(path) for key, path in outputs.items()},
                "output_lods": [str(path) for path in level_files],
                "min_level_triangles": MIN_LEVEL_TRIANGLES,
                # meshoptimizer simplifies the levels, through gltfpack
                "gltfpack": gltfpack_executable(ctx.settings) if level_files else None,
                "declared_size_meters": part.declared_size_meters,
                "up_axis": part.raw_up_axis,
                # The side to turn to face forward; None (accepted before
                # migration 0015) leaves it as generated
                "front": part.raw_front,
                "profile": profile.to_json(),
                **({"kit": kit} if kit else {}),
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    run_subprocess(
        blender_command(blender, BLENDER_SCRIPT, job_file),
        ctx,
        log_name="blender",
        timeout=BLENDER_TIMEOUT_SECONDS,
    )

    # Exit code 0 is not proof: check the promised outputs actually exist.
    for path in outputs.values():
        if not path.is_file() or path.stat().st_size == 0:
            raise NormalizeFailed(f"Blender exited cleanly but wrote no {path.name}")
    result = json.loads(outputs["result"].read_text(encoding="utf-8"))
    levels = [_level(ctx, made, level_files) for made in result.get("lods", [])]
    ctx.check()

    glb = ctx.relative(outputs["output_glb"])
    fbx = ctx.relative(outputs["output_fbx"])
    triangles = int(result["triangles_after"])
    bake = result.get("bake", {})
    log.info(
        "part %s normalized: %s -> %s triangles; baked %spx%s in %ss; levels after LOD0: %s",
        part_id, result.get("triangles_before"), triangles, bake.get("size"),
        " with alpha" if bake.get("alpha") else "", round(sum(bake.get("seconds", {}).values()), 1),
        ", ".join(str(level["triangles"]) for level in levels) or "none",
    )
    if "grip" in result:
        grip = result["grip"]
        log.info("part %s grip: %s", part_id,
                 f"found at {grip['height']:.3f} (width {grip['ratio']:.2f} of the widest)" if grip["found"]
                 else "no clear handle, origin at the base")

    def apply(conn: Connection) -> None:
        conn.execute(
            text(
                """
                UPDATE part_jobs SET
                    normalized_glb_path = :glb,
                    normalized_fbx_path = :fbx,
                    normalized_tri_count = :triangles,
                    normalized_lods = CAST(:levels AS jsonb),
                    fit = CAST(:fit AS jsonb)
                WHERE id = :id AND status = 'PROCESSING'
                """
            ),
            {"glb": glb, "fbx": fbx, "triangles": triangles, "levels": json.dumps(levels), "id": part_id,
             "fit": json.dumps(result["fit"]) if "fit" in result else None},
        )

    # Validate checks the part is still PROCESSING before doing anything.
    return Outcome(apply=apply, next_tasks=[NewTask("validate", job_id, part_id)])


def _level(ctx: StageContext, made: dict, level_files: list[Path]) -> dict:
    """One level from result.json, checked against the file it promises."""
    level = int(made["level"])
    if not 1 <= level <= len(level_files):
        raise NormalizeFailed(f"Blender reported LOD{level}, which the profile does not ask for")
    path = level_files[level - 1]
    if not path.is_file() or path.stat().st_size == 0:
        raise NormalizeFailed(f"Blender reported LOD{level} but wrote no {path.name}")
    return {
        "level": level,
        "share": made["share"],
        "target": int(made["target"]),
        "triangles": int(made["triangles"]),
        "texture_size": int(made["texture_size"]),
        "glb": ctx.relative(path),
    }


def _back_to_review(conn: Connection, part_id) -> None:
    conn.execute(
        text(
            """
            UPDATE part_jobs SET status = 'ASSET_REVIEW'
            WHERE id = :id AND status = 'PROCESSING' AND raw_up_axis IS NULL
            """
        ),
        {"id": part_id},
    )
