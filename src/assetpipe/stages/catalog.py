"""Catalog stage: a verified, optimized part -> a finished catalog entry.

Gathers what ships into this attempt's workdir (the only place a stage may
write, so a lost lease deletes it all): the optimized GLB, one more per level
of its LOD chain, the FBX holding every level, and a
Cycles turntable in the asset's own baked materials, rendered by
blender/turntable.py and stitched into one strip. Then writes the assets row and finishes the part and the job.

Before/after numbers compare what the generator delivered with what ships,
so the catalog shows what the whole pipeline did. The rest of the catalog
entry's provenance (prompt, seed, provider, model version, gate decisions,
cost) is joined from the tables that already hold it.

A render failure fails the task (retried, then dead): a crashed renderer is a
tool problem, not a verdict about the asset.
"""

from __future__ import annotations

import json
import shutil
from collections.abc import Mapping
from pathlib import Path

from PIL import Image
from sqlalchemy import Connection, text

from assetpipe.config import PROJECT_ROOT
from assetpipe.contract.asset import read_gltf_json
from assetpipe.contract.clauses.optimized import triangle_count
from assetpipe.providers.base import Provider
from assetpipe.queue.tasks import Outcome
from assetpipe.stages.normalize import blender_command, blender_executable
from assetpipe.worker.stage import Stage, StageContext, run_subprocess

TURNTABLE_SCRIPT = PROJECT_ROOT / "blender" / "turntable.py"
TURNTABLE_FRAMES = 8  # 45 degrees apart
TURNTABLE_SIZE = 256
TURNTABLE_SAMPLES = 32
TURNTABLE_TIMEOUT_SECONDS = 300.0


class CatalogFailed(RuntimeError):
    """The entry could not be built: a missing render, an unknown licence."""


def make_catalog_stage(providers: Mapping[str, Provider]) -> Stage:
    """Providers are needed only for their declared output licence."""

    def catalog(ctx: StageContext) -> Outcome:
        part_id, job_id = ctx.lease.part_job_id, ctx.lease.job_id
        with ctx.engine.connect() as conn:
            part = conn.execute(
                text(
                    """
                    SELECT p.status, p.raw_mesh_path, p.raw_tri_count,
                           p.normalized_fbx_path, p.optimized_glb_path,
                           p.normalized_lods, p.optimized_lods, j.provider
                    FROM part_jobs p JOIN jobs j ON j.id = p.job_id
                    WHERE p.id = :id
                    """
                ),
                {"id": part_id},
            ).one()

        if part.status != "PROCESSING" or part.optimized_glb_path is None:
            return Outcome()  # stopped or rejected meanwhile: nothing to catalog

        provider = providers.get(part.provider)
        licence = provider.capabilities().output_licence if provider else None
        if not licence:
            # F1 already passed in validate, so this is a bug, not a verdict.
            raise CatalogFailed(f"no output licence known for provider {part.provider!r}")

        glb = ctx.workdir / "asset.glb"
        fbx = ctx.workdir / "asset.fbx"
        shutil.copyfile(ctx.absolute(part.optimized_glb_path), glb)
        shutil.copyfile(ctx.absolute(part.normalized_fbx_path), fbx)
        lods = _ship_levels(ctx, part.normalized_lods, part.optimized_lods)
        turntable = render_turntable(ctx, glb)  # LOD0: the catalog shows the asset at its best
        ctx.check()

        entry = {
            "part_job_id": part_id,
            "glb_path": ctx.relative(glb),
            "fbx_path": ctx.relative(fbx),
            "thumbnail_path": ctx.relative(turntable),
            # Generator vs shipped: what the whole pipeline did.
            "tris_before": part.raw_tri_count,
            "tris_after": triangle_count(read_gltf_json(glb)),
            "bytes_before": ctx.absolute(part.raw_mesh_path).stat().st_size,
            "bytes_after": glb.stat().st_size,
            "output_licence": licence,
            "lods": None if lods is None else json.dumps(lods),
        }

        def apply(conn: Connection) -> None:
            conn.execute(
                text(
                    """
                    INSERT INTO assets (part_job_id, glb_path, fbx_path, thumbnail_path,
                                        tris_before, tris_after, bytes_before, bytes_after,
                                        output_licence, lods)
                    VALUES (:part_job_id, :glb_path, :fbx_path, :thumbnail_path,
                            :tris_before, :tris_after, :bytes_before, :bytes_after,
                            :output_licence, CAST(:lods AS jsonb))
                    """
                ),
                entry,
            )
            conn.execute(
                text("UPDATE part_jobs SET status = 'CATALOGED' WHERE id = :id AND status = 'PROCESSING'"),
                {"id": part_id},
            )
            # The job is done once every part is cataloged. In single mode: now.
            conn.execute(
                text(
                    """
                    UPDATE jobs SET status = 'DONE'
                    WHERE id = :id AND status = 'IN_PROGRESS'
                      AND NOT EXISTS (
                          SELECT 1 FROM part_jobs WHERE job_id = :id AND status <> 'CATALOGED'
                      )
                    """
                ),
                {"id": job_id},
            )

        return Outcome(apply=apply)  # the last stage: nothing comes after

    return catalog


def _ship_levels(ctx: StageContext, normalized: list | None, optimized: list | None) -> list[dict] | None:
    """Copy each optimized level after LOD0 beside asset.glb, and describe it.

    None when the part has no levels on record (normalized before migration
    0012), [] when it has none to ship (decision 0011).
    """
    if normalized is None or optimized is None:
        return None
    sizes = {made["level"]: made["texture_size"] for made in normalized}
    shipped = []
    for made in optimized:
        path = ctx.workdir / f"asset_lod{made['level']}.glb"
        shutil.copyfile(ctx.absolute(made["glb"]), path)
        shipped.append({
            "level": made["level"],
            "glb_path": ctx.relative(path),
            "triangles": triangle_count(read_gltf_json(path)),
            "bytes": path.stat().st_size,
            "texture_size": sizes.get(made["level"]),
        })
    return shipped


def render_turntable(ctx: StageContext, glb: Path) -> Path:
    """Render the frames in Blender, then stitch them into one strip."""
    frames_dir = ctx.workdir / "frames"
    job_file = ctx.workdir / "turntable.json"
    job_file.write_text(
        json.dumps(
            {
                "input": str(glb),
                "frames_dir": str(frames_dir),
                "frames": TURNTABLE_FRAMES,
                "size": TURNTABLE_SIZE,
                "samples": TURNTABLE_SAMPLES,
            }
        ),
        encoding="utf-8",
    )
    run_subprocess(
        blender_command(blender_executable(ctx.settings), TURNTABLE_SCRIPT, job_file),
        ctx,
        log_name="turntable",
        timeout=TURNTABLE_TIMEOUT_SECONDS,
    )

    frames = [frames_dir / f"frame_{i}.png" for i in range(TURNTABLE_FRAMES)]
    missing = [f.name for f in frames if not f.is_file()]
    if missing:
        raise CatalogFailed(f"Blender exited cleanly but did not render {', '.join(missing)}")

    strip = Image.new("RGBA", (TURNTABLE_SIZE * TURNTABLE_FRAMES, TURNTABLE_SIZE))
    for i, frame in enumerate(frames):
        with Image.open(frame) as image:
            strip.paste(image.convert("RGBA"), (TURNTABLE_SIZE * i, 0))
    turntable = ctx.workdir / "turntable.png"
    strip.save(turntable)
    shutil.rmtree(frames_dir)  # the strip is the deliverable
    return turntable
