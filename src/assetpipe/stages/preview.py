"""Preview stage: the raw mesh -> four rendered views for the asset gate and its judge.

Enqueued by the mesh stage with its result. Runs on the general worker:
Blender's Cycles on the CPU (addendum 5), blender/turntable.py with 4 frames a
quarter turn apart (front, right, back, left), few samples. The mesh is turned
upright first, with the up direction the generator reported, so the views show
what normalize would start from; a wrong report shows as a mesh lying down.

The gate never waits for it: the page shows the views once they exist. When
the job is judged (gate_mode suggest or auto), this stage enqueues the asset
judge, which needs the views.

The write is guarded: only a part still at the asset gate with the same raw
mesh takes the views. A regenerate meanwhile replaced the mesh, and its own
preview task renders the new one.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path

from sqlalchemy import Connection, text

from assetpipe.config import PROJECT_ROOT
from assetpipe.judge.core import PREVIEW_VIEWS
from assetpipe.queue.tasks import NewTask, Outcome, enqueue
from assetpipe.stages.normalize import blender_command, blender_executable
from assetpipe.worker.stage import StageContext, run_subprocess

PREVIEW_SCRIPT = PROJECT_ROOT / "blender" / "turntable.py"
PREVIEW_SIZE = 512
PREVIEW_SAMPLES = 8  # denoised: enough to read a shape
PREVIEW_TIMEOUT_SECONDS = 600.0


class PreviewFailed(RuntimeError):
    """Blender ran but did not render every view."""


def write_preview_job(job_file: Path, glb: Path, up_axis: str | None, frames_dir: Path) -> None:
    job = {"input": str(glb), "frames_dir": str(frames_dir), "frames": len(PREVIEW_VIEWS),
           "size": PREVIEW_SIZE, "samples": PREVIEW_SAMPLES}
    if up_axis:
        job["up_axis"] = up_axis
    job_file.write_text(json.dumps(job), encoding="utf-8")


def rendered_views(frames_dir: Path) -> list[Path]:
    """The frames, in PREVIEW_VIEWS order, or PreviewFailed naming what is missing."""
    frames = [frames_dir / f"frame_{i}.png" for i in range(len(PREVIEW_VIEWS))]
    missing = [f.name for f in frames if not f.is_file()]
    if missing:
        raise PreviewFailed(f"Blender exited cleanly but did not render {', '.join(missing)}")
    return frames


def preview(ctx: StageContext) -> Outcome:
    with ctx.engine.connect() as conn:
        part = conn.execute(
            text(
                """
                SELECT p.raw_mesh_path, p.raw_up_axis, p.status, j.gate_mode
                FROM part_jobs p JOIN jobs j ON j.id = p.job_id WHERE p.id = :id
                """
            ),
            {"id": ctx.lease.part_job_id},
        ).one()
    if part.status != "ASSET_REVIEW" or part.raw_mesh_path is None:
        return Outcome()  # decided, or regenerated, before its preview: nothing to show

    frames_dir = ctx.workdir / "frames"
    job_file = ctx.workdir / "preview.json"
    write_preview_job(job_file, ctx.absolute(part.raw_mesh_path), part.raw_up_axis, frames_dir)
    run_subprocess(
        blender_command(blender_executable(ctx.settings), PREVIEW_SCRIPT, job_file),
        ctx, log_name="preview", timeout=PREVIEW_TIMEOUT_SECONDS,
    )
    views = []
    for view, frame in zip(PREVIEW_VIEWS, rendered_views(frames_dir), strict=True):
        kept = ctx.workdir / f"preview_{view}.png"
        frame.replace(kept)
        views.append(ctx.relative(kept))
    shutil.rmtree(frames_dir)
    ctx.check()

    def apply(conn: Connection) -> None:
        written = conn.execute(
            text(
                """
                UPDATE part_jobs SET preview_paths = CAST(:views AS jsonb)
                WHERE id = :id AND status = 'ASSET_REVIEW' AND raw_mesh_path = :mesh
                """
            ),
            {"views": json.dumps(views), "id": ctx.lease.part_job_id, "mesh": part.raw_mesh_path},
        ).rowcount
        # The judge sees what the gate shows: only views that were stored
        if written and part.gate_mode != "manual":
            enqueue(conn, NewTask("judge", ctx.lease.job_id, ctx.lease.part_job_id))

    return Outcome(apply=apply)
