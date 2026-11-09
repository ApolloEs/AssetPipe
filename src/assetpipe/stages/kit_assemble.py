"""Kit assemble stage: a kit whose parts have all stopped -> kit.glb, its turntable and kit.json.

A job-level task, enqueued by settle_job when a kit reaches KIT_REVIEW. The
kit gate waits for it: until it is done the gate shows the parts but offers no
Accept, since a person must see the parts together before shipping them.

1. The shipped parts: the newest row for each of the plan's parts, if cataloged.
2. Blender places them (blender/assemble.py): where the plan says, or in a
   line. Each part is one mesh, placed as many times as it is used.
3. The turntable, rendered like a part's (stages/catalog.py).
4. K4 and K5, from what Blender measured, and kit.json.

Only a kit still at the kit gate, made of the same parts, takes the result:
one sent back to redo a part meanwhile is assembled again when it returns.
A Blender failure fails the task (retried, then dead); the kit stays at the
gate, which says so and offers to assemble again.
"""

from __future__ import annotations

import json
from typing import Any

from sqlalchemy import Connection, text

from assetpipe.config import PROJECT_ROOT
from assetpipe.contract import CONTRACT_VERSION
from assetpipe.contract.asset import read_gltf_json
from assetpipe.contract.clauses.optimized import triangle_count
from assetpipe.kits.assembly import (
    ShippedPart,
    checks_json,
    kit_checks,
    kit_json,
    layout_for,
)
from assetpipe.parts import LATEST_KIT_PARTS
from assetpipe.queue.tasks import Outcome
from assetpipe.stages.catalog import render_turntable
from assetpipe.stages.normalize import blender_command, blender_executable
from assetpipe.worker.stage import StageContext, run_subprocess

ASSEMBLE_SCRIPT = PROJECT_ROOT / "blender" / "assemble.py"
ASSEMBLE_TIMEOUT_SECONDS = 300.0


class AssembleFailed(RuntimeError):
    """Blender exited cleanly but left no kit.glb or no measurements."""


def shipped_parts(conn: Connection, job_id: Any) -> list[ShippedPart]:
    """The kit's cataloged parts, in plan order, as the assets row holds them."""
    rows = conn.execute(
        text(
            f"""
            SELECT l.*, a.glb_path, a.fbx_path, a.thumbnail_path, a.lods, a.tris_after, a.output_licence
            FROM ({LATEST_KIT_PARTS}) l JOIN assets a ON a.part_job_id = l.id
            WHERE l.status = 'CATALOGED'
            ORDER BY l.plan_order
            """
        ),
        {"id": job_id},
    ).all()
    return [
        ShippedPart(
            part_id=str(row.id), key=row.key, name=row.name, profile=row.profile,
            size_m=row.declared_size_meters, count=row.kit_part.get("count", 1), pivot=row.kit_part["pivot"],
            box_m=row.kit_part.get("box_m"), placements=row.kit_part.get("placements") or [],
            glb=row.glb_path, fbx=row.fbx_path, thumbnail=row.thumbnail_path, lods=row.lods,
            triangles=row.tris_after, output_licence=row.output_licence,
        )
        for row in rows
    ]


def kit_assemble(ctx: StageContext) -> Outcome:
    job_id = ctx.lease.job_id
    with ctx.engine.connect() as conn:
        job = conn.execute(
            text(
                """
                SELECT j.status, j.prompt, j.source_image ->> 'licence' AS source_licence,
                       m.manifest, m.assembled_glb_path
                FROM jobs j JOIN kit_manifests m ON m.job_id = j.id WHERE j.id = :id
                """
            ),
            {"id": job_id},
        ).one_or_none()
        if job is None or job.status != "KIT_REVIEW" or job.assembled_glb_path is not None:
            return Outcome()  # sent back, killed, or already assembled by an earlier attempt
        parts = shipped_parts(conn, job_id)
    if not parts:
        return Outcome()  # a kit reaches the gate with at least one asset: nothing to show otherwise

    layout = layout_for(parts)
    kit_glb = ctx.workdir / "kit.glb"
    result_file = ctx.workdir / "assembly.json"
    job_file = ctx.workdir / "assemble.json"
    job_file.write_text(
        json.dumps({
            "parts": [{"key": p.key, "glb": str(ctx.absolute(p.glb)), "placements": list(p.placements)}
                      for p in parts],
            "layout": layout, "output": str(kit_glb), "result": str(result_file),
        }),
        encoding="utf-8",
    )
    run_subprocess(blender_command(blender_executable(ctx.settings), ASSEMBLE_SCRIPT, job_file), ctx,
                   log_name="assemble", timeout=ASSEMBLE_TIMEOUT_SECONDS)
    if not kit_glb.is_file() or not result_file.is_file():
        raise AssembleFailed("Blender exited cleanly but wrote no kit.glb")
    assembly = json.loads(result_file.read_text(encoding="utf-8"))
    ctx.check()

    turntable = render_turntable(ctx, kit_glb)
    ctx.check()

    plan = job.manifest
    checks = kit_checks([p["key"] for p in plan.get("parts", [])], assembly["parts"])
    gltf = read_gltf_json(kit_glb)
    files = {"kit_glb": ctx.relative(kit_glb), "turntable": ctx.relative(turntable)}
    manifest = kit_json(job_id=str(job_id), prompt=job.prompt, plan=plan, parts=parts, layout=layout,
                        measured=assembly["parts"], files=files, checks=checks, source_licence=job.source_licence)
    manifest["assembled"] = {"size_m": assembly["size_m"], "nodes": len(gltf.get("nodes", [])),
                             "meshes": len(gltf.get("meshes", [])), "triangles": triangle_count(gltf)}
    kit_file = ctx.workdir / "kit.json"
    kit_file.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    part_ids = sorted(p.part_id for p in parts)

    def apply(conn: Connection) -> None:
        still = conn.execute(
            text(
                f"""
                SELECT j.status, ARRAY(SELECT l.id::text FROM ({LATEST_KIT_PARTS}) l
                                       WHERE l.status = 'CATALOGED' ORDER BY l.id) AS parts
                FROM jobs j WHERE j.id = :id FOR UPDATE
                """
            ),
            {"id": job_id},
        ).one()
        if still.status != "KIT_REVIEW" or sorted(still.parts) != part_ids:
            return  # sent back meanwhile: the kit is assembled again once it returns
        conn.execute(
            text(
                """
                UPDATE kit_manifests SET assembled_glb_path = :glb, thumbnail_path = :thumb, manifest_path = :kit,
                       layout = :layout, checks = CAST(:checks AS jsonb), contract_version = :version
                WHERE job_id = :id AND assembled_glb_path IS NULL
                """
            ),
            {"glb": files["kit_glb"], "thumb": files["turntable"], "kit": ctx.relative(kit_file),
             "layout": layout, "checks": json.dumps(checks_json(checks)), "version": CONTRACT_VERSION,
             "id": job_id},
        )

    return Outcome(apply=apply)
