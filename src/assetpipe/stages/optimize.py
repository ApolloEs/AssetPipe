"""Optimize stage: the validated mesh -> a smaller, faster file for engines.

Runs gltfpack (spec stage 8) as a lease-aware subprocess: vertex-cache
optimisation and attribute quantisation (KHR_mesh_quantization), emitting
standard glTF any compliant loader reads. Then, per addendum 7, Khronos
glTF-Validator checks the optimized file again, format only, P1 checks that
no triangle was lost, and E3 that every baked map is still there.

Why format only: quantization stores positions as integers and puts the
de-quantizing scale and offset on the node, so the mesh contract's A4
("transforms applied") would fail here by design. The full contract already
judged the normalized file; this file is judged on what optimization could
have broken.

A failed check quarantines the part, exactly as in validate: it is a verdict
about this output, not a crashed tool.

Deliberately off in Phase 1:
- meshopt compression (gltfpack -cc): much smaller files, but glTF-Validator
  cannot read them, so they could not be verified. Planned as an interface
  option for users who must meet a file-size limit: an extra, separately
  labelled download, with this validated file staying the canonical one.
- KTX2 textures (-tc): the baked PNGs ship as they are. glTF-Validator
  cannot check KHR_texture_basisu, so KTX2 belongs with -cc as an optional
  download, not the canonical file.
"""

from __future__ import annotations

import json
import logging
import shutil
import struct
from dataclasses import replace
from pathlib import Path

from sqlalchemy import Connection, text

from assetpipe.config import Settings
from assetpipe.contract.asset import read_gltf_json
from assetpipe.contract.clauses.format import format_clause
from assetpipe.contract.clauses.optimized import p1_triangles_preserved
from assetpipe.contract.clauses.texturing import required_maps_clause
from assetpipe.contract.profile import load_profile
from assetpipe.contract.report import ClauseResult, Verdict
from assetpipe.parts import PROFILE
from assetpipe.queue.tasks import NewTask, Outcome
from assetpipe.stages.verdict import quarantine, record_results, run_gltf_validator
from assetpipe.worker.stage import StageContext, run_subprocess

log = logging.getLogger(__name__)

GLTFPACK_TIMEOUT_SECONDS = 120.0


class OptimizeFailed(RuntimeError):
    """gltfpack could not be run, or ran without producing its file."""


def gltfpack_executable(settings: Settings) -> str:
    found = shutil.which(settings.gltfpack_bin) or (
        settings.gltfpack_bin if Path(settings.gltfpack_bin).is_file() else None
    )
    if found is None:
        raise OptimizeFailed(f"gltfpack not found at {settings.gltfpack_bin!r}: set GLTFPACK_BIN in .env")
    return found


def gltfpack_command(gltfpack: str, source: Path, output: Path) -> list[str]:
    # Defaults on purpose: quantization on; no -cc (compression), no -tc
    # (KTX2 textures), no -si (simplification, which would change the count).
    # -kv keeps vertex attributes no material reads: without it gltfpack drops
    # TEXCOORD_1, the lightmap UVs, which only an engine's lightmapper uses.
    return [gltfpack, "-i", str(source), "-o", str(output), "-kv", "-v"]


def optimize(ctx: StageContext) -> Outcome:
    part_id, job_id = ctx.lease.part_job_id, ctx.lease.job_id
    with ctx.engine.connect() as conn:
        part = conn.execute(
            text(
                f"""
                SELECT p.status, p.normalized_glb_path, p.normalized_tri_count,
                       p.normalized_lods, {PROFILE} AS profile
                FROM part_jobs p JOIN jobs j ON j.id = p.job_id
                WHERE p.id = :id
                """
            ),
            {"id": part_id},
        ).one()

    if part.status != "PROCESSING" or part.normalized_glb_path is None:
        return Outcome()  # stopped or rejected meanwhile: nothing to optimize

    profile = load_profile(part.profile, ctx.settings.profiles_dir)
    output = ctx.workdir / "optimized.glb"
    results = _pack(ctx, ctx.absolute(part.normalized_glb_path), output, part.normalized_tri_count, lod=0)
    # Each level after LOD0 is packed and checked the same way (decision 0011).
    levels = []
    for made in part.normalized_lods or []:
        level_output = ctx.workdir / f"optimized_lod{made['level']}.glb"
        results += _pack(ctx, ctx.absolute(made["glb"]), level_output, made["triangles"], lod=made["level"])
        levels.append({"level": made["level"], "glb": ctx.relative(level_output)})
    verdict = Verdict(tuple(results))
    log.info("part %s optimized: %s", part_id, verdict.summary())
    optimized = ctx.relative(output)

    def apply(conn: Connection) -> None:
        record_results(conn, ctx, profile, verdict.results)
        if verdict.quarantined:
            quarantine(conn, part_id, job_id)
            return
        conn.execute(
            text(
                "UPDATE part_jobs SET optimized_glb_path = :path, "
                "optimized_lods = CAST(:levels AS jsonb) "
                "WHERE id = :id AND status = 'PROCESSING'"
            ),
            # NULL stays NULL: a part normalized before migration 0012 has no levels on record
            {"path": optimized, "levels": None if part.normalized_lods is None else json.dumps(levels),
             "id": part_id},
        )

    next_tasks = [] if verdict.quarantined else [NewTask("catalog", job_id, part_id)]
    return Outcome(apply=apply, next_tasks=next_tasks)


def _pack(ctx: StageContext, source: Path, output: Path, triangles: int, *, lod: int) -> list[ClauseResult]:
    """gltfpack one file, then judge what came out: format, P1 and E3, for its level."""
    run_subprocess(
        gltfpack_command(gltfpack_executable(ctx.settings), source, output),
        ctx,
        log_name="gltfpack",
        timeout=GLTFPACK_TIMEOUT_SECONDS,
    )
    # Exit code 0 is not proof: check the promised file actually exists.
    if not output.is_file() or output.stat().st_size == 0:
        raise OptimizeFailed(f"gltfpack exited cleanly but wrote no {output.name}")
    ctx.check()

    results = [format_clause(run_gltf_validator(ctx, output))]
    try:
        gltf = read_gltf_json(output)
    except (ValueError, KeyError, struct.error) as exc:
        gltf = {}  # unreadable: the format clause has already said why
        log.warning("part %s: %s unreadable: %s", ctx.lease.part_job_id, output.name, exc)
    results.append(p1_triangles_preserved(gltf, triangles))
    results.append(required_maps_clause(gltf))
    return [replace(r, lod=lod) for r in results]
