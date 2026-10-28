"""Mesh stage: the approved concept image -> a raw mesh for the asset gate.

Asks the job's provider for a mesh in the attempt's workdir, measures it
itself, and returns an Outcome that records it and moves the part to
ASSET_REVIEW. This is the last time the pipeline talks to a provider:
everything after the asset gate works on the file, not the generator.

It enqueues nothing: the asset gate creates the normalize task when a human
accepts. Each asset-gate regenerate shifts the seed (mesh_seed).

The provider is asked for a mesh near the profile's budget (TARGET_SHARE of
it). A generator that can decimate its own output cleanly (TRELLIS.2's
exporter can) then leaves normalize a gentle trim instead of a tenfold cut,
which is what tore real meshes (decision 0002). A provider that cannot
ignores the hint; normalize enforces the budget either way.
"""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path

import trimesh
from sqlalchemy import Connection, text

from assetpipe.contract.profile import load_profile
from assetpipe.providers.base import MeshParams, Provider, ProviderError
from assetpipe.queue.tasks import Outcome
from assetpipe.stages import provider_for
from assetpipe.worker.stage import Stage, StageContext

# Headroom over the profile's triangle budget: normalize still trims, so the
# bake has detail to read, but never cuts tenfold.
TARGET_SHARE = 1.5


def count_triangles(path: Path) -> int:
    """Triangles in a mesh file, as it arrived.

    process=False: trimesh would otherwise merge vertices and drop degenerate
    faces while loading, and the gate must see the mesh unrepaired.
    """
    try:
        scene = trimesh.load(path, force="scene", process=False)
    except Exception as exc:  # trimesh raises many types for a bad file
        raise ProviderError(f"provider returned an unreadable mesh: {exc}") from exc

    triangles = sum(len(geometry.faces) for geometry in scene.dump(concatenate=False))
    if triangles == 0:
        raise ProviderError("provider returned a mesh with no faces")
    return triangles


def mesh_seed(base_seed: int, regenerations: int) -> int:
    """Each asset-gate regenerate moves to the next seed, so the generator is not
    asked for the same mesh again. Derived from the decision history, never stored."""
    return base_seed + regenerations


def make_mesh_stage(providers: Mapping[str, Provider]) -> Stage:
    """Build the stage. Providers are passed in, keyed by the name jobs.provider holds."""

    def mesh(ctx: StageContext) -> Outcome:
        with ctx.engine.connect() as conn:
            part = conn.execute(
                text(
                    """
                    SELECT p.source_image_path, j.provider, j.seed, j.profile,
                           (SELECT count(*) FROM gate_decisions d
                            WHERE d.part_job_id = p.id AND d.gate = 'asset'
                              AND d.decision = 'regenerate') AS regenerations,
                           -- the resolution an asset-gate regenerate asked for, if any
                           (SELECT d.subject ->> 'pipeline_type' FROM gate_decisions d
                            WHERE d.part_job_id = p.id AND d.gate = 'asset'
                            ORDER BY d.decided_at DESC LIMIT 1) AS pipeline_type
                    FROM part_jobs p JOIN jobs j ON j.id = p.job_id
                    WHERE p.id = :id
                    """
                ),
                {"id": ctx.lease.part_job_id},
            ).one()

        provider = provider_for(providers, part.provider)
        budget = load_profile(part.profile, ctx.settings.profiles_dir).max_triangles
        raw = provider.generate_mesh(
            ctx.absolute(part.source_image_path),
            MeshParams(
                seed=mesh_seed(part.seed, part.regenerations),
                target_triangles=round(budget * TARGET_SHARE),
                pipeline_type=part.pipeline_type,
            ),
            ctx.workdir,
        )
        ctx.check()
        triangles = count_triangles(raw.path)
        ctx.check()  # measuring a large mesh takes a moment
        raw_path = ctx.relative(raw.path)

        def apply(conn: Connection) -> None:
            # Only a part still waiting for its mesh moves on. A part rejected
            # or killed meanwhile stays as it is.
            conn.execute(
                text(
                    """
                    UPDATE part_jobs SET
                        raw_mesh_path = :path,
                        raw_tri_count = :triangles,
                        raw_up_axis = :up_axis,
                        status = 'ASSET_REVIEW'
                    WHERE id = :id AND status = 'GENERATING'
                    """
                ),
                {
                    "path": raw_path,
                    "triangles": triangles,
                    # NULL when the provider does not know: the gate then asks.
                    "up_axis": raw.up_axis,
                    "id": ctx.lease.part_job_id,
                },
            )
            # Recorded even at 0: "measured, and free" differs from "never measured".
            conn.execute(
                text(
                    """
                    INSERT INTO cost_events (job_id, part_job_id, task_id, provider, kind, quantity)
                    VALUES (:job_id, :part_job_id, :task_id, :provider, 'gpu_seconds', :seconds)
                    """
                ),
                {
                    "job_id": ctx.lease.job_id,
                    "part_job_id": ctx.lease.part_job_id,
                    "task_id": ctx.lease.task_id,
                    "provider": part.provider,
                    "seconds": raw.gpu_seconds,
                },
            )

        return Outcome(apply=apply)

    return mesh
