"""Mesh stage: the approved concept image -> a raw mesh for the asset gate.

Asks the job's provider for a mesh in the attempt's workdir, measures it
itself, and returns an Outcome that records it and moves the part to
ASSET_REVIEW. This is the last time the pipeline talks to a provider:
everything after the asset gate works on the file, not the generator.

It enqueues the preview (four rendered views for the gate); the asset gate
creates the normalize task when a decider accepts. Each asset-gate regenerate shifts the seed (mesh_seed).

The generation settings (TRELLIS.2's resolution) come from the asset gate's
regenerate, the job, or its profile, in that order (generation.resolve). What
the mesh was actually made with, and what the generator measured, is recorded
on the part (part_jobs.mesh_generation), so a study can compare settings.

The provider is asked for a mesh near the profile's budget (TARGET_SHARE of
it). A generator that can decimate its own output cleanly (TRELLIS.2's
exporter can) then leaves normalize a gentle trim instead of a tenfold cut,
which is what tore real meshes (decision 0002). A provider that cannot
ignores the hint; normalize enforces the budget either way.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path

import trimesh
from sqlalchemy import Connection, text

from assetpipe import generation
from assetpipe.contract.profile import load_profile
from assetpipe.costs.gpu import record_gpu_seconds
from assetpipe.parts import PROFILE, SEED
from assetpipe.providers.base import MeshParams, Provider, ProviderError
from assetpipe.queue.tasks import NewTask, Outcome, enqueue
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
                    f"""
                    SELECT p.source_image_path, j.provider, {SEED} AS seed, {PROFILE} AS profile, j.generation,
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
        profile = load_profile(part.profile, ctx.settings.profiles_dir)
        settings, source = generation.resolve(
            gate={"pipeline_type": part.pipeline_type} if part.pipeline_type else None,
            job=part.generation,
            profile=profile.generation.get(part.provider),
        )
        params = MeshParams(
            seed=mesh_seed(part.seed, part.regenerations),
            target_triangles=round(profile.max_triangles * TARGET_SHARE),
            pipeline_type=settings.get("pipeline_type"),
        )
        raw = provider.generate_mesh(ctx.absolute(part.source_image_path), params, ctx.workdir)
        ctx.check()
        triangles = count_triangles(raw.path)
        ctx.check()  # measuring a large mesh takes a moment
        raw_path = ctx.relative(raw.path)
        # What the provider says it used wins: it fills in its own defaults
        made_with = {
            **settings, **raw.settings, "source": source,
            "seed": params.seed, "target_triangles": params.target_triangles, **raw.stats,
        }

        def apply(conn: Connection) -> None:
            # Only a part still waiting for its mesh moves on. A part rejected
            # or killed meanwhile stays as it is.
            stored = conn.execute(
                text(
                    """
                    UPDATE part_jobs SET
                        raw_mesh_path = :path,
                        raw_tri_count = :triangles,
                        raw_up_axis = :up_axis,
                        mesh_generation = CAST(:made_with AS jsonb),
                        preview_paths = NULL,
                        status = 'ASSET_REVIEW'
                    WHERE id = :id AND status = 'GENERATING'
                    """
                ),
                {
                    "path": raw_path,
                    "triangles": triangles,
                    "made_with": json.dumps(made_with),
                    # NULL when the provider does not know: the gate then asks.
                    "up_axis": raw.up_axis,
                    "id": ctx.lease.part_job_id,
                },
            ).rowcount
            if stored:  # the four views for the gate (and its judge), rendered on the CPU
                enqueue(conn, NewTask("preview", ctx.lease.job_id, ctx.lease.part_job_id))
                # A job from your own image drew no concepts, the only other
                # place the version is written; F1 requires one (decision 0015)
                conn.execute(
                    text("UPDATE jobs SET provider_model_version = :version "
                         "WHERE id = :id AND provider_model_version IS NULL"),
                    {"version": provider.model_version, "id": ctx.lease.job_id},
                )
            record_gpu_seconds(
                conn, job_id=ctx.lease.job_id, part_job_id=ctx.lease.part_job_id,
                task_id=ctx.lease.task_id, provider=part.provider, seconds=raw.gpu_seconds,
            )

        return Outcome(apply=apply)

    return mesh
