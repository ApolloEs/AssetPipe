"""Concept stage: prompt -> candidate images for the concept gate.

Reads the job, asks its provider for candidate images in the attempt's
workdir, and returns an Outcome that records them and moves the job to
CONCEPT_REVIEW. It enqueues nothing: the concept gate creates the mesh task
when a human accepts, so a stage never runs past a human decision.
"""

from __future__ import annotations

import json
from collections.abc import Mapping

from sqlalchemy import Connection, text

from assetpipe.providers.base import Provider
from assetpipe.queue.tasks import Outcome
from assetpipe.stages import provider_for
from assetpipe.worker.stage import Stage, StageContext

CONCEPT_COUNT = 4


def make_concept_stage(providers: Mapping[str, Provider], *, count: int = CONCEPT_COUNT) -> Stage:
    """Build the stage. Providers are passed in, keyed by the name jobs.provider holds."""

    def concept(ctx: StageContext) -> Outcome:
        with ctx.engine.connect() as conn:
            job = conn.execute(
                text("SELECT prompt, seed, provider FROM jobs WHERE id = :id"),
                {"id": ctx.lease.job_id},
            ).one()

        provider = provider_for(providers, job.provider)
        n = min(count, provider.capabilities().max_concepts)
        images = provider.generate_concepts(job.prompt, n, job.seed, ctx.workdir)
        ctx.check()

        candidates = [
            {"path": ctx.relative(image.path), "seed": image.seed}
            for image in images
        ]

        def apply(conn: Connection) -> None:
            # Only a job still waiting for concepts moves on. A job killed
            # meanwhile stays killed; the candidates are simply not shown.
            conn.execute(
                text(
                    """
                    UPDATE jobs SET
                        concept_paths = CAST(:candidates AS jsonb),
                        provider_model_version = :version,
                        status = 'CONCEPT_REVIEW'
                    WHERE id = :id AND status = 'QUEUED'
                    """
                ),
                {
                    "candidates": json.dumps(candidates),
                    "version": provider.model_version,
                    "id": ctx.lease.job_id,
                },
            )
            # The generation happened either way, so its cost is recorded either way.
            # cost_usd stays NULL until providers report prices.
            conn.execute(
                text(
                    """
                    INSERT INTO cost_events (job_id, task_id, provider, kind, quantity)
                    VALUES (:job_id, :task_id, :provider, 'image_generation', :quantity)
                    """
                ),
                {
                    "job_id": ctx.lease.job_id,
                    "task_id": ctx.lease.task_id,
                    "provider": job.provider,
                    "quantity": len(images),
                },
            )

        return Outcome(apply=apply)

    return concept
