"""Concept stage: prompt -> candidate images for the concept gate.

Reads the job, asks its provider for candidate images in the attempt's
workdir, and returns an Outcome that records them and moves the job to
CONCEPT_REVIEW. It enqueues nothing: the concept gate creates the mesh task
when a human accepts, so a stage never runs past a human decision.

A regenerate at the gate must reset the job to QUEUED before enqueueing the
next concept task: apply only moves a QUEUED job on. Each regenerate also
shifts the seed (concept_seed), so the new candidates really are new.

When the decision that started the round carries an edit ({"from": image,
"instruction": ...}), the candidates are redrawn from that image as the
instruction says (Provider.edit_concepts), not drawn from the prompt alone.
"""

from __future__ import annotations

import json
from collections.abc import Mapping

from sqlalchemy import Connection, text

from assetpipe.costs.gpu import record_gpu_seconds
from assetpipe.providers.base import Provider
from assetpipe.queue.tasks import NewTask, Outcome, enqueue
from assetpipe.stages import provider_for
from assetpipe.worker.stage import Stage, StageContext

CONCEPT_COUNT = 4

# Each round of candidates uses consecutive seeds (seed, seed+1, ...). Rounds
# start this far apart so a regenerate never reuses an earlier round's seeds.
# Far above any provider's max_concepts.
REGENERATION_STRIDE = 1000


def concept_seed(base_seed: int, regenerations: int) -> int:
    """First seed of a round. Derived from the decision history, never stored."""
    return base_seed + REGENERATION_STRIDE * regenerations


def make_concept_stage(providers: Mapping[str, Provider], *, count: int = CONCEPT_COUNT) -> Stage:
    """Build the stage. Providers are passed in, keyed by the name jobs.provider holds."""

    def concept(ctx: StageContext) -> Outcome:
        with ctx.engine.connect() as conn:
            job = conn.execute(
                text(
                    """
                    SELECT j.prompt, j.seed, j.provider,
                           (SELECT count(*) FROM gate_decisions d
                            WHERE d.job_id = j.id AND d.decision = 'regenerate'
                              AND (d.gate = 'concept' OR d.subject ? 'back_to_concept')) AS regenerations,
                           (SELECT d.subject -> 'edit' FROM gate_decisions d
                            WHERE d.job_id = j.id ORDER BY d.decided_at DESC LIMIT 1) AS edit
                    FROM jobs j WHERE j.id = :id
                    """
                ),
                {"id": ctx.lease.job_id},
            ).one()

        provider = provider_for(providers, job.provider)
        n = min(count, provider.capabilities().max_concepts)
        seed = concept_seed(job.seed, job.regenerations)
        # The decision that started this round asked for an edit of one image
        # (concept gate Edit, or asset gate Back to the concept gate with an
        # instruction): redraw that image; otherwise draw from the prompt alone.
        if job.edit:
            images = provider.edit_concepts(
                ctx.absolute(job.edit["from"]), job.edit["instruction"], job.prompt, n, seed, ctx.workdir
            )
        else:
            images = provider.generate_concepts(job.prompt, n, seed, ctx.workdir)
        ctx.check()

        candidates = [
            {"path": ctx.relative(image.path), "seed": image.seed}
            for image in images
        ]

        def apply(conn: Connection) -> None:
            # Only a job still waiting for concepts moves on. A job killed
            # meanwhile stays killed; the candidates are simply not shown.
            stored = conn.execute(
                text(
                    """
                    UPDATE jobs SET
                        concept_paths = CAST(:candidates AS jsonb),
                        concept_views = NULL,
                        provider_model_version = :version,
                        status = 'CONCEPT_REVIEW'
                    WHERE id = :id AND status = 'QUEUED'
                    RETURNING classifier_status, gate_mode
                    """
                ),
                {
                    "candidates": json.dumps(candidates),
                    "version": provider.model_version,
                    "id": ctx.lease.job_id,
                },
            ).one_or_none()
            # The judge waits for both halves: these candidates and the classifier's
            # answer. Whichever stage finishes second enqueues it; the row lock
            # this UPDATE takes makes sure exactly one of them sees both.
            if stored and stored.gate_mode != "manual" and stored.classifier_status != "not_run":
                enqueue(conn, NewTask("judge", ctx.lease.job_id))
            # The generation happened either way, so its cost is recorded either
            # way: the image count, and the GPU time with its dollars.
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
            record_gpu_seconds(
                conn, job_id=ctx.lease.job_id, task_id=ctx.lease.task_id, provider=job.provider,
                seconds=sum(image.gpu_seconds for image in images),
            )

        return Outcome(apply=apply)

    return concept
