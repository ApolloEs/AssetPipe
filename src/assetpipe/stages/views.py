"""Views stage: other views of a concept candidate, at the concept gate.

TRELLIS.2 builds the mesh from one image and guesses what it hides. Seeing a
candidate from behind, the side and above shows the reviewer what the guess
will have to cover, and any of the views can be meshed instead.

The gate asks by setting jobs.concept_views[candidate] to an empty list and
enqueueing this job-level task. The stage draws every candidate still waiting
(an empty list) from that candidate, with its own seed, and fills the lists.
It writes only while the job is still at the concept gate and the candidate
is still one of its candidates; a list already filled is left alone, so a
second task finds nothing to do.

A kit part's concept gate asks the same way, on part_jobs: the task then
names the part, and the part's own round and prompt are used.
"""

from __future__ import annotations

import json
from collections.abc import Mapping

from sqlalchemy import Connection, text

from assetpipe.costs.gpu import record_gpu_seconds
from assetpipe.providers.base import Provider
from assetpipe.queue.tasks import Outcome
from assetpipe.stages import provider_for
from assetpipe.worker.stage import Stage, StageContext

VIEWS = ("back", "side", "top")


def make_views_stage(providers: Mapping[str, Provider]) -> Stage:
    def views(ctx: StageContext) -> Outcome:
        part_id = ctx.lease.part_job_id
        table, owner = ("part_jobs", part_id) if part_id else ("jobs", ctx.lease.job_id)
        with ctx.engine.connect() as conn:
            if part_id:
                job = conn.execute(
                    text("SELECT p.prompt, j.provider, p.status, p.concept_paths, p.concept_views "
                         "FROM part_jobs p JOIN jobs j ON j.id = p.job_id WHERE p.id = :id"),
                    {"id": part_id},
                ).one()
            else:
                job = conn.execute(
                    text("SELECT prompt, provider, status, concept_paths, concept_views FROM jobs WHERE id = :id"),
                    {"id": ctx.lease.job_id},
                ).one()
        if job.status != "CONCEPT_REVIEW":
            return Outcome()  # decided meanwhile: nobody will look at the views
        seeds = {c["path"]: c["seed"] for c in job.concept_paths or []}
        pending = [path for path, drawn in (job.concept_views or {}).items() if drawn == [] and path in seeds]
        if not pending:
            return Outcome()

        provider = provider_for(providers, job.provider)
        drawn: dict[str, list[dict]] = {}
        seconds = 0.0
        for i, path in enumerate(pending):
            images = provider.generate_views(
                ctx.absolute(path), job.prompt, list(VIEWS), seeds[path], ctx.workdir / f"candidate-{i}"
            )
            ctx.check()
            seconds += sum(image.gpu_seconds for image in images)
            drawn[path] = [{"view": image.view, "path": ctx.relative(image.path), "seed": image.seed}
                           for image in images]

        def apply(conn: Connection) -> None:
            for path, views_of in drawn.items():
                conn.execute(
                    text(
                        f"""
                        UPDATE {table} SET concept_views = jsonb_set(concept_views, ARRAY[:path], CAST(:views AS jsonb))
                        WHERE id = :id AND status = 'CONCEPT_REVIEW'
                          AND concept_views -> :path = '[]'::jsonb
                          AND concept_paths @> CAST(:candidate AS jsonb)
                        """
                    ),
                    {"id": owner, "path": path, "views": json.dumps(views_of),
                     "candidate": json.dumps([{"path": path}])},
                )
            # The generation happened either way, so its cost is recorded either way
            conn.execute(
                text(
                    """
                    INSERT INTO cost_events (job_id, part_job_id, task_id, provider, kind, quantity)
                    VALUES (:job_id, :part_id, :task_id, :provider, 'image_generation', :quantity)
                    """
                ),
                {"job_id": ctx.lease.job_id, "part_id": part_id, "task_id": ctx.lease.task_id, "provider": job.provider,
                 "quantity": sum(len(v) for v in drawn.values())},
            )
            record_gpu_seconds(conn, job_id=ctx.lease.job_id, part_job_id=part_id, task_id=ctx.lease.task_id,
                               provider=job.provider, seconds=seconds)

        return Outcome(apply=apply)

    return views
