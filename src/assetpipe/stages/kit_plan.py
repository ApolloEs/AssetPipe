"""Kit plan stage: a confirmed kit -> a draft of its parts, for the plan gate.

A job-level task, enqueued when the concept gate accepts a job as a kit. It
never decides anything: it writes a draft and moves the job to PLAN_REVIEW.

The planner being down must not stop the job (spec 5.4): with no key, or no
usable reply, the gate opens with one row to fill in, and says why. So this
stage only fails for a real fault, such as a missing image.

Only a job still in PLANNING moves on: one killed meanwhile stays killed. Its
call was charged either way, so the cost is recorded either way.
"""

from __future__ import annotations

import json
import logging

from sqlalchemy import Connection, text

from assetpipe.contract.profile import list_profiles
from assetpipe.costs.prices import api_call_cost
from assetpipe.kits.plan import fallback_plan
from assetpipe.kits.planner import KitPlanner, PlannerError
from assetpipe.queue.tasks import Outcome
from assetpipe.worker.stage import Stage, StageContext

log = logging.getLogger(__name__)

NO_PLANNER = "no planner: its model has no API key"


def make_kit_plan_stage(planner: KitPlanner | None) -> Stage:
    def kit_plan(ctx: StageContext) -> Outcome:
        with ctx.engine.connect() as conn:
            job = conn.execute(
                text("SELECT status, prompt, declared_size_meters, profile, selected_concept_path "
                     "FROM jobs WHERE id = :id"),
                {"id": ctx.lease.job_id},
            ).one()
        if job.status != "PLANNING":
            return Outcome()  # killed meanwhile, or an earlier attempt already drafted

        usage, billed = None, False
        if planner is None:
            manifest, error = fallback_plan(job.prompt, job.declared_size_meters, job.profile), NO_PLANNER
        else:
            try:
                draft = planner.plan(job.prompt, job.declared_size_meters, ctx.absolute(job.selected_concept_path),
                                     list_profiles(ctx.settings.profiles_dir))
            except PlannerError as exc:
                log.warning("job %s: %s could not plan: %s", ctx.lease.job_id, planner.version, exc)
                manifest, error = fallback_plan(job.prompt, job.declared_size_meters, job.profile), str(exc)
                usage, billed = exc.usage, exc.billed
            else:
                manifest, error, usage, billed = draft.plan.to_json(), None, draft.usage, True
        ctx.check()
        # Priced now, from today's prices: a later price change never rewrites it
        cost_usd, detail = (
            api_call_cost(usage.model, usage.input_tokens, usage.output_tokens) if usage else (None, None)
        )

        def apply(conn: Connection) -> None:
            moved = conn.execute(
                text("UPDATE jobs SET status = 'PLAN_REVIEW' WHERE id = :id AND status = 'PLANNING' RETURNING id"),
                {"id": ctx.lease.job_id},
            ).one_or_none()
            if moved:
                conn.execute(
                    text(
                        """
                        INSERT INTO kit_manifests (job_id, manifest, planner_version, plan_error)
                        VALUES (:job_id, CAST(:manifest AS jsonb), :version, :error)
                        ON CONFLICT (job_id) DO UPDATE SET manifest = EXCLUDED.manifest,
                            planner_version = EXCLUDED.planner_version, plan_error = EXCLUDED.plan_error
                        """
                    ),
                    {"job_id": ctx.lease.job_id, "manifest": json.dumps(manifest),
                     "version": planner.version if planner else None, "error": error},
                )
            if billed and planner is not None and planner.billed_as:
                conn.execute(
                    text(
                        """
                        INSERT INTO cost_events (job_id, task_id, provider, kind, quantity, cost_usd, detail)
                        VALUES (:job_id, :task_id, :provider, 'api_call', 1, :cost_usd, CAST(:detail AS jsonb))
                        """
                    ),
                    {"job_id": ctx.lease.job_id, "task_id": ctx.lease.task_id, "provider": planner.billed_as,
                     "cost_usd": cost_usd, "detail": json.dumps(detail) if detail else None},
                )

        return Outcome(apply=apply)

    return kit_plan
