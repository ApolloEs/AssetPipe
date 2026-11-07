"""Classify stage: prompt -> a suggested mode and profile for the concept gate.

A job-level task, enqueued at submit beside the concept task. The two run in
parallel, so the suggestion is usually there before the candidates are, and
the classifier never adds a wait. It enqueues nothing and never moves the
job: the gate works the same with or without a suggestion.

The write is guarded twice:
- classifier_status must still be 'not_run', so a retry never classifies twice;
- the job must not be decided yet. A suggestion that arrives after the gate
  could be compared with a choice made without it, and would count as agreement.
  It is dropped and logged instead. So is one for a prompt that a regenerate
  has since replaced: the task queued with the new prompt classifies that one.

For a judged job (gate_mode suggest or auto), the concept judge waits for both
this answer and the candidates; this stage enqueues it when the candidates
came first.
"""

from __future__ import annotations

import json
import logging

from sqlalchemy import Connection, text

from assetpipe.classifier.base import Classifier, ClassifierError
from assetpipe.contract.profile import list_profiles
from assetpipe.costs.prices import api_call_cost
from assetpipe.queue.tasks import NewTask, Outcome, enqueue
from assetpipe.worker.stage import Stage, StageContext

log = logging.getLogger(__name__)


def make_classify_stage(classifier: Classifier) -> Stage:
    def classify(ctx: StageContext) -> Outcome:
        with ctx.engine.connect() as conn:
            job = conn.execute(
                text("SELECT prompt, classifier_status FROM jobs WHERE id = :id"),
                {"id": ctx.lease.job_id},
            ).one()
        if job.classifier_status != "not_run":
            return Outcome()  # an earlier attempt already recorded its answer

        profiles = list_profiles(ctx.settings.profiles_dir)
        try:
            suggestion = classifier.classify(job.prompt, profiles)
        except ClassifierError as exc:
            log.warning("job %s: %s could not classify: %s", ctx.lease.job_id, classifier.version, exc)
            suggestion, billed, usage = None, exc.billed, exc.usage
        else:
            billed, usage = True, suggestion.usage
        ctx.check()
        # Priced now, from today's prices: a later price change never rewrites it
        cost_usd, detail = (
            api_call_cost(usage.model, usage.input_tokens, usage.output_tokens) if usage else (None, None)
        )

        values = {
            "status": "ok" if suggestion else "failed",
            "version": classifier.version,
            "mode": suggestion and suggestion.mode,
            "profile": suggestion and suggestion.profile,
            "reason": suggestion and suggestion.reason,
            "prompt": job.prompt,
            "id": ctx.lease.job_id,
        }

        def apply(conn: Connection) -> None:
            written = conn.execute(
                text(
                    """
                    UPDATE jobs SET
                        classifier_status = :status,
                        classifier_version = :version,
                        suggested_mode = :mode,
                        suggested_profile = :profile,
                        suggestion_reason = :reason
                    WHERE id = :id AND classifier_status = 'not_run' AND prompt = :prompt
                      AND status IN ('QUEUED', 'CONCEPT_REVIEW')
                    RETURNING status, gate_mode
                    """
                ),
                values,
            ).one_or_none()
            if not written:
                log.info("job %s: decided or re-prompted before %s answered, suggestion dropped",
                         ctx.lease.job_id, classifier.version)
            # The candidates came first: the judge has both halves now (see the
            # concept stage, which enqueues it when the suggestion came first)
            elif written.status == "CONCEPT_REVIEW" and written.gate_mode != "manual":
                enqueue(conn, NewTask("judge", ctx.lease.job_id))
            # The call was charged either way, so its cost is recorded either way
            if billed and classifier.billed_as:
                conn.execute(
                    text(
                        """
                        INSERT INTO cost_events (job_id, task_id, provider, kind, quantity, cost_usd, detail)
                        VALUES (:job_id, :task_id, :provider, 'api_call', 1, :cost_usd, CAST(:detail AS jsonb))
                        """
                    ),
                    {
                        "job_id": ctx.lease.job_id,
                        "task_id": ctx.lease.task_id,
                        "provider": classifier.billed_as,
                        # NULL when the reply reported no tokens or the model has no price
                        "cost_usd": cost_usd,
                        "detail": json.dumps(detail) if detail else None,
                    },
                )

        return Outcome(apply=apply)

    return classify
