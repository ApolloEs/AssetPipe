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

A profile may stage its concepts ("standing upright, handle at the bottom"):
the phrase is appended to the prompt the provider draws from, when the job's
profile is known before the round is drawn (decision 0014): the one picked at
the gate's last regenerate, else the requested one, else, after the first
round, the classifier's. An edit is
redrawn from an image that already shows the pose, so it gets none.

A job from your own image (decision 0015) comes here only for an edit: it
starts at the concept gate with its image as the candidate. The image stays
candidate 1 of every edited round.
"""

from __future__ import annotations

import json
from collections.abc import Mapping

from sqlalchemy import Connection, text

from assetpipe.contract.profile import ProfileError, load_profile
from assetpipe.costs.gpu import record_gpu_seconds
from assetpipe.providers.base import Provider
from assetpipe.queue.tasks import NewTask, Outcome, enqueue
from assetpipe.stages import provider_for
from assetpipe.uploads import upload_candidate
from assetpipe.worker.stage import Stage, StageContext

CONCEPT_COUNT = 4

# Each round of candidates uses consecutive seeds (seed, seed+1, ...). Rounds
# start this far apart so a regenerate never reuses an earlier round's seeds.
# Far above any provider's max_concepts.
REGENERATION_STRIDE = 1000


def concept_seed(base_seed: int, regenerations: int) -> int:
    """First seed of a round. Derived from the decision history, never stored."""
    return base_seed + REGENERATION_STRIDE * regenerations


def staging_profile(requested: str | None, suggested: str | None, first_round: bool) -> str | None:
    """The profile whose staging a round of concepts uses, if any.

    The requested profile always. The classifier's suggestion only after the
    first round: it runs beside the first round, so using it there would make
    the first round's prompt depend on which finished first.
    """
    if requested:
        return requested
    return None if first_round else suggested


def staged_prompt(prompt: str, staging: str) -> str:
    """The prompt with the profile's staging phrase after it; unchanged without one."""
    if not staging:
        return prompt
    return f"{prompt.strip().rstrip('.')}, {staging}"


def _staging(name: str | None, profiles_dir) -> str:
    if not name:
        return ""
    try:
        return load_profile(name, profiles_dir).staging
    except ProfileError:
        return ""  # a profile since removed: draw from the prompt alone


def make_concept_stage(providers: Mapping[str, Provider], *, count: int = CONCEPT_COUNT) -> Stage:
    """Build the stage. Providers are passed in, keyed by the name jobs.provider holds."""

    def concept(ctx: StageContext) -> Outcome:
        if ctx.lease.part_job_id is not None:
            return _part_concepts(ctx, providers, count)
        with ctx.engine.connect() as conn:
            job = conn.execute(
                text(
                    """
                    SELECT j.prompt, j.seed, j.provider, j.requested_profile, j.suggested_profile, j.source_image,
                           (SELECT d.subject ->> 'chosen_profile' FROM gate_decisions d
                            WHERE d.job_id = j.id AND d.gate = 'concept'
                            ORDER BY d.decided_at DESC LIMIT 1) AS gate_profile,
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
            staging = ""
        else:
            first_round = job.regenerations == 0
            staging = _staging(
                staging_profile(job.gate_profile or job.requested_profile, job.suggested_profile, first_round),
                ctx.settings.profiles_dir,
            )
            images = provider.generate_concepts(staged_prompt(job.prompt, staging), n, seed, ctx.workdir)
        ctx.check()

        # The staging is kept with each candidate: the prompt it was drawn from
        # is the job's prompt plus this phrase.
        candidates = [
            {"path": ctx.relative(image.path), "seed": image.seed, **({"staging": staging} if staging else {})}
            for image in images
        ]
        if job.source_image is not None:
            # Your own image stays the first candidate, so the original can
            # still be picked; what was drawn from it is marked as derived,
            # covered by the licence you declared for it (decision 0015)
            candidates = [upload_candidate(job.source_image, job.seed),
                          *({**c, "derived_from": "upload"} for c in candidates)]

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


# --- a kit part ---------------------------------------------------------------------

# What /edit is asked to do with the kit's anchor: the spike's wording (decision 0016)
PART_INSTRUCTION = "Draw only this one part, on its own, with nothing else from the image: {prompt}"


def part_instruction(prompt: str) -> str:
    return PART_INSTRUCTION.format(prompt=prompt.strip().rstrip("."))


def split_methods(n: int, can_edit: bool) -> tuple[int, int]:
    """How many of a part's n candidates come from the anchor, and how many from the style phrase alone.

    Half and half (decision 0016): the anchor keeps the shapes, but sometimes
    draws the whole object again; the phrase alone always draws the part,
    in the kit's colours. A provider that cannot edit draws them all from the phrase.
    """
    anchored = n // 2 if can_edit else 0
    return anchored, n - anchored


def _part_concepts(ctx: StageContext, providers: Mapping[str, Provider], count: int) -> Outcome:
    """A kit part's round: from the kit's anchor and from its style phrase, or an edit of one image.

    The part's prompt is drawn with the kit's style phrase and its profile's
    staging. Its seeds start from the part's own, which never equals the
    anchor's (a reused seed redraws the anchor, decision 0016). Only a part
    still waiting for its round takes it.
    """
    part_id = ctx.lease.part_job_id
    with ctx.engine.connect() as conn:
        part = conn.execute(
            text(
                """
                SELECT p.status, p.prompt, p.seed, p.profile, p.concept_paths, j.provider,
                       j.selected_concept_path AS anchor, m.manifest ->> 'style' AS style,
                       (SELECT count(*) FROM gate_decisions d
                        WHERE d.part_job_id = p.id AND d.decision = 'regenerate'
                          AND (d.gate = 'concept' OR d.subject ? 'back_to_concept')) AS regenerations,
                       (SELECT d.subject -> 'edit' FROM gate_decisions d
                        WHERE d.part_job_id = p.id ORDER BY d.decided_at DESC LIMIT 1) AS edit
                FROM part_jobs p JOIN jobs j ON j.id = p.job_id
                LEFT JOIN kit_manifests m ON m.job_id = j.id
                WHERE p.id = :id
                """
            ),
            {"id": part_id},
        ).one()
    if part.status != "GENERATING" or part.concept_paths is not None:
        return Outcome()  # decided, dropped or already drawn meanwhile

    provider = provider_for(providers, part.provider)
    n = min(count, provider.capabilities().max_concepts)
    seed = concept_seed(part.seed, part.regenerations)
    described = f"{part.prompt.strip().rstrip('.')}, {part.style}" if part.style else part.prompt
    drawn: list[tuple[str, object]] = []
    if part.edit:
        images = provider.edit_concepts(ctx.absolute(part.edit["from"]), part.edit["instruction"], described,
                                        n, seed, ctx.workdir / "edit")
        drawn = [("edit", image) for image in images]
    else:
        anchored, phrased = split_methods(n, provider.capabilities().image_editing)
        if anchored:
            images = provider.edit_concepts(ctx.absolute(part.anchor), part_instruction(part.prompt), described,
                                            anchored, seed, ctx.workdir / "anchor")
            drawn += [("anchor", image) for image in images]
        staging = _staging(part.profile, ctx.settings.profiles_dir)
        images = provider.generate_concepts(staged_prompt(described, staging), phrased, seed + anchored,
                                            ctx.workdir / "style")
        drawn += [("style", image) for image in images]
    ctx.check()
    candidates = [{"path": ctx.relative(image.path), "seed": image.seed, "method": method}
                  for method, image in drawn]

    def apply(conn: Connection) -> None:
        conn.execute(
            text(
                """
                UPDATE part_jobs SET concept_paths = CAST(:candidates AS jsonb), concept_views = NULL,
                                     status = 'CONCEPT_REVIEW'
                WHERE id = :id AND status = 'GENERATING' AND concept_paths IS NULL
                """
            ),
            {"candidates": json.dumps(candidates), "id": part_id},
        )
        conn.execute(
            text("UPDATE jobs SET provider_model_version = :version "
                 "WHERE id = :id AND provider_model_version IS NULL"),
            {"version": provider.model_version, "id": ctx.lease.job_id},
        )
        # The generation happened either way, so its cost is recorded either way
        conn.execute(
            text(
                """
                INSERT INTO cost_events (job_id, part_job_id, task_id, provider, kind, quantity)
                VALUES (:job_id, :part_id, :task_id, :provider, 'image_generation', :quantity)
                """
            ),
            {"job_id": ctx.lease.job_id, "part_id": part_id, "task_id": ctx.lease.task_id,
             "provider": part.provider, "quantity": len(drawn)},
        )
        record_gpu_seconds(
            conn, job_id=ctx.lease.job_id, part_job_id=part_id, task_id=ctx.lease.task_id,
            provider=part.provider, seconds=sum(image.gpu_seconds for _, image in drawn),
        )

    return Outcome(apply=apply)
