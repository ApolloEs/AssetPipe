"""Validate stage: prove the normalized mesh meets its contract, or quarantine it.

Checks run independently of normalize: the mesh is measured with trimesh,
never Blender, and every clause gets its own validation_results row, passed
or not, so failure rates can be reported per clause.

The validator reports and never repairs (spec 3.1). If normalize produced
something non-compliant, that is a normalize bug, and quarantining it keeps
the bug visible instead of hiding it.

Quarantine is a verdict, not an error: the task succeeds, the part becomes
QUARANTINED with its failing clauses on record, and nothing runs after it.
"""

from __future__ import annotations

import logging
from collections.abc import Mapping
from dataclasses import replace

from sqlalchemy import Connection, text

from assetpipe.contract import Expectation, check_mesh
from assetpipe.contract.asset import load_asset
from assetpipe.contract.clauses.format import format_clause
from assetpipe.contract.clauses.lods import Level, d4_lod_chain
from assetpipe.contract.clauses.provenance import Provenance, f1_provenance_complete
from assetpipe.contract.profile import load_profile
from assetpipe.contract.report import Verdict
from assetpipe.parts import FACTS
from assetpipe.providers.base import Provider
from assetpipe.queue.tasks import NewTask, Outcome
from assetpipe.stages.verdict import quarantine, record_results, run_gltf_validator
from assetpipe.worker.stage import Stage, StageContext

log = logging.getLogger(__name__)


def kit_expectation(kit_part: dict | None, fit: dict | None) -> dict:
    """What a kit part's plan asks of it (K1-K3): its pivot, its box, how far it was stretched."""
    if kit_part is None:
        return {}
    pivot = kit_part["pivot"]
    box = kit_part.get("box_m")
    return {
        "pivot": (pivot["x"], pivot["y"], pivot["z"]),
        "box": (box["width"], box["height"], box["depth"]) if box else None,
        "stretch": (fit or {}).get("stretch_worst"),
    }


def make_validate_stage(providers: Mapping[str, Provider]) -> Stage:
    """Providers are needed only for their declared output licence (F1)."""

    def validate(ctx: StageContext) -> Outcome:
        part_id, job_id = ctx.lease.part_job_id, ctx.lease.job_id
        with ctx.engine.connect() as conn:
            row = conn.execute(
                text(
                    f"""
                    SELECT p.status, p.normalized_glb_path, p.normalized_lods, p.raw_up_axis, p.raw_front,
                           p.kit_part, p.fit,
                           {FACTS}, j.confirmed_mode,
                           j.provider, j.provider_model_version, j.source_image,
                           -- a kit part's image is accepted at its own concept gate
                           EXISTS (SELECT 1 FROM gate_decisions d
                                   WHERE d.job_id = j.id AND d.gate = 'concept' AND d.decision = 'accept'
                                     AND (p.kit_part IS NULL OR d.part_job_id = p.id)) AS concept_accepted,
                           EXISTS (SELECT 1 FROM gate_decisions d
                                   WHERE d.part_job_id = p.id AND d.gate = 'asset'
                                     AND d.decision = 'accept') AS asset_accepted
                    FROM part_jobs p JOIN jobs j ON j.id = p.job_id
                    WHERE p.id = :id
                    """
                ),
                {"id": part_id},
            ).one()

        if row.status != "PROCESSING" or row.normalized_glb_path is None:
            return Outcome()  # stopped or rejected meanwhile: nothing to judge

        profile = load_profile(row.profile, ctx.settings.profiles_dir)
        glb = ctx.absolute(row.normalized_glb_path)
        asset = load_asset(glb)
        ctx.check()

        expect = Expectation(
            declared_size_meters=row.declared_size_meters,
            raw_up_axis=row.raw_up_axis,
            raw_front=row.raw_front,
            mode=row.confirmed_mode or "single",
            **kit_expectation(row.kit_part, row.fit),
        )
        results = check_mesh(asset, profile, expect)
        ctx.check()  # the mesh checks on a large asset take a few seconds
        results.append(format_clause(run_gltf_validator(ctx, glb)))

        # Every level after LOD0 ships too, so each is judged as LOD0 was
        # (placement aside); then D4 judges them as a chain (decision 0011).
        # A part from before migration 0012 has no levels on record, which D4 reports.
        levels = []
        for made in row.normalized_lods or []:
            level_glb = ctx.absolute(made["glb"])
            level = load_asset(level_glb)
            results.extend(check_mesh(level, profile, expect, lod=made["level"]))
            ctx.check()
            results.append(replace(format_clause(run_gltf_validator(ctx, level_glb)), lod=made["level"]))
            levels.append(Level.measure(made["level"], level))
        results.append(d4_lod_chain(Level.measure(0, asset), levels, profile))

        provider = providers.get(row.provider)
        results.append(
            f1_provenance_complete(
                Provenance(
                    prompt=row.prompt,
                    seed=row.seed,
                    provider=row.provider,
                    provider_model_version=row.provider_model_version,
                    output_licence=provider.capabilities().output_licence if provider else None,
                    concept_accepted=row.concept_accepted,
                    asset_accepted=row.asset_accepted,
                    source_licence=None if row.source_image is None else row.source_image.get("licence") or "",
                )
            )
        )
        verdict = Verdict(tuple(results))
        log.info("part %s: %s", part_id, verdict.summary())

        def apply(conn: Connection) -> None:
            record_results(conn, ctx, profile, verdict.results)
            if verdict.quarantined:
                quarantine(conn, part_id, job_id)

        next_tasks = [] if verdict.quarantined else [NewTask("optimize", job_id, part_id)]
        return Outcome(apply=apply, next_tasks=next_tasks)

    return validate
