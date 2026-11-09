"""A part's facts, and when its job is finished. One place for both, since kit mode.

A single's one part leaves prompt, size, profile, seed and concepts NULL,
meaning "the job's": a single is a kit of one (spec 5.1). A kit part has its
own, from the plan gate (migration 0017). Every query about a part reads them
through these expressions, written against `part_jobs p JOIN jobs j`.

settle_job is the one rule for a job whose parts have all stopped moving. It
replaced four copies (catalog, quarantine, a dead task, a rejected asset),
each right for a single only. A kit it sends to the kit gate is assembled
first (stages/kit_assemble.py), so the gate can show the parts together.
"""

from __future__ import annotations

from uuid import UUID

from sqlalchemy import Connection, Row, text

from assetpipe.queue.tasks import NewTask, enqueue

PROMPT = "COALESCE(p.prompt, j.prompt)"
SIZE = "COALESCE(p.declared_size_meters, j.declared_size_meters)"
PROFILE = "COALESCE(p.profile, j.profile)"
SEED = "COALESCE(p.seed, j.seed)"
# A kit part's concept round is its own, even before it is drawn: never the anchor's
CONCEPTS = "CASE WHEN p.kit_part IS NULL THEN j.concept_paths ELSE p.concept_paths END"
VIEWS = "CASE WHEN p.kit_part IS NULL THEN j.concept_views ELSE p.concept_views END"
FACTS = f"{PROMPT} AS prompt, {SIZE} AS declared_size_meters, {PROFILE} AS profile, {SEED} AS seed"
ROUND = f"{CONCEPTS} AS concept_paths, {VIEWS} AS concept_views"

# The newest row of each of a kit's parts, by its plan key: a redo at the kit
# gate adds a row, so the older ones are history. plan_order keeps the part
# where the plan put it, though its newest row has the highest ordinal.
LATEST_KIT_PARTS = """
    SELECT DISTINCT ON (p.kit_part ->> 'key')
           p.id, p.name, p.status, p.prompt, p.profile, p.declared_size_meters, p.kit_part, p.ordinal,
           p.kit_part ->> 'key' AS key,
           min(p.ordinal) OVER (PARTITION BY p.kit_part ->> 'key') AS plan_order
    FROM part_jobs p
    WHERE p.job_id = :id AND p.kit_part IS NOT NULL
    ORDER BY p.kit_part ->> 'key', p.ordinal DESC
"""

# A part in one of these can still become an asset
MOVING = ("GENERATING", "CONCEPT_REVIEW", "ASSET_REVIEW", "PROCESSING")
# Stopped by the machine, rather than by a person
MACHINE_STOPS = ("FAILED", "QUARANTINED")


def settled_status(mode: str | None, parts: list[str]) -> str | None:
    """What a job in progress becomes, given its parts' statuses; None while any still moves.

    - every part an asset: DONE, or for a kit, KIT_REVIEW (the whole-kit gate);
    - a kit with some assets: KIT_REVIEW too, where the missing parts show
      (K5) and can be redone;
    - no asset at all: FAILED when the machine stopped any part (a dead task,
      a quarantine), KILLED when every part was stopped by a person.
    """
    if not parts or any(status in MOVING for status in parts):
        return None
    cataloged = parts.count("CATALOGED")
    if mode == "kit" and cataloged:
        return "KIT_REVIEW"
    if cataloged == len(parts):
        return "DONE"
    if any(status in MACHINE_STOPS for status in parts):
        return "FAILED"
    return "KILLED"


def settle_job(conn: Connection, job_id: UUID) -> None:
    """Move an IN_PROGRESS job on once none of its parts can still change. In the caller's transaction."""
    job = conn.execute(
        text(
            """
            SELECT j.status, j.confirmed_mode,
                   ARRAY(SELECT p.status FROM part_jobs p WHERE p.job_id = j.id) AS parts
            FROM jobs j WHERE j.id = :id FOR UPDATE
            """
        ),
        {"id": job_id},
    ).one_or_none()
    if job is None or job.status != "IN_PROGRESS":
        return
    status = settled_status(job.confirmed_mode, list(job.parts))
    if status:
        conn.execute(text("UPDATE jobs SET status = :status WHERE id = :id"), {"status": status, "id": job_id})
    if status == "KIT_REVIEW":
        start_assembly(conn, job_id)


def latest_kit_parts(conn: Connection, job_id: UUID) -> list[Row]:
    """The newest row of each of a kit's parts, in the plan's order."""
    return conn.execute(text(f"SELECT * FROM ({LATEST_KIT_PARTS}) l ORDER BY l.plan_order"), {"id": job_id}).all()


def start_assembly(conn: Connection, job_id: UUID) -> None:
    """Assemble the kit from its parts as they are now."""
    forget_assembly(conn, job_id)
    enqueue(conn, NewTask("kit_assemble", job_id))


def forget_assembly(conn: Connection, job_id: UUID) -> None:
    """An earlier kit.glb no longer shows the kit's parts. Its files stay in storage, as everything does."""
    conn.execute(
        text(
            """
            UPDATE kit_manifests SET assembled_glb_path = NULL, thumbnail_path = NULL, manifest_path = NULL,
                   layout = NULL, checks = NULL, contract_version = NULL
            WHERE job_id = :id
            """
        ),
        {"id": job_id},
    )
