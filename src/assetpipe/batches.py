"""Batches: many prompts submitted at once, sharing their settings (decision 0013).

A batch is written in one of two ways:

- lines of text, one prompt per line: `0.25; a ceramic teapot` gives the
  size first, `a ceramic teapot` takes the batch's default size. The text is
  split at the first `;` only when what comes before it is a number, so a
  prompt may contain `;`. Blank lines and lines starting with `#` are skipped;
- a CSV with a header row: `prompt`, and optionally `size`, `profile` and
  `seed`. A row's own value overrides the batch's default.

Each line becomes the same body POST /assets takes, the defaults merged in,
and is checked by the same api.validate, so a line of a batch and a job
submitted alone can never disagree about what is valid.

A batch is all or nothing: one invalid line refuses it, with every error
named by its line, and nothing is written. A valid one is written in one
transaction, the batch row and every job with its tasks.

Idempotent, like a single job: the batch has a key, and each job's key is
"<batch key>:<line>". The line is the line's number in what was submitted
(1-based, counting blank and comment lines), so the same text sent again maps
each line to the job it made the first time.

Progress, cost and contract results are worked out from the jobs when shown.
"""

from __future__ import annotations

import csv
import io
import json
import math

from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal
from uuid import UUID

from sqlalchemy import Connection, Engine, Row, text

from assetpipe.costs.report import Cost, job_costs
from assetpipe.providers.base import Provider

MAX_BATCH_LINES = 100
MAX_NAME = 200
# The job key is "<batch key>:<line>" and a job key has at most 200 characters
MAX_BATCH_KEY = 190
CSV_COLUMNS = {"prompt", "size", "profile", "seed"}
# What a batch's defaults may set, as POST /assets names them
DEFAULT_FIELDS = ("provider", "mode", "profile", "gate_mode", "declared_size_meters", "generation")

BATCH_COLUMNS = "id, idempotency_key, name, defaults, line_count, created_at"


@dataclass(frozen=True)
class Line:
    """One prompt of a batch, as written. Values that do not parse stay text,
    so api.validate reports them with its usual message."""

    number: int
    prompt: str
    size: float | str | None = None
    profile: str | None = None
    seed: int | str | None = None


def _number(value: str) -> float | None:
    try:
        number = float(value)
    except ValueError:
        return None
    return number if math.isfinite(number) else None


def parse_text(source: str) -> tuple[list[Line], list[str]]:
    """Lines of `size; prompt` or `prompt`. Returns (lines, errors)."""
    lines: list[Line] = []
    errors: list[str] = []
    for number, raw in enumerate(source.splitlines(), start=1):
        stripped = raw.strip()
        if not stripped or stripped.startswith("#"):
            continue
        head, sep, rest = stripped.partition(";")
        size = _number(head.strip()) if sep else None
        if size is None:
            lines.append(Line(number, stripped))
        elif not rest.strip():
            errors.append(f"line {number}: no prompt after the size")
        else:
            lines.append(Line(number, rest.strip(), size=size))
    return lines, errors


def parse_csv(source: str) -> tuple[list[Line], list[str]]:
    """A CSV with a header row naming its columns. Returns (lines, errors)."""
    reader = csv.reader(io.StringIO(source))
    header: list[str] | None = None
    lines: list[Line] = []
    errors: list[str] = []
    for row in reader:
        number = reader.line_num
        if header is None:
            if not any(cell.strip() for cell in row):
                continue
            header = [cell.strip().lower() for cell in row]
            unknown = sorted(set(header) - CSV_COLUMNS)
            if "prompt" not in header:
                return [], ["the CSV needs a header row with a prompt column (and optionally size, profile, seed)"]
            if unknown:
                return [], [f"unknown CSV column(s): {', '.join(unknown)}; "
                            f"the columns are {', '.join(sorted(CSV_COLUMNS))}"]
            if len(set(header)) != len(header):
                return [], ["a CSV column is named twice"]
            continue
        if not any(cell.strip() for cell in row):
            continue
        if len(row) > len(header):
            errors.append(f"line {number}: {len(row)} cells, the header has {len(header)}")
            continue
        cells = {name: (row[i].strip() if i < len(row) else "") for i, name in enumerate(header)}
        if not cells["prompt"]:
            errors.append(f"line {number}: no prompt")
            continue
        size: float | str | None = None
        if cells.get("size"):
            parsed = _number(cells["size"])
            size = cells["size"] if parsed is None else parsed
        seed: int | str | None = None
        if cells.get("seed"):
            try:
                seed = int(cells["seed"])
            except ValueError:
                seed = cells["seed"]
        lines.append(Line(number, cells["prompt"], size=size, profile=cells.get("profile") or None, seed=seed))
    if header is None:
        return [], ["the CSV is empty"]
    return lines, errors


def line_body(line: Line, defaults: Mapping[str, Any], batch_key: str) -> dict[str, Any]:
    """The POST /assets body for one line: the batch's defaults, the line's own values over them."""
    body: dict[str, Any] = {
        "prompt": line.prompt,
        "idempotency_key": f"{batch_key}:{line.number}",
        "mode": defaults.get("mode"),
        "profile": line.profile or defaults.get("profile") or None,
    }
    size = line.size if line.size is not None else defaults.get("declared_size_meters")
    if size is not None:
        body["declared_size_meters"] = size
    for name in ("provider", "gate_mode", "generation"):
        if defaults.get(name) is not None:
            body[name] = defaults[name]
    if line.seed is not None:
        body["seed"] = line.seed
    return body


def _collapse(per_line: list[tuple[int, list[str]]]) -> list[str]:
    """Errors by line, with one that every line shares said once (a bad default)."""
    if not per_line:
        return []
    counts = Counter(error for _, errors in per_line for error in set(errors))
    every = {error for error, n in counts.items() if n == len(per_line)} if len(per_line) > 1 else set()
    shared = [f"every line: {error}" for error in sorted(every)]
    own = [f"line {number}: {error}" for number, errors in per_line for error in errors if error not in every]
    return shared + own


@dataclass(frozen=True)
class Batch:
    """A validated batch, ready to write."""

    idempotency_key: str
    name: str | None
    defaults: dict[str, Any]
    jobs: list[dict[str, Any]]  # validated, as api.validate returns them, in line order


def validate(
    body: Any, providers: Mapping[str, Provider], profiles_dir: Path, *,
    gate_modes: Sequence[str] = ("manual",), default_gate_mode: str = "manual",
) -> tuple[Batch | None, list[str]]:
    """Check a batch submission. Returns (the batch, errors); the batch is None on any error.

    body: {idempotency_key, name?, defaults: {...}, and one of lines: [...],
    text: "..." or csv: "..."}. A line in `lines` is an object with prompt
    and optionally declared_size_meters, profile and seed.
    """
    from assetpipe.web import api

    if not isinstance(body, dict):
        return None, ["body must be a JSON object"]
    errors: list[str] = []

    key = body.get("idempotency_key")
    if not isinstance(key, str) or not key.strip():
        errors.append("idempotency_key is required")
    elif len(key) > MAX_BATCH_KEY:
        errors.append(f"idempotency_key must be at most {MAX_BATCH_KEY} characters")

    name = body.get("name")
    if name is not None and not isinstance(name, str):
        errors.append("name must be text")
        name = None
    name = (name or "").strip() or None
    if name and len(name) > MAX_NAME:
        errors.append(f"name must be at most {MAX_NAME} characters")

    defaults = body.get("defaults", {})
    if not isinstance(defaults, dict):
        errors.append("defaults must be an object")
        defaults = {}
    unknown = sorted(set(defaults) - set(DEFAULT_FIELDS))
    if unknown:
        errors.append(f"unknown default(s): {', '.join(unknown)}; the defaults are {', '.join(DEFAULT_FIELDS)}")

    sources = [s for s in ("lines", "text", "csv") if body.get(s) is not None]
    lines: list[Line] = []
    if len(sources) != 1:
        errors.append("give the prompts once: as lines, text or csv")
    elif sources == ["text"]:
        if not isinstance(body["text"], str):
            errors.append("text must be text")
        else:
            lines, problems = parse_text(body["text"])
            errors.extend(problems)
    elif sources == ["csv"]:
        if not isinstance(body["csv"], str):
            errors.append("csv must be text")
        else:
            lines, problems = parse_csv(body["csv"])
            errors.extend(problems)
    else:
        lines, problems = _json_lines(body["lines"])
        errors.extend(problems)

    if not lines and not errors:
        errors.append("the batch has no prompts")
    if len(lines) > MAX_BATCH_LINES:
        errors.append(f"a batch has at most {MAX_BATCH_LINES} prompts, this one has {len(lines)}")
    if errors:
        return None, errors

    jobs: list[dict[str, Any]] = []
    per_line: list[tuple[int, list[str]]] = []
    for line in lines:
        job, problems = api.validate(line_body(line, defaults, key), providers, profiles_dir,
                                     gate_modes=gate_modes, default_gate_mode=default_gate_mode)
        per_line.append((line.number, problems))
        jobs.append(job)
    failing = [(number, problems) for number, problems in per_line if problems]
    # A default every line gets wrong is said once; that needs every line to fail
    errors = _collapse(per_line) if len(failing) == len(per_line) else [
        f"line {number}: {problem}" for number, problems in failing for problem in problems]
    if errors:
        return None, errors
    return Batch(key, name, {k: v for k, v in defaults.items() if v is not None}, jobs), []


def _json_lines(value: Any) -> tuple[list[Line], list[str]]:
    if not isinstance(value, list):
        return [], ["lines must be a list"]
    lines: list[Line] = []
    errors: list[str] = []
    for number, item in enumerate(value, start=1):
        if not isinstance(item, dict):
            errors.append(f"line {number}: must be an object with a prompt")
            continue
        unknown = sorted(set(item) - {"prompt", "declared_size_meters", "profile", "seed"})
        if unknown:
            errors.append(f"line {number}: unknown field(s) {', '.join(unknown)}")
            continue
        prompt = item.get("prompt")
        if not isinstance(prompt, str) or not prompt.strip():
            errors.append(f"line {number}: prompt is required")
            continue
        lines.append(Line(number, prompt.strip(), size=item.get("declared_size_meters"),
                          profile=item.get("profile"), seed=item.get("seed")))
    return lines, errors


# --- writing -------------------------------------------------------------------------

Submitted = Literal["created", "retry", "conflict"]


class _Conflict(Exception):
    """Rolls the batch's transaction back: its key, or a line's, was used for something else."""


def _find(conn: Connection, key: str) -> Row:
    return conn.execute(text(f"SELECT {BATCH_COLUMNS} FROM batches WHERE idempotency_key = :key"),
                        {"key": key}).one()


def submit_batch(engine: Engine, batch: Batch) -> tuple[Row | None, Submitted]:
    """Write a validated batch and its jobs in one transaction, idempotent on its key.

    created: a new batch. retry: the key's batch, the same lines again; nothing
    written. conflict: the key (or a line's job key) was used for a different
    request; nothing written, and the row is the key's batch if there is one.
    """
    from assetpipe.web.api import insert_job

    try:
        with engine.begin() as conn:
            new_id = conn.execute(
                text(
                    """
                    INSERT INTO batches (idempotency_key, name, defaults, line_count)
                    VALUES (:key, :name, CAST(:defaults AS jsonb), :count)
                    ON CONFLICT (idempotency_key) DO NOTHING
                    RETURNING id
                    """
                ),
                {"key": batch.idempotency_key, "name": batch.name, "defaults": json.dumps(batch.defaults),
                 "count": len(batch.jobs)},
            ).scalar_one_or_none()
            row = _find(conn, batch.idempotency_key)
            if new_id is None and row.line_count != len(batch.jobs):
                raise _Conflict
            for job in batch.jobs:
                job_row, outcome = insert_job(conn, {**job, "batch_id": row.id})
                # A new batch makes every job; a retry finds each one, made by this batch
                expected = "created" if new_id is not None else "retry"
                if outcome != expected or job_row.batch_id != row.id:
                    raise _Conflict
    except _Conflict:
        with engine.connect() as conn:
            existing = conn.execute(text(f"SELECT {BATCH_COLUMNS} FROM batches WHERE idempotency_key = :key"),
                                    {"key": batch.idempotency_key}).one_or_none()
        return existing, "conflict"
    return row, "created" if new_id is not None else "retry"


# --- reading -------------------------------------------------------------------------

DONE, AT_GATE, RUNNING, STOPPED = "done", "at_gate", "running", "stopped"


def job_state(status: str, parts: Sequence[str]) -> str:
    """Where a batch's job stands, in the four buckets the batch page counts.

    done: it finished with an asset in the catalog. at_gate: a person (or the
    judge) has to decide. running: the pipeline is working on it. stopped:
    killed, failed, rejected or quarantined, so no asset will come.
    """
    if status == "DONE":
        return DONE if "CATALOGED" in parts else STOPPED
    if status in ("KILLED", "FAILED"):
        return STOPPED
    if status in ("CONCEPT_REVIEW", "PLAN_REVIEW", "KIT_REVIEW") or {"CONCEPT_REVIEW", "ASSET_REVIEW"} & set(parts):
        return AT_GATE
    return RUNNING


JOBS_SQL = """
    SELECT j.batch_id, j.id, j.prompt, j.status, j.declared_size_meters, j.profile,
           j.requested_profile, j.gate_mode, j.created_at,
           CAST(split_part(j.idempotency_key, ':', -1) AS integer) AS line,
           ARRAY(SELECT p.status FROM part_jobs p WHERE p.job_id = j.id ORDER BY p.ordinal) AS parts
    FROM jobs j WHERE j.batch_id = ANY(:ids)
    ORDER BY j.batch_id, line
"""


def jobs_by_batch(conn: Connection, batch_ids: Sequence[UUID]) -> dict[UUID, list[Row]]:
    """Each batch's jobs in line order, with their parts' statuses."""
    found: dict[UUID, list[Row]] = {batch_id: [] for batch_id in batch_ids}
    if batch_ids:
        for row in conn.execute(text(JOBS_SQL), {"ids": list(batch_ids)}):
            found[row.batch_id].append(row)
    return found


def batch_jobs(conn: Connection, batch_id: UUID) -> list[Row]:
    return jobs_by_batch(conn, [batch_id])[batch_id]


def progress(jobs: Sequence[Row]) -> dict[str, int]:
    counts = Counter(job_state(job.status, job.parts) for job in jobs)
    return {state: counts.get(state, 0) for state in (DONE, AT_GATE, RUNNING, STOPPED)}


def get_batch(conn: Connection, batch_id: UUID) -> Row | None:
    return conn.execute(text(f"SELECT {BATCH_COLUMNS} FROM batches WHERE id = :id"),
                        {"id": batch_id}).one_or_none()


def recent_batches(conn: Connection, limit: int = 50) -> list[Row]:
    """The newest batches first."""
    return conn.execute(
        text(f"SELECT {BATCH_COLUMNS} FROM batches ORDER BY created_at DESC LIMIT :limit"), {"limit": limit},
    ).all()


@dataclass(frozen=True)
class BatchCost:
    """What a batch cost: every job's spend, stopped ones too, and each shipped asset's share."""

    total: Cost
    assets: dict[UUID, Cost]  # cataloged part -> its cost (costs.report)

    @property
    def per_asset(self) -> float | None:
        """The whole batch's spend over the assets it shipped: what one asset really cost."""
        return self.total.total / len(self.assets) if self.assets else None


def batch_cost(conn: Connection, job_ids: Sequence[UUID]) -> BatchCost:
    found = job_costs(conn, job_ids)
    total = sum((cost.total for cost in found.values()), Cost())
    assets: dict[UUID, Cost] = {}
    for cost in found.values():
        assets |= cost.assets
    return BatchCost(total, assets)


def contact_sheet(conn: Connection, batch_id: UUID) -> list[Row]:
    """One row per part of the batch's jobs, in line order: its turntable when cataloged,
    the warnings it shipped with, or the hard clauses that quarantined it."""
    return conn.execute(
        text(
            """
            SELECT j.id AS job_id, j.prompt, j.status AS job_status,
                   CAST(split_part(j.idempotency_key, ':', -1) AS integer) AS line,
                   p.id AS part_id, p.status AS part_status,
                   a.thumbnail_path, a.tris_after, a.bytes_after,
                   ARRAY(SELECT DISTINCT v.clause FROM validation_results v
                         WHERE v.part_job_id = p.id AND NOT v.passed AND v.severity = 'warning'
                         ORDER BY v.clause) AS warnings,
                   ARRAY(SELECT DISTINCT v.clause FROM validation_results v
                         WHERE v.part_job_id = p.id AND NOT v.passed AND v.severity = 'hard'
                         ORDER BY v.clause) AS refused
            FROM jobs j
            LEFT JOIN part_jobs p ON p.job_id = j.id
            LEFT JOIN assets a ON a.part_job_id = p.id
            WHERE j.batch_id = :id
            ORDER BY line, p.ordinal
            """
        ),
        {"id": batch_id},
    ).all()
