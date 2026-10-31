"""Studies side by side: the same prompts made with different generation settings.

    GET /studies                        every study submitted, per provider
    GET /studies/<name>?provider=...    one row per prompt, one column per variant
    GET /studies/<name>.json            the same figures, for writing the decision

A study's jobs are found by their idempotency keys (assetpipe.study), so the
page needs neither the study file nor a table. Columns are ordered as they
were submitted, which is the file's order; the first is the baseline every
other column is compared with.

Per cell: the concept picked, the settings the mesh was actually made with
(part_jobs.mesh_generation), triangles from TRELLIS.2's sampler to what
shipped, the mesh's own GPU time and dollars, the job's total, the contract's
C5, C6 and E5, the file size and the turntable. The mesh's own dollars are the
comparable figure: the total carries a share of the session's overhead, which
grows with GPU-seconds and with whatever else ran in that session.
"""

from __future__ import annotations

import hashlib
import json
import statistics
from collections import defaultdict
from collections.abc import Iterable
from decimal import Decimal
from pathlib import Path
from typing import Any
from uuid import UUID

from flask import Blueprint, Response, abort, render_template, request
from PIL import Image, ImageChops, ImageStat
from sqlalchemy import Connection, text

from assetpipe.costs.report import job_costs
from assetpipe.study import KEY_PREFIX, NAME, key_prefix, parse_key
from assetpipe.web import services

bp = Blueprint("studies", __name__, url_prefix="/studies")

# Mean difference over every pixel and channel, on 0-255, under which two picks
# count as the same image drawn twice (GPU kernels need not be bit-exact between runs)
NEAR_IDENTICAL = 1.0

# The figures compared across columns and summarised per profile:
# (key, label, how a difference reads: "ratio" or "difference")
METRICS = (
    ("mesh_seconds", "Mesh GPU-s", "ratio"),
    ("mesh_usd", "Mesh $ (own GPU time)", "ratio"),
    ("sampled_faces", "Faces sampled", "ratio"),
    ("peak_vram_gb", "Peak VRAM GB", "ratio"),
    ("open_edges", "C5 open edges", "difference"),
    ("components", "C6 pieces", "difference"),
    ("texture_used", "E5 texture used", "points"),
    ("bytes", "File size", "ratio"),
)


# --- reading -------------------------------------------------------------------------


def list_studies(conn: Connection) -> list[dict[str, Any]]:
    """Every (study, provider) with jobs, newest activity first."""
    rows = conn.execute(
        text(
            "SELECT idempotency_key, status, updated_at FROM jobs "
            "WHERE starts_with(idempotency_key, :prefix)"
        ),
        {"prefix": f"{KEY_PREFIX}:"},
    ).all()
    found: dict[tuple[str, str], dict[str, Any]] = {}
    for row in rows:
        key = parse_key(row.idempotency_key)
        if key is None:
            continue
        study = found.setdefault((key.name, key.provider), {
            "name": key.name, "provider": key.provider, "jobs": 0, "done": 0,
            "prompts": set(), "variants": set(), "updated_at": row.updated_at,
        })
        study["jobs"] += 1
        study["done"] += row.status in ("DONE", "QUARANTINED", "FAILED", "KILLED")
        study["prompts"].add(key.row)
        study["variants"].add(key.variant)
        study["updated_at"] = max(study["updated_at"], row.updated_at)
    studies = sorted(found.values(), key=lambda s: s["updated_at"], reverse=True)
    for study in studies:
        study["prompts"], study["variants"] = len(study["prompts"]), len(study["variants"])
    return studies


def load_study_page(conn: Connection, name: str, provider: str, storage_dir: Path) -> dict[str, Any]:
    """Everything the page and its JSON show, for one study on one provider."""
    jobs = conn.execute(
        text(
            """
            SELECT j.id, j.idempotency_key, j.prompt, j.status, j.profile, j.requested_profile,
                   j.seed, j.generation, j.concept_paths, j.selected_concept_path, j.created_at,
                   p.id AS part_id, p.status AS part_status, p.source_image_path, p.raw_mesh_path,
                   p.raw_tri_count, p.normalized_tri_count, p.normalized_glb_path,
                   p.optimized_glb_path, p.mesh_generation,
                   a.glb_path, a.thumbnail_path, a.tris_after, a.bytes_after
            FROM jobs j
            LEFT JOIN LATERAL (SELECT * FROM part_jobs WHERE job_id = j.id ORDER BY ordinal LIMIT 1) p ON true
            LEFT JOIN assets a ON a.part_job_id = p.id
            WHERE starts_with(j.idempotency_key, :prefix)
            ORDER BY j.created_at
            """
        ),
        {"prefix": key_prefix(name, provider)},
    ).mappings().all()
    jobs = [dict(job, key=parse_key(job["idempotency_key"])) for job in jobs]
    jobs = [job for job in jobs if job["key"] is not None]
    part_ids = [job["part_id"] for job in jobs if job["part_id"]]
    meshes = _meshes(conn, part_ids)
    contract = _contract(conn, part_ids)
    costs = job_costs(conn, [job["id"] for job in jobs])

    variants: list[str] = []
    for job in jobs:  # oldest first: the order they were submitted in
        if job["key"].variant not in variants:
            variants.append(job["key"].variant)
    rows: dict[int, dict[str, Any]] = {}
    for job in jobs:
        key = job["key"]
        row = rows.setdefault(key.row, {"row": key.row, "prompt": job["prompt"], "cells": {}})
        cost = costs[job["id"]].total
        row["cells"][key.variant] = _cell(
            job, meshes.get(job["part_id"]), contract.get(job["part_id"], {}), cost
        )

    for row in rows.values():
        first = row["cells"].get(variants[0]) if variants else None
        row["profile"] = next((c["profile"] for c in row["cells"].values() if c["profile"]), None)
        row["pick"] = compare_picks([row["cells"][v]["source_image"] for v in variants if v in row["cells"]],
                                    storage_dir)
        for variant in variants[1:]:
            cell = row["cells"].get(variant)
            if cell and first:
                cell["vs_first"] = {key: compare(first[key], cell[key], kind) for key, _, kind in METRICS}

    ordered = [rows[n] for n in sorted(rows)]
    return {
        "name": name, "provider": provider, "variants": variants, "rows": ordered,
        "summary": summarise(ordered, variants),
        "metrics": [{"key": key, "label": label} for key, label, _ in METRICS],
    }


def _meshes(conn: Connection, part_ids: list[UUID]) -> dict[UUID, dict[str, Any]]:
    """Per part, its last mesh's GPU time and dollars, and how many meshes it took."""
    if not part_ids:
        return {}
    rows = conn.execute(
        text(
            """
            SELECT DISTINCT ON (c.part_job_id) c.part_job_id, c.quantity, c.cost_usd,
                   count(*) OVER (PARTITION BY c.part_job_id) AS meshes
            FROM cost_events c JOIN tasks t ON t.id = c.task_id
            WHERE c.part_job_id = ANY(:ids) AND c.kind = 'gpu_seconds' AND t.stage = 'mesh'
            ORDER BY c.part_job_id, c.created_at DESC
            """
        ),
        {"ids": part_ids},
    ).all()
    return {row.part_job_id: {"seconds": _f(row.quantity), "usd": _f(row.cost_usd), "meshes": row.meshes}
            for row in rows}


def _contract(conn: Connection, part_ids: list[UUID]) -> dict[UUID, dict[str, dict[str, Any]]]:
    """Per part, each clause of its latest validate run: {clause: {passed, severity, detail}}.

    LOD0 only (and the clauses about the whole asset): a study compares what
    the generator made, and the cheaper levels' rows would overwrite LOD0's.
    """
    if not part_ids:
        return {}
    rows = conn.execute(
        text(
            """
            WITH latest AS (
                SELECT DISTINCT ON (v.part_job_id) v.part_job_id, v.task_id
                FROM validation_results v JOIN tasks t ON t.id = v.task_id
                WHERE v.part_job_id = ANY(:ids) AND t.stage = 'validate'
                ORDER BY v.part_job_id, v.created_at DESC
            )
            SELECT v.part_job_id, v.clause, v.passed, v.severity, v.detail
            FROM validation_results v JOIN latest l ON l.task_id = v.task_id
            WHERE v.lod = 0
            """
        ),
        {"ids": part_ids},
    ).all()
    found: dict[UUID, dict[str, dict[str, Any]]] = defaultdict(dict)
    for row in rows:
        found[row.part_job_id][row.clause] = {"passed": row.passed, "severity": row.severity,
                                              "detail": row.detail or {}}
    return found


def _cell(job: dict[str, Any], mesh: dict[str, Any] | None, clauses: dict[str, dict], cost) -> dict[str, Any]:
    made = job["mesh_generation"] or {}
    mesh = mesh or {}
    return {
        "job_id": job["id"],
        "part_id": job["part_id"],
        "status": job["status"],
        "part_status": job["part_status"],
        "profile": job["profile"] or job["requested_profile"],
        "seed": job["seed"],
        "asked": job["generation"],
        "pick": _pick(job),
        "source_image": job["source_image_path"],
        "made_with": job["mesh_generation"],
        "regenerated": (mesh.get("meshes") or 0) > 1,
        "triangles": {
            "sampled": made.get("sampled_faces"), "raw": job["raw_tri_count"],
            "normalized": job["normalized_tri_count"], "shipped": job["tris_after"],
        },
        "sampled_faces": made.get("sampled_faces"),
        "mesh_seconds": mesh.get("seconds"),
        "sample_seconds": made.get("sample_seconds"),
        "export_seconds": made.get("export_seconds"),
        "peak_vram_gb": made.get("peak_vram_gb"),
        "mesh_usd": mesh.get("usd"),
        # The job's whole cost: concepts, classifying and its share of overhead too
        "total_usd": cost.total,
        "total_known": cost.known,
        "open_edges": _detail(clauses, "C5", "open_edges"),
        "components": _detail(clauses, "C6", "components"),
        "texture_used": _detail(clauses, "E5", "used_share"),
        "warnings": sorted(c for c, r in clauses.items() if not r["passed"] and r["severity"] == "warning"),
        "failed": sorted(c for c, r in clauses.items() if not r["passed"] and r["severity"] != "warning"),
        # What shipped; a quarantined part's normalized size (D3) instead
        "bytes": job["bytes_after"] if job["bytes_after"] is not None else _detail(clauses, "D3", "bytes"),
        "bytes_shipped": job["bytes_after"] is not None,
        "files": {
            "turntable": job["thumbnail_path"],
            "final": job["glb_path"] or job["optimized_glb_path"] or job["normalized_glb_path"],
            "raw": job["raw_mesh_path"],
        },
    }


def _pick(job: dict[str, Any]) -> dict[str, Any] | None:
    """Which candidate of the job's last round was accepted, if any."""
    chosen = job["selected_concept_path"]
    if not chosen:
        return None
    for index, candidate in enumerate(job["concept_paths"] or []):
        if candidate.get("path") == chosen:
            return {"index": index, "seed": candidate.get("seed"), "path": chosen}
    return {"index": None, "seed": None, "path": chosen}  # a view of a candidate


def _detail(clauses: dict[str, dict], clause: str, key: str) -> Any:
    return clauses.get(clause, {}).get("detail", {}).get(key)


def _f(value: Any) -> float | None:
    return None if value is None else float(value)


# --- comparing -----------------------------------------------------------------------


def compare_picks(paths: list[str | None], storage_dir: Path) -> str:
    """Whether every column of a row meshed the same image: "identical",
    "near-identical", "differs", or "waiting" while any has none yet."""
    if not paths or any(p is None for p in paths):
        return "waiting"
    files = [storage_dir / p for p in paths]
    if not all(f.is_file() for f in files):
        return "waiting"
    digests = {hashlib.sha256(f.read_bytes()).hexdigest() for f in files}
    if len(digests) == 1:
        return "identical"
    try:
        images = [Image.open(f).convert("RGB") for f in files]
    except OSError:
        return "differs"
    first = images[0]
    for other in images[1:]:
        if other.size != first.size:
            return "differs"
        means = ImageStat.Stat(ImageChops.difference(first, other)).mean
        if sum(means) / len(means) >= NEAR_IDENTICAL:
            return "differs"
    return "near-identical"


def compare(base: Any, value: Any, kind: str) -> str | None:
    """How a column's figure reads against the first column's: ×2.4, +12, -3 pts."""
    if base is None or value is None:
        return None
    if kind == "ratio":
        return f"×{value / base:.1f}" if base else None
    if kind == "points":
        return f"{(value - base) * 100:+.0f} pts"
    return f"{value - base:+,.0f}"


def summarise(rows: Iterable[dict[str, Any]], variants: list[str]) -> list[dict[str, Any]]:
    """Per profile, each metric's median per variant over the prompts that have it."""
    by_profile: dict[str, dict[str, list[dict]]] = defaultdict(lambda: defaultdict(list))
    for row in rows:
        for variant, cell in row["cells"].items():
            by_profile[row["profile"] or "unconfirmed"][variant].append(cell)
    summary = []
    for profile in sorted(by_profile):
        cells = by_profile[profile]
        table = {"profile": profile, "prompts": max(len(c) for c in cells.values()), "metrics": []}
        for key, label, _ in METRICS:
            medians = {}
            for variant in variants:
                values = [c[key] for c in cells.get(variant, []) if c[key] is not None]
                medians[variant] = statistics.median(values) if values else None
            table["metrics"].append({"key": key, "label": label, "medians": medians})
        summary.append(table)
    return summary


# --- pages ---------------------------------------------------------------------------


@bp.get("")
def index() -> str:
    with services().engine.connect() as conn:
        studies = list_studies(conn)
    return render_template("studies/index.html", studies=studies)


@bp.get("/<name>.json")
def study_json(name: str) -> Response:
    page = _page(name)
    return Response(json.dumps(page, default=_json_default, indent=1), mimetype="application/json")


@bp.get("/<name>")
def study(name: str) -> str:
    page = _page(name)
    return render_template("studies/study.html", study=page)


def _page(name: str) -> dict[str, Any]:
    if not NAME.match(name):
        abort(404)
    svc = services()
    with svc.engine.connect() as conn:
        providers = [s["provider"] for s in list_studies(conn) if s["name"] == name]
        if not providers:
            abort(404)
        # The latest provider by default: the real run after its rehearsal
        provider = request.args.get("provider") or providers[0]
        if provider not in providers:
            abort(404)
        page = load_study_page(conn, name, provider, svc.settings.storage_dir)
    page["providers"] = providers
    return page


def _json_default(value: Any) -> Any:
    if isinstance(value, (UUID, Path)):
        return str(value)
    if isinstance(value, Decimal):
        return float(value)
    if hasattr(value, "isoformat"):
        return value.isoformat()
    raise TypeError(f"{type(value).__name__} is not JSON")
