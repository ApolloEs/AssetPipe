"""Replay your past gate decisions through a judge, before trusting it with a gate.

    uv run --env-file .env python -m assetpipe.judge.eval --role concept_judge --model haiku
    uv run --env-file .env python -m assetpipe.judge.eval --role asset_judge --model sonnet --limit 20

Each decision you made at a gate (decided_by = 'user') is shown to the judge
exactly as the live judge would see it, and its answer is compared with yours:
- concept gate: your accept means "this candidate" (a view counts as its
  candidate); a regenerate, an edit or a kill means "none acceptable as it is".
  The judge's accept is compared the same way; its edit and regenerate mean none.
- asset gate: your accept against your regenerate, back or reject.

The asset judge needs the preview views. Meshes from before the preview stage
are rendered here, with Blender on this machine, once: they are cached under
storage/eval/previews/.

Every call is paid. The report says what it cost, and it writes nothing to the
database: it prints a summary and writes an HTML page with every case to
storage/eval/.
"""

from __future__ import annotations

import argparse
import hashlib
import html
import json
import os
import subprocess
import sys
import time
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from sqlalchemy import Engine, text

from assetpipe.config import Settings, get_settings
from assetpipe.costs.prices import api_call_cost
from assetpipe.judge import build_judge
from assetpipe.judge.core import (
    AssetCase,
    Candidate,
    ConceptCase,
    Judge,
    JudgeError,
    Judgement,
    profile_line,
)
from assetpipe.llm.config import load_models
from assetpipe.stages.normalize import blender_command, blender_executable
from assetpipe.stages.preview import (
    PREVIEW_SCRIPT,
    PreviewFailed,
    rendered_views,
    write_preview_job,
)

NONE = "none"  # the label for "nothing acceptable as it is"


@dataclass(frozen=True)
class Case:
    decision_id: str
    human: str  # the label you gave: a candidate path, "accept", or NONE
    human_note: str  # your decision and reason, for the report
    concept: ConceptCase | None = None
    asset: AssetCase | None = None
    human_front: str | None = None  # asset: the front you chose on accept (since decision 0014)


@dataclass
class Outcome:
    case: Case
    judgement: Judgement | None = None
    error: str | None = None
    seconds: float = 0.0
    cost_usd: float | None = None


@dataclass
class Summary:
    cases: int = 0
    failed: int = 0
    agreed: int = 0  # accept-or-not matches
    both_accepted: int = 0
    same_pick: int = 0  # concept only: of both_accepted, the same candidate
    you_refused: int = 0
    caught: int = 0  # of you_refused, the judge refused too
    would_auto: int = 0  # confident and unflagged
    would_auto_agreed: int = 0  # of would_auto, fully agreed (and the same pick)
    front_cases: int = 0  # asset only: of both_accepted, those where you chose a front
    same_front: int = 0  # of front_cases, the judge named the same view
    cost_usd: float = 0.0
    unpriced: int = 0
    seconds: float = 0.0
    notes: list[str] = field(default_factory=list)


# --- labels -----------------------------------------------------------------------


def concept_label(subject: dict[str, Any], decision: str) -> str:
    """Your concept decision as a label: the candidate you accepted, or NONE."""
    if decision != "accept" or not subject.get("chosen"):
        return NONE
    chosen = subject["chosen"]
    for candidate, views in (subject.get("views") or {}).items():
        if chosen in {view["path"] for view in views or []}:
            return candidate  # a view counts as its candidate
    return chosen


def judge_concept_label(judgement: Judgement, case: ConceptCase) -> str:
    if judgement.decision != "accept" or judgement.chosen is None:
        return NONE
    for candidate in case.candidates:
        if judgement.chosen == candidate.path or judgement.chosen in {p for _, p in candidate.views}:
            return candidate.path
    return judgement.chosen


def asset_label(decision: str) -> str:
    return "accept" if decision == "accept" else NONE


def summarise(outcomes: Iterable[Outcome], threshold: float) -> Summary:
    summary = Summary()
    for outcome in outcomes:
        summary.cases += 1
        summary.seconds += outcome.seconds
        if outcome.cost_usd is None and outcome.judgement is not None:
            summary.unpriced += 1
        summary.cost_usd += outcome.cost_usd or 0.0
        judgement, case = outcome.judgement, outcome.case
        if judgement is None:
            summary.failed += 1
            continue
        theirs = judge_concept_label(judgement, case.concept) if case.concept else asset_label(judgement.decision)
        yours = case.human
        agreed_accept = (theirs == NONE) == (yours == NONE)
        full = theirs == yours
        summary.agreed += agreed_accept
        if yours != NONE and theirs != NONE:
            summary.both_accepted += 1
            summary.same_pick += full
            if case.asset is not None and case.human_front:
                summary.front_cases += 1
                summary.same_front += judgement.front == case.human_front
        if yours == NONE:
            summary.you_refused += 1
            summary.caught += theirs == NONE
        if judgement.confidence >= threshold and not judgement.flags:
            summary.would_auto += 1
            summary.would_auto_agreed += full
    return summary


# --- reading the decisions --------------------------------------------------------


def _exists(settings: Settings, paths: Iterable[str]) -> bool:
    return all((settings.storage_dir / path).is_file() for path in paths)


def concept_cases(engine: Engine, settings: Settings, provider: str, can_edit: bool) -> tuple[list[Case], int]:
    """Your concept decisions with their images still in storage, and how many were skipped."""
    with engine.connect() as conn:
        rows = conn.execute(
            text(
                """
                SELECT d.id, d.decision, d.reason, d.subject, j.declared_size_meters
                FROM gate_decisions d JOIN jobs j ON j.id = d.job_id
                WHERE d.gate = 'concept' AND d.decided_by = 'user' AND j.provider = :provider
                ORDER BY d.decided_at
                """
            ),
            {"provider": provider},
        ).all()
    cases, skipped = [], 0
    for row in rows:
        subject = row.subject or {}
        candidates = [
            Candidate(c["path"], tuple((v["view"], v["path"]) for v in (subject.get("views") or {}).get(c["path"]) or []))
            for c in subject.get("candidates") or []
        ]
        paths = [c.path for c in candidates] + [p for c in candidates for _, p in c.views]
        if not candidates or not _exists(settings, paths):
            skipped += 1
            continue
        # What the live judge would know of the profile: the request's, else the classifier's
        suggestion = subject.get("suggestion") or {}
        profile = subject.get("requested_profile") or suggestion.get("profile")
        decision = "edit" if subject.get("edit") else row.decision
        cases.append(Case(
            decision_id=str(row.id), human=concept_label(subject, row.decision),
            human_note=f"{decision}: {row.reason or ''}".strip(" :"),
            concept=ConceptCase(prompt=subject.get("prompt", ""), size_m=float(row.declared_size_meters),
                                candidates=candidates, can_edit=can_edit,
                                profile=profile_line(profile, settings.profiles_dir)),
        ))
    return cases, skipped


def render_preview(settings: Settings, mesh: str, up_axis: str | None, cache: Path) -> list[str]:
    """The four views of a stored mesh, rendered once and cached. Stored paths."""
    key = hashlib.sha256(f"{mesh}|{up_axis}".encode()).hexdigest()[:16]
    frames_dir = cache / key
    try:
        frames = rendered_views(frames_dir)
    except PreviewFailed:
        frames_dir.mkdir(parents=True, exist_ok=True)
        job_file = frames_dir / "preview.json"
        write_preview_job(job_file, settings.storage_dir / mesh, up_axis, frames_dir)
        subprocess.run(blender_command(blender_executable(settings), PREVIEW_SCRIPT, job_file),
                       check=True, capture_output=True, timeout=600)
        frames = rendered_views(frames_dir)
    return [f.relative_to(settings.storage_dir).as_posix() for f in frames]


def asset_cases(engine: Engine, settings: Settings, provider: str) -> tuple[list[Case], int]:
    with engine.connect() as conn:
        rows = conn.execute(
            text(
                """
                SELECT d.id, d.decision, d.reason, d.subject, j.prompt, j.profile, j.declared_size_meters
                FROM gate_decisions d JOIN jobs j ON j.id = d.job_id
                WHERE d.gate = 'asset' AND d.decided_by = 'user' AND j.provider = :provider
                ORDER BY d.decided_at
                """
            ),
            {"provider": provider},
        ).all()
    cache = settings.storage_dir / "eval" / "previews"
    cases, skipped = [], 0
    for row in rows:
        subject = row.subject or {}
        mesh, source = subject.get("raw_mesh"), subject.get("source")
        # The live judge sees the generator's up; before it reported one, yours
        up_axis = subject.get("provider_up_axis") or subject.get("up_axis")
        if not mesh or not source or not _exists(settings, [mesh, source]):
            skipped += 1
            continue
        try:
            views = render_preview(settings, mesh, up_axis, cache)
        except (subprocess.SubprocessError, RuntimeError, OSError) as exc:
            print(f"  could not render {mesh}: {exc}", file=sys.stderr)
            skipped += 1
            continue
        decision = "back" if subject.get("back_to_concept") else row.decision
        cases.append(Case(
            decision_id=str(row.id), human=asset_label(row.decision),
            human_note=f"{decision}: {row.reason or ''}".strip(" :"),
            asset=AssetCase(prompt=row.prompt, size_m=float(row.declared_size_meters), source=source,
                            views=views, profile=profile_line(row.profile, settings.profiles_dir)),
            human_front=subject.get("front") if row.decision == "accept" else None,
        ))
    return cases, skipped


# --- running ----------------------------------------------------------------------


def run(judge: Judge, cases: Sequence[Case]) -> list[Outcome]:
    outcomes = []
    for i, case in enumerate(cases, start=1):
        started = time.monotonic()
        outcome = Outcome(case)
        try:
            outcome.judgement = judge.concept(case.concept) if case.concept else judge.asset(case.asset)
            usage = outcome.judgement.usage
        except JudgeError as exc:
            outcome.error, usage = str(exc), exc.usage
        outcome.seconds = time.monotonic() - started
        if usage:
            outcome.cost_usd, _ = api_call_cost(usage.model, usage.input_tokens, usage.output_tokens)
        verdict = outcome.judgement.decision if outcome.judgement else f"failed: {outcome.error}"
        print(f"  {i}/{len(cases)} {verdict} ({outcome.seconds:.1f} s)", file=sys.stderr)
        outcomes.append(outcome)
    return outcomes


def _rate(part: int, whole: int) -> str:
    return f"{part}/{whole} ({100 * part / whole:.0f}%)" if whole else "–"


def summary_lines(role: str, version: str, summary: Summary, threshold: float, skipped: int) -> list[str]:
    s = summary
    answered = s.cases - s.failed
    lines = [
        f"{role}, {version}",
        f"  cases: {s.cases} replayed, {skipped} skipped (images gone or no subject), {s.failed} failed",
        f"  accept or not, as you decided:  {_rate(s.agreed, answered)}",
    ]
    if role == "concept_judge":
        lines.append(f"  same candidate, when both accepted: {_rate(s.same_pick, s.both_accepted)}")
    elif s.front_cases:
        lines.append(f"  same front, when both accepted:  {_rate(s.same_front, s.front_cases)}")
    lines += [
        f"  you refused, it refused too:    {_rate(s.caught, s.you_refused)}",
        (f"  would decide alone (confidence >= {threshold:g}, no flags): {_rate(s.would_auto, answered)},"
         f" of which fully agreed: {_rate(s.would_auto_agreed, s.would_auto)}"),
        f"  cost: ${s.cost_usd:.4f} in total, ${s.cost_usd / max(s.cases, 1):.5f} per gate"
        + (f" ({s.unpriced} unpriced)" if s.unpriced else ""),
        f"  time: {s.seconds / max(s.cases, 1):.1f} s per gate",
    ]
    return lines


def write_report(path: Path, settings: Settings, title: str, lines: Sequence[str],
                 outcomes: Sequence[Outcome]) -> None:
    """One page: the summary, then each case with its images, your decision and the judge's."""
    def img(stored: str, caption: str, mark: bool = False) -> str:
        src = Path(os.path.relpath(settings.storage_dir / stored, path.parent)).as_posix()
        style = "outline:3px solid #2a7;" if mark else ""
        return (f'<figure><img src="{html.escape(src)}" style="{style}">'
                f"<figcaption>{html.escape(caption)}</figcaption></figure>")

    rows = []
    for outcome in outcomes:
        case, j = outcome.case, outcome.judgement
        figures = []
        if case.concept:
            for i, c in enumerate(case.concept.candidates, start=1):
                score = f", score {j.scores.get(c.path):g}" if j and c.path in j.scores else ""
                figures.append(img(c.path, f"C{i}{score}{' (yours)' if case.human == c.path else ''}",
                                   mark=bool(j and judge_concept_label(j, case.concept) == c.path)))
                figures += [img(p, f"C{i}-{v}") for v, p in c.views]
        else:
            figures.append(img(case.asset.source, "source"))
            figures += [img(p, v) for p, v in zip(case.asset.views, ("front", "right", "back", "left"),
                                                    strict=True)]
        if j:
            theirs = (f"{j.decision}, confidence {j.confidence:.2f}"
                      + (f", flags {', '.join(j.flags)}" if j.flags else "")
                      + (f", instruction: {j.instruction}" if j.instruction else "") + f". {j.reason}")
        else:
            theirs = f"failed: {outcome.error}"
        prompt = case.concept.prompt if case.concept else case.asset.prompt
        rows.append(
            f"<section><h2>{html.escape(prompt)}</h2><p><b>You:</b> {html.escape(case.human_note)}<br>"
            f"<b>Judge:</b> {html.escape(theirs)}</p><div class=row>{''.join(figures)}</div></section>"
        )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "<!doctype html><meta charset=utf-8><title>" + html.escape(title) + "</title>"
        "<style>body{font:14px system-ui;margin:16px;max-width:1200px}"
        ".row{display:flex;flex-wrap:wrap;gap:8px}figure{margin:0}img{width:160px;background:#eee}"
        "figcaption{font-size:12px}section{border-top:1px solid #ccc;padding:8px 0}</style>"
        f"<h1>{html.escape(title)}</h1><pre>{html.escape(chr(10).join(lines))}</pre>{''.join(rows)}",
        encoding="utf-8",
    )


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m assetpipe.judge.eval", description=__doc__.split("\n")[0])
    parser.add_argument("--role", required=True, choices=["concept_judge", "asset_judge"])
    parser.add_argument("--model", help="a model key in models.yaml (default: the role's own)")
    parser.add_argument("--provider", default="trellis2", help="replay only this provider's jobs")
    parser.add_argument("--limit", type=int, help="replay at most the latest N decisions")
    args = parser.parse_args(argv)

    settings = get_settings()
    judge = build_judge(args.role, settings, args.model)
    if judge is None:
        print(f"{args.role}: the model's API key is not set", file=sys.stderr)
        return 2
    from assetpipe.db.engine import get_engine
    from assetpipe.providers import build_providers

    engine = get_engine()
    if args.role == "concept_judge":
        providers = build_providers(replace(settings, gpu_url=settings.gpu_url or "http://unused"))
        provider = providers.get(args.provider)
        can_edit = bool(provider and provider.capabilities().image_editing)
        cases, skipped = concept_cases(engine, settings, args.provider, can_edit)
    else:
        cases, skipped = asset_cases(engine, settings, args.provider)
    if args.limit:
        skipped += max(0, len(cases) - args.limit)
        cases = cases[-args.limit:]
    if not cases:
        print("no decisions to replay", file=sys.stderr)
        return 1

    threshold = load_models().roles[args.role].auto_threshold
    outcomes = run(judge, cases)
    lines = summary_lines(args.role, judge.version, summarise(outcomes, threshold), threshold, skipped)
    print("\n".join(lines))
    model = args.model or load_models().roles[args.role].model
    report = settings.storage_dir / "eval" / f"{datetime.now(UTC).date().isoformat()}-{args.role}-{model}.html"
    write_report(report, settings, f"{args.role} with {model}", lines, outcomes)
    raw = report.with_suffix(".json")
    raw.write_text(json.dumps([
        {"decision_id": o.case.decision_id, "you": o.case.human, "error": o.error, "seconds": o.seconds,
         "cost_usd": o.cost_usd,
         "judge": o.judgement and {"decision": o.judgement.decision, "chosen": o.judgement.chosen,
                                   "confidence": o.judgement.confidence, "flags": o.judgement.flags,
                                   "reason": o.judgement.reason, "scores": o.judgement.scores}}
        for o in outcomes
    ], indent=1), encoding="utf-8")
    print(f"report: {report}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
