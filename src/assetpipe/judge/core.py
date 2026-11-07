"""The judge: what it is shown at each gate, what it may answer, and the strict
check of its answer.

Shared by the judge stage (live gates) and the eval (replayed gates), so both
ask exactly the same question. The model and the prompt come from models.yaml
(roles concept_judge and asset_judge); this module builds the content around
the prompt: the job's facts as text, then the images, each labelled.

At the concept gate the candidates are labelled C1, C2, ... and their other
views C1-back, C1-side, ...; the judge answers with a label and the answer is
stored as that image's path, as the gate stores what a reviewer chose. The
candidates are shown in an order fixed by a hash of their paths, not the
generator's: the first eval found a model favouring the last position.

The reply is constrained to a schema and then checked again: an unknown label,
a confidence outside 0..1, an unknown flag or a missing score is a JudgeError,
never a guess.
"""

from __future__ import annotations

import hashlib
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from assetpipe.contract.profile import FRONTS, ProfileError, load_profile
from assetpipe.llm.backends import Backend, Content, Image, LlmError, Usage

CONCEPT_DECISIONS = ("accept", "edit", "regenerate")
ASSET_DECISIONS = ("accept", "regenerate")
CONCEPT_FLAGS = ("off_prompt", "several_objects", "cropped", "busy_background", "text_or_watermark",
                 "unclear_shape", "thin_parts", "other")
ASSET_FLAGS = ("missing_parts", "loose_parts", "holes", "wrong_shape", "upside_down", "thin_parts_lost",
               "texture_wrong", "other")
PREVIEW_VIEWS = FRONTS  # the order the preview renders them; the judge names the front by one
MAX_REASON = 500
MAX_INSTRUCTION = 300
TIMEOUT_SECONDS = 120.0
# Thinking tokens count toward max_tokens: room for a model that thinks first
CONCEPT_MAX_TOKENS = 8000
ASSET_MAX_TOKENS = 8000


class JudgeError(LlmError):
    """No usable judgement: the gate waits for a person."""


@dataclass(frozen=True)
class Candidate:
    path: str  # as stored: relative to the storage root
    views: Sequence[tuple[str, str]] = ()  # (view name, stored path)


@dataclass(frozen=True)
class ConceptCase:
    prompt: str
    size_m: float
    candidates: Sequence[Candidate]
    can_edit: bool
    profile: str | None = None  # "name: description", when the profile is known


@dataclass(frozen=True)
class AssetCase:
    prompt: str
    size_m: float
    source: str  # stored path of the image the mesh was made from
    views: Sequence[str]  # stored paths of the preview, in PREVIEW_VIEWS order
    profile: str | None = None


@dataclass(frozen=True)
class Judgement:
    decision: str
    confidence: float
    flags: tuple[str, ...]
    reason: str
    chosen: str | None = None  # stored path of the chosen image (concept accept or edit)
    instruction: str | None = None  # concept edit
    scores: dict[str, float] = field(default_factory=dict)  # concept: stored candidate path -> 0..10
    front: str | None = None  # asset: the preview view showing the front; None when it can't tell
    usage: Usage | None = None


# --- concept gate -----------------------------------------------------------------


def presented(case: ConceptCase) -> list[Candidate]:
    """The candidates in the order the judge sees them: shuffled, the same way every time."""
    return sorted(case.candidates, key=lambda c: hashlib.sha256(c.path.encode()).hexdigest())


def concept_labels(case: ConceptCase) -> dict[str, str]:
    """Label -> stored path, for every image of the round."""
    labels = {}
    for i, candidate in enumerate(presented(case), start=1):
        labels[f"C{i}"] = candidate.path
        for view, path in candidate.views:
            labels[f"C{i}-{view}"] = path
    return labels


def concept_schema(case: ConceptCase) -> dict[str, Any]:
    decisions = [d for d in CONCEPT_DECISIONS if d != "edit" or case.can_edit]
    candidates = [f"C{i}" for i in range(1, len(case.candidates) + 1)]
    return {
        "type": "object",
        "properties": {
            "decision": {"type": "string", "enum": decisions},
            "chosen": {"type": "string", "enum": [*concept_labels(case), ""]},
            "instruction": {"type": "string"},
            "scores": {
                "type": "object",
                "properties": {label: {"type": "number"} for label in candidates},
                "required": candidates,
                "additionalProperties": False,
            },
            "confidence": {"type": "number"},
            "flags": {"type": "array", "items": {"type": "string", "enum": list(CONCEPT_FLAGS)}},
            "reason": {"type": "string"},
        },
        "required": ["decision", "chosen", "instruction", "scores", "confidence", "flags", "reason"],
        "additionalProperties": False,
    }


def profile_line(name: str | None, profiles_dir: Path) -> str | None:
    """The profile as the judge reads it: its name and description, and whether
    its front must be named (decision 0014). None when unknown or since removed."""
    if not name:
        return None
    try:
        profile = load_profile(name, profiles_dir)
    except ProfileError:
        return None
    line = f"{name}: {profile.description}"
    return line + " (its front matters: name the view that shows it)" if profile.front_required else line


def _facts(prompt: str, size_m: float, profile: str | None) -> str:
    lines = [f"<prompt>\n{prompt}\n</prompt>", f"Declared size: {size_m:g} m along its longest side."]
    if profile:
        lines.append(f"Profile: {profile}")
    return "\n".join(lines)


def concept_content(case: ConceptCase, root: Path) -> Content:
    content: list[str | Image] = [
        _facts(case.prompt, case.size_m, case.profile),
        f"The candidates {'can' if case.can_edit else 'cannot'} be edited.",
    ]
    for i, candidate in enumerate(presented(case), start=1):
        content += [f"Candidate C{i}:", Image(root / candidate.path)]
        for view, path in candidate.views:
            content += [f"C{i}-{view}: the {view} view of candidate C{i}:", Image(root / path)]
    return content


def parse_concept(data: dict[str, Any], case: ConceptCase, usage: Usage | None) -> Judgement:
    def refuse(message: str) -> JudgeError:
        return JudgeError(message, billed=True, usage=usage)

    _expect_keys(data, {"decision", "chosen", "instruction", "scores", "confidence", "flags", "reason"}, refuse)
    decision = data["decision"]
    if decision not in CONCEPT_DECISIONS or (decision == "edit" and not case.can_edit):
        raise refuse(f"decision {decision!r} is not allowed here")
    labels = concept_labels(case)
    chosen = data["chosen"] or None
    if decision == "regenerate":
        chosen = None  # a regenerate chooses nothing, whatever it named
    elif chosen not in labels:
        raise refuse(f"{decision} needs one of the images, got {data['chosen']!r}")
    instruction = " ".join(str(data["instruction"]).split()) or None
    if decision == "edit" and not instruction:
        raise refuse("an edit needs an instruction")
    if instruction and len(instruction) > MAX_INSTRUCTION:
        raise refuse("the instruction is too long")
    candidates = {f"C{i}": c.path for i, c in enumerate(presented(case), start=1)}
    scores = data["scores"]
    if not isinstance(scores, dict) or set(scores) != set(candidates):
        raise refuse(f"scores must cover exactly {', '.join(candidates)}")
    checked_scores = {}
    for label, score in scores.items():
        if not isinstance(score, int | float) or isinstance(score, bool) or not 0 <= score <= 10:
            raise refuse(f"score {label} must be from 0 to 10")
        checked_scores[candidates[label]] = float(score)
    return Judgement(
        decision=decision, chosen=labels[chosen] if chosen else None,
        instruction=instruction if decision == "edit" else None, scores=checked_scores,
        confidence=_confidence(data["confidence"], refuse), flags=_flags(data["flags"], CONCEPT_FLAGS, refuse),
        reason=_reason(data["reason"], refuse), usage=usage,
    )


# --- asset gate -------------------------------------------------------------------


def asset_schema() -> dict[str, Any]:
    return {
        "type": "object",
        "properties": {
            "decision": {"type": "string", "enum": list(ASSET_DECISIONS)},
            # Which view shows the front ("" when it can't tell): decision 0014
            "front": {"type": "string", "enum": [*PREVIEW_VIEWS, ""]},
            "confidence": {"type": "number"},
            "flags": {"type": "array", "items": {"type": "string", "enum": list(ASSET_FLAGS)}},
            "reason": {"type": "string"},
        },
        "required": ["decision", "front", "confidence", "flags", "reason"],
        "additionalProperties": False,
    }


def asset_content(case: AssetCase, root: Path) -> Content:
    if len(case.views) != len(PREVIEW_VIEWS):
        raise ValueError(f"the asset judge needs the {len(PREVIEW_VIEWS)} preview views")
    content: list[str | Image] = [_facts(case.prompt, case.size_m, case.profile),
                                  "The source image:", Image(root / case.source)]
    for view, path in zip(PREVIEW_VIEWS, case.views, strict=True):
        content += [f"The raw mesh, {view} view:", Image(root / path)]
    return content


def parse_asset(data: dict[str, Any], usage: Usage | None) -> Judgement:
    def refuse(message: str) -> JudgeError:
        return JudgeError(message, billed=True, usage=usage)

    _expect_keys(data, {"decision", "front", "confidence", "flags", "reason"}, refuse)
    if data["decision"] not in ASSET_DECISIONS:
        raise refuse(f"decision {data['decision']!r} is not allowed here")
    front = data["front"] or None
    if front is not None and front not in PREVIEW_VIEWS:
        raise refuse(f"front must be one of {', '.join(PREVIEW_VIEWS)} or empty, got {front!r}")
    return Judgement(
        decision=data["decision"], front=front, confidence=_confidence(data["confidence"], refuse),
        flags=_flags(data["flags"], ASSET_FLAGS, refuse), reason=_reason(data["reason"], refuse), usage=usage,
    )


# --- shared checks ----------------------------------------------------------------


def _expect_keys(data: dict[str, Any], keys: set[str], refuse) -> None:
    if set(data) != keys:
        raise refuse(f"unexpected reply shape: {sorted(data)}")


def _confidence(value: Any, refuse) -> float:
    if not isinstance(value, int | float) or isinstance(value, bool) or not 0 <= value <= 1:
        raise refuse(f"confidence must be from 0 to 1, got {value!r}")
    return float(value)


def _flags(value: Any, allowed: Sequence[str], refuse) -> tuple[str, ...]:
    if not isinstance(value, list) or any(flag not in allowed for flag in value):
        raise refuse(f"unknown flags: {value!r}")
    return tuple(dict.fromkeys(value))  # in order, once each


def _reason(value: Any, refuse) -> str:
    if not isinstance(value, str) or not value.strip():
        raise refuse("the judgement has no reason")
    reason = " ".join(value.split())
    return reason if len(reason) <= MAX_REASON else reason[: MAX_REASON - 1].rstrip() + "…"


# --- the judge ----------------------------------------------------------------------


class Judge:
    """One role's model and prompt. root: where stored paths are read from."""

    def __init__(self, backend: Backend, prompt: str, version: str, root: Path) -> None:
        self._backend = backend
        self._prompt = prompt
        self.version = version
        self.root = root
        self.model = backend.spec.model
        self.billed_as = backend.spec.billed_as

    def concept(self, case: ConceptCase) -> Judgement:
        reply = self._call(concept_content(case, self.root), concept_schema(case), CONCEPT_MAX_TOKENS)
        return parse_concept(reply.data, case, reply.usage)

    def asset(self, case: AssetCase) -> Judgement:
        reply = self._call(asset_content(case, self.root), asset_schema(), ASSET_MAX_TOKENS)
        return parse_asset(reply.data, reply.usage)

    def _call(self, content: Content, schema: dict[str, Any], max_tokens: int):
        try:
            return self._backend.complete(self._prompt, content, schema, max_tokens=max_tokens,
                                          timeout=TIMEOUT_SECONDS)
        except JudgeError:
            raise
        except LlmError as exc:
            raise JudgeError(str(exc), billed=exc.billed, usage=exc.usage) from exc
