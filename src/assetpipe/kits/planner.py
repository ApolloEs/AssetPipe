"""The kit planner: a prompt and its approved image -> a draft list of parts.

The model and prompt come from models.yaml (role kit_planner). The LLM drafts;
a person approves at the plan gate (spec 5.5). The reply is constrained to a
schema and then checked by the same rules as a hand edit (kits/plan.py):
anything unusable is a PlannerError, never a guess.

The backend is injected, so tests pass a fake and never reach the network.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from assetpipe.contract.profile import Profile
from assetpipe.kits.plan import (
    AXES,
    BOX_SIDES,
    MAX_PARTS,
    PIVOT_VALUES,
    KitPlan,
    parse_plan,
)
from assetpipe.llm.backends import Backend, Image, LlmError, Usage

TIMEOUT_SECONDS = 120.0
MAX_TOKENS = 8000  # thinking counts toward it


class PlannerError(LlmError):
    """No usable draft: the plan gate opens for a person to fill in."""


@dataclass(frozen=True)
class Draft:
    plan: KitPlan
    usage: Usage | None


def system_prompt(template: str, profiles: Sequence[Profile]) -> str:
    return template.replace("{profiles}", "\n".join(f"- {p.name}: {p.description}" for p in profiles))


def reply_schema(profiles: Sequence[Profile]) -> dict[str, Any]:
    number = {"type": "number"}
    part = {
        "type": "object",
        "properties": {
            "name": {"type": "string"},
            "prompt": {"type": "string"},
            "size_m": number,
            "box_m": {"anyOf": [
                {"type": "object", "properties": {side: number for side in BOX_SIDES},
                 "required": list(BOX_SIDES), "additionalProperties": False},
                {"type": "null"},
            ]},
            "profile": {"type": "string", "enum": [p.name for p in profiles]},
            "count": {"type": "integer"},
            "pivot": {"type": "object",
                      "properties": {axis: {"type": "string", "enum": list(PIVOT_VALUES)} for axis in AXES},
                      "required": list(AXES), "additionalProperties": False},
            "placements": {"type": "array", "items": {
                "type": "object", "properties": {key: number for key in (*AXES, "turn")},
                "required": [*AXES, "turn"], "additionalProperties": False,
            }},
        },
        "required": ["name", "prompt", "size_m", "box_m", "profile", "count", "pivot", "placements"],
        "additionalProperties": False,
    }
    return {
        "type": "object",
        "properties": {
            "style": {"type": "string"},
            "grid_m": {"anyOf": [number, {"type": "null"}]},
            "parts": {"type": "array", "items": part},
        },
        "required": ["style", "grid_m", "parts"],
        "additionalProperties": False,
    }


class KitPlanner:
    def __init__(self, backend: Backend, template: str, version: str) -> None:
        self._backend = backend
        self._template = template
        self.version = version
        self.billed_as = backend.spec.billed_as

    def plan(self, prompt: str, size_m: float, anchor: Path, profiles: Sequence[Profile]) -> Draft:
        facts = (f"<prompt>\n{prompt}\n</prompt>\n"
                 f"The whole object's longest side is {size_m:g} m. At most {MAX_PARTS} parts. "
                 "The approved image of the whole object:")
        try:
            reply = self._backend.complete(
                system_prompt(self._template, profiles), [facts, Image(anchor)], reply_schema(profiles),
                max_tokens=MAX_TOKENS, timeout=TIMEOUT_SECONDS,
            )
        except LlmError as exc:
            raise PlannerError(str(exc), billed=exc.billed, usage=exc.usage) from exc
        plan, errors = parse_plan(reply.data, [p.name for p in profiles])
        if plan is None:
            raise PlannerError("unusable draft: " + "; ".join(errors), billed=True, usage=reply.usage)
        return Draft(plan, reply.usage)
