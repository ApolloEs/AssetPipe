"""The LLM classifier: one short call per job, to the model models.yaml names

The prompt is prompts/classifier.md, with {profiles} replaced by the profile
list. The reply is constrained to a JSON schema whose mode and profile are
enums of the known values, and is still parsed strictly: anything unexpected
is a ClassifierError, never a guess. A failed call is not replaced by the
keyword answer, so the dashboard shows the API failing instead of hiding it.

The backend is injected, so tests pass a fake and never reach the network.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Sequence
from typing import Any

from assetpipe.classifier.base import MODES, ClassifierError, Suggestion, checked
from assetpipe.contract.profile import Profile
from assetpipe.llm.backends import Backend, LlmError

TIMEOUT_SECONDS = 20.0
MAX_TOKENS = 300


def system_prompt(template: str, profiles: Sequence[Profile]) -> str:
    return template.replace("{profiles}", "\n".join(f"- {p.name}: {p.description}" for p in profiles))


def reply_schema(profiles: Sequence[Profile]) -> dict[str, Any]:
    return {
        "type": "object",
        "properties": {
            "mode": {"type": "string", "enum": list(MODES)},
            "profile": {"type": "string", "enum": [p.name for p in profiles]},
            "reason": {"type": "string"},
        },
        "required": ["mode", "profile", "reason"],
        "additionalProperties": False,
    }


class LlmClassifier:
    def __init__(self, backend: Backend, template: str, version: str) -> None:
        self._backend = backend
        self._template = template
        self.version = version
        self.billed_as = backend.spec.billed_as

    def classify(self, prompt: str, profiles: Sequence[Profile]) -> Suggestion:
        try:
            reply = self._backend.complete(
                system_prompt(self._template, profiles),
                [f"<prompt>\n{prompt}\n</prompt>"],
                reply_schema(profiles),
                max_tokens=MAX_TOKENS, timeout=TIMEOUT_SECONDS,
            )
        except LlmError as exc:
            raise ClassifierError(str(exc), billed=exc.billed, usage=exc.usage) from exc

        data = reply.data
        try:
            if set(data) != {"mode", "profile", "reason"}:
                raise ClassifierError(f"unexpected reply shape: {sorted(data)}", billed=True)
            suggestion = checked(data["mode"], data["profile"], data["reason"], profiles, billed=True)
        except ClassifierError as exc:
            exc.usage = reply.usage  # charged even though unusable
            raise
        return dataclasses.replace(suggestion, usage=reply.usage)
