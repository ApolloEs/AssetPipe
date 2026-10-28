"""The LLM classifier: one short Claude call per job

The reply is constrained to a JSON schema whose mode and profile are enums of
the known values, and is still parsed strictly: anything unexpected is a
ClassifierError, never a guess. A failed call is not replaced by the keyword
answer, so the dashboard shows the API failing instead of hiding it.

The client is injected, so tests pass a fake and never reach the network.
"""

from __future__ import annotations

import dataclasses
import json
from collections.abc import Sequence
from typing import Any

import anthropic

from assetpipe.classifier.base import MODES, ClassifierError, Suggestion, Usage, checked
from assetpipe.contract.profile import Profile

# Bump on any edit to SYSTEM or the request, so agreement is counted per prompt
PROMPT_VERSION = 1
TIMEOUT_SECONDS = 20.0
MAX_TOKENS = 300

SYSTEM = """\
You classify prompts for a 3D asset pipeline. Each prompt describes one asset \
to generate. Choose its mode and its profile.

Mode:
- "single": the asset is generated as one mesh.
- "kit": the asset is generated as separate parts. Choose kit only when at \
least one of these holds: parts must move independently (opening doors, \
turning wheels); the asset is seen from inside (a room, a vehicle cabin); \
its parts are reused across assets (a modular wall set); or it is too \
complex for one generation.
When in doubt, choose "single". A single asset can be split into a kit later; \
a wrong kit wastes a generation for every part.

Profile: the category whose rules the asset must meet. One of:
{profiles}

Reason: one short sentence a reviewer reads beside your choice."""


def system_prompt(profiles: Sequence[Profile]) -> str:
    return SYSTEM.format(profiles="\n".join(f"- {p.name}: {p.description}" for p in profiles))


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


def parse_reply(text: str, profiles: Sequence[Profile]) -> Suggestion:
    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        raise ClassifierError(f"the reply is not JSON: {text[:80]!r}", billed=True) from None
    if not isinstance(data, dict) or set(data) != {"mode", "profile", "reason"}:
        raise ClassifierError(f"unexpected reply shape: {text[:80]!r}", billed=True)
    return checked(data["mode"], data["profile"], data["reason"], profiles, billed=True)


class HaikuClassifier:
    billed_as = "anthropic"

    def __init__(self, client: anthropic.Anthropic, model: str = "claude-haiku-5-5") -> None:
        self._client = client
        self.model = model
        self.version = f"{model}+prompt-{PROMPT_VERSION}"

    def classify(self, prompt: str, profiles: Sequence[Profile]) -> Suggestion:
        try:
            response = self._client.messages.create(
                model=self.model,
                max_tokens=MAX_TOKENS,
                system=system_prompt(profiles),
                # A short, closed choice: no thinking, the least effort
                thinking={"type": "disabled"},
                output_config={
                    "effort": "low",
                    "format": {"type": "json_schema", "schema": reply_schema(profiles)},
                },
                messages=[{"role": "user", "content": f"<prompt>\n{prompt}\n</prompt>"}],
                timeout=TIMEOUT_SECONDS,
            )
        except anthropic.APIStatusError as exc:
            raise ClassifierError(f"the API refused the call ({exc.status_code}): {exc.message}") from exc
        except anthropic.APIConnectionError as exc:  # includes timeouts
            raise ClassifierError(f"the API is unreachable: {exc}") from exc

        usage = _usage(self.model, response)
        try:
            if response.stop_reason != "end_turn":
                raise ClassifierError(f"the reply stopped early: {response.stop_reason}", billed=True)
            text = next((b.text for b in response.content if b.type == "text"), None)
            if text is None:
                raise ClassifierError("the reply has no text", billed=True)
            return dataclasses.replace(parse_reply(text, profiles), usage=usage)
        except ClassifierError as exc:
            exc.usage = usage  # charged even though unusable
            raise


def _usage(model: str, response: Any) -> Usage | None:
    """The tokens the reply reports, or None if it reports none (the call is then unpriced)."""
    try:
        return Usage(model, int(response.usage.input_tokens), int(response.usage.output_tokens))
    except (AttributeError, TypeError, ValueError):
        return None
