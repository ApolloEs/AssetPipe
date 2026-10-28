"""The classifier interface: prompt -> a suggested mode and profile

Text only, so it runs before any GPU spend. It suggests, never applies: the
concept gate shows the suggestion and a human confirms both choices. A
classifier that fails leaves the gate with no pre-selected option, it never
holds the pipeline up.

Biased toward single: a single can be promoted to a kit later, while a wrong
kit wastes a generation for every part.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol

from assetpipe.contract.profile import Profile

MODES = ("single", "kit")
# Shown to the reviewer beside the suggestion: one short sentence
MAX_REASON = 300


@dataclass(frozen=True)
class Usage:
    """What a paid call used, as the API reported it: priced from prices.yaml."""
    model: str
    input_tokens: int
    output_tokens: int


class ClassifierError(Exception):
    """No usable suggestion. The job records classifier_status = 'failed'.

    billed: the call reached a paid API and was charged, even though its
    answer could not be used. usage: what it used, when the reply said.
    """

    def __init__(self, message: str, *, billed: bool = False, usage: Usage | None = None) -> None:
        super().__init__(message)
        self.billed = billed
        self.usage = usage


@dataclass(frozen=True)
class Suggestion:
    mode: str
    profile: str
    reason: str
    usage: Usage | None = None  # None: a free classifier


class Classifier(Protocol):
    # Stored with every suggestion. Agreement with the gate is counted per
    # version, so a changed classifier never mixes with the old one's record.
    version: str
    # The cost_events provider for a paid call. None: classifying is free.
    billed_as: str | None

    def classify(self, prompt: str, profiles: Sequence[Profile]) -> Suggestion: ...


def checked(
    mode: object, profile: object, reason: object, profiles: Sequence[Profile], *,
    billed: bool = False,
) -> Suggestion:
    """A Suggestion, or ClassifierError if any part is not a known value."""
    if mode not in MODES:
        raise ClassifierError(f"unknown mode {mode!r}", billed=billed)
    if profile not in {p.name for p in profiles}:
        raise ClassifierError(f"unknown profile {profile!r}", billed=billed)
    if not isinstance(reason, str) or not reason.strip():
        raise ClassifierError("the suggestion has no reason", billed=billed)
    reason = " ".join(reason.split())
    if len(reason) > MAX_REASON:
        reason = reason[: MAX_REASON - 1].rstrip() + "…"
    return Suggestion(mode=mode, profile=profile, reason=reason)
