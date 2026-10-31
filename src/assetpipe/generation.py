"""Generation settings: how a provider is asked to make a mesh (decision 0010).

A mesh's settings come from the most specific place that names any:

    1. gate      an asset-gate Regenerate that chose a resolution (decision 0008)
    2. job       the request's `generation` (POST /assets), for experiments
    3. profile   the confirmed profile's `generation: {<provider>: {...}}`
    4. default   none of these: the provider's own (TRELLIS_PIPELINE_TYPE)

A level's block replaces the less specific ones whole. What a mesh actually
ran with is recorded on its part (part_jobs.mesh_generation).

Each provider names the settings it takes and their allowed values here, so
the API, the profile loader and the asset gate check against one table. No
dependencies: the contract's profile loader imports it.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

# TRELLIS.2's pipeline settings; 1536 needs more than a 24 GB card
TRELLIS_PIPELINE_TYPES = ("512", "1024", "1024_cascade")

SETTINGS: dict[str, dict[str, tuple[str, ...]]] = {
    "trellis2": {"pipeline_type": TRELLIS_PIPELINE_TYPES},
    # The fixture stands in for trellis2 in tests and rehearsals: it records
    # the setting and ignores it.
    "fixture": {"pipeline_type": TRELLIS_PIPELINE_TYPES},
}

SOURCES = ("gate", "job", "profile", "default")


def check(provider: str, values: Any) -> list[str]:
    """Problems with a block of settings for one provider; empty means valid."""
    allowed = SETTINGS.get(provider)
    if allowed is None:
        return [f"provider {provider!r} takes no generation settings"]
    if not isinstance(values, dict):
        return ["generation must be an object of settings"]
    errors = []
    for key, value in values.items():
        if key not in allowed:
            errors.append(f"unknown generation setting {key!r} for {provider}")
        # A YAML 512 is a number: the message shows the quotes it needs
        elif value not in allowed[key]:
            errors.append(f"generation {key} must be one of {', '.join(map(repr, allowed[key]))}")
    return errors


def resolve(
    *,
    gate: Mapping[str, str] | None,
    job: Mapping[str, str] | None,
    profile: Mapping[str, str] | None,
) -> tuple[dict[str, str], str]:
    """The settings a mesh is asked for, and which level they came from.
    Empty settings with "default": the provider uses its own."""
    for source, values in (("gate", gate), ("job", job), ("profile", profile)):
        if values:
            return dict(values), source
    return {}, "default"
