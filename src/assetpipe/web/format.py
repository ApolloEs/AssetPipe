"""Template filters: how numbers, names and clause details read on the pages.

Plain functions, registered on the app in create_app, so they can be tested
without a database or a request.
"""

from __future__ import annotations

import json
import re
import unicodedata
from collections.abc import Mapping
from typing import Any

# Stored with every result for the record, but noise in a reason shown to a person.
_DETAIL_HIDDEN = ("title", "profile_fingerprint")
_DETAIL_MAX = 120

# Status words grouped by what they mean for the reader. Anything else is neutral.
_TONES = {
    "good": {"DONE", "CATALOGED", "succeeded", "alive", "passed", "ready"},
    "attention": {"CONCEPT_REVIEW", "PLAN_REVIEW", "KIT_REVIEW", "ASSET_REVIEW", "QUARANTINED", "presumed dead",
                  "warning",
                  "renting", "booting", "releasing"},
    "bad": {"FAILED", "KILLED", "REJECTED", "dead", "failed", "cancelled"},
}


def filesize(n: int | None) -> str:
    """Bytes in the unit a person reads at a glance: 317 KB, 4.4 MB."""
    if n is None:
        return "–"
    if n < 1000:
        return f"{n} B"
    for unit in ("KB", "MB", "GB"):
        n /= 1000
        if n < 1000 or unit == "GB":
            return f"{n:.0f} {unit}" if n >= 100 else f"{n:.1f} {unit}"
    raise AssertionError("unreachable")


def slug(value: str, max_length: int = 60) -> str:
    """A file name from a prompt: "A rusty cannon!" -> "a-rusty-cannon"."""
    ascii_only = unicodedata.normalize("NFKD", value).encode("ascii", "ignore").decode()
    words = re.sub(r"[^a-z0-9]+", "-", ascii_only.lower()).strip("-")
    return words[:max_length].rstrip("-") or "asset"


def tone(status: str | None) -> str:
    """The badge colour for a status: good, attention, bad or neutral."""
    for name, members in _TONES.items():
        if status in members:
            return name
    return "neutral"


def clause_detail(detail: Mapping[str, Any] | None) -> list[tuple[str, str]]:
    """A clause's measurements as (label, value) pairs, each short enough to scan.

    relaxed_by_profile is kept: it is why a hard clause shows as a warning.
    """
    items = []
    for key, value in (detail or {}).items():
        if key in _DETAIL_HIDDEN:
            continue
        if isinstance(value, (dict, list)):
            text = json.dumps(value, separators=(", ", ": "))
        else:
            text = str(value)
        if len(text) > _DETAIL_MAX:
            text = text[: _DETAIL_MAX - 1] + "…"
        items.append((key.replace("_", " "), text))
    return items


def thousands(n: int | float | None) -> str:
    if n is None:
        return "–"
    return f"{n:,.0f}" if float(n).is_integer() else f"{n:,.1f}"


def usd(amount: float | None) -> str:
    """Dollars as a cost reads: $1.24, $0.07, and a tenth of a cent where cents round to nothing."""
    if amount is None:
        return "–"
    sign = "-" if amount < 0 else ""
    amount = abs(amount)
    if 0 < amount < 0.01:
        return f"{sign}${amount:.4f}".rstrip("0")
    return f"{sign}${amount:,.2f}"


# Where a mesh's generation settings came from (generation.resolve)
_SOURCES = {
    "gate": "asked at the asset gate",
    "job": "the job's setting",
    "profile": "the profile's setting",
    "default": "the default",
}


def made_with(record: Mapping[str, Any] | None) -> str:
    """A mesh's settings and measurements as one line:
    "1024_cascade (the job's setting) · 3.2M faces sampled · 14.1 GB VRAM"."""
    if not record:
        return "not recorded"
    setting = record.get("pipeline_type") or "the provider's default"
    source = _SOURCES.get(record.get("source"))
    parts = [f"{setting} ({source})" if source and record.get("pipeline_type") else setting]
    faces = record.get("sampled_faces")
    if faces:
        parts.append(f"{faces / 1e6:.1f}M faces sampled" if faces >= 1e6 else f"{faces:,} faces sampled")
    if record.get("peak_vram_gb"):
        parts.append(f"{record['peak_vram_gb']:.1f} GB VRAM")
    return " · ".join(parts)


FILTERS = {
    "made_with": made_with,
    "filesize": filesize,
    "usd": usd,
    "slug": slug,
    "tone": tone,
    "clause_detail": clause_detail,
    "thousands": thousands,
}
