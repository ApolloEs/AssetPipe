"""Studies: the same prompts made with different generation settings, side by side.

A study file (studies/<name>.yaml) lists prompts, each with its profile, size
and a fixed seed, and variants, each a block of generation settings. Every
prompt is submitted once per variant through POST /assets, sharing its seed,
so the concepts match and only the setting differs (decision 0010).

A job belongs to a study through its idempotency key:

    study:<name>:<provider>:<row>:<variant>

so re-submitting a study is a no-op, a rehearsal on the fixture provider never
collides with the real run, and /studies/<name> finds its jobs without a table
or the file. Batches (LONGPLAN step 7) can absorb this later.

No database and no Flask: the command line and the web page both import it.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from assetpipe import generation

KEY_PREFIX = "study"
# Names and variants appear inside the key, between colons
NAME = re.compile(r"^[a-z0-9][a-z0-9-]{0,40}$")
VARIANT = re.compile(r"^[A-Za-z0-9_]{1,40}$")
PROVIDER = re.compile(r"^[a-z0-9_]{1,40}$")
MODES = ("single", "unspecified")


class StudyError(ValueError):
    """A study file is missing or malformed."""


@dataclass(frozen=True)
class Prompt:
    prompt: str
    profile: str
    size: float  # declared_size_meters
    seed: int


@dataclass(frozen=True)
class Study:
    name: str
    description: str
    provider: str
    mode: str
    variants: dict[str, dict[str, str]]  # in the file's order: the page's columns
    prompts: tuple[Prompt, ...]          # in the file's order: rows 1, 2, ...


@dataclass(frozen=True)
class StudyKey:
    name: str
    provider: str
    row: int
    variant: str


def job_key(name: str, provider: str, row: int, variant: str) -> str:
    return f"{KEY_PREFIX}:{name}:{provider}:{row}:{variant}"


def key_prefix(name: str, provider: str | None = None) -> str:
    """What every key of a study (on one provider, if given) starts with."""
    return f"{KEY_PREFIX}:{name}:" + (f"{provider}:" if provider else "")


def parse_key(key: str) -> StudyKey | None:
    """The study a job's idempotency key places it in, or None for any other job."""
    parts = key.split(":")
    if len(parts) != 5 or parts[0] != KEY_PREFIX:
        return None
    _, name, provider, row, variant = parts
    if not (NAME.match(name) and PROVIDER.match(provider) and row.isdigit() and VARIANT.match(variant)):
        return None
    return StudyKey(name, provider, int(row), variant)


def load_study(path: Path) -> Study:
    if not path.is_file():
        raise StudyError(f"no study file at {path}")
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    return parse_study(data)


def parse_study(data: Any) -> Study:
    """Validate a parsed study file. Collects every problem, then raises once.
    The variants' settings are checked against the provider they run on, in
    `submissions`, since a rehearsal swaps the provider."""
    if not isinstance(data, dict):
        raise StudyError("a study file must be a mapping")
    errors: list[str] = []

    name = data.get("name")
    if not isinstance(name, str) or not NAME.match(name):
        errors.append("name must be lower-case letters, digits and dashes, like 'resolution'")
    provider = data.get("provider")
    if not isinstance(provider, str) or not PROVIDER.match(provider):
        errors.append("provider must be a provider's name, like 'trellis2'")
    mode = data.get("mode", "single")
    if mode not in MODES:
        errors.append(f"mode must be one of {', '.join(MODES)}")

    variants = data.get("variants")
    if not isinstance(variants, dict) or not variants:
        errors.append("variants must map each variant's name to its generation settings")
        variants = {}
    for variant, settings in variants.items():
        if not isinstance(variant, str) or not VARIANT.match(variant):
            errors.append(f"variant {variant!r}: a name of letters, digits and underscores (quote numbers)")
        if not isinstance(settings, dict):
            errors.append(f"variant {variant!r}: settings must be a mapping")

    prompts = []
    raw_prompts = data.get("prompts")
    if not isinstance(raw_prompts, list) or not raw_prompts:
        errors.append("prompts must be a list")
        raw_prompts = []
    for row, item in enumerate(raw_prompts, start=1):
        if not isinstance(item, dict):
            errors.append(f"prompt {row}: must be a mapping")
            continue
        problems = []
        text_, profile, size, seed = item.get("prompt"), item.get("profile"), item.get("size"), item.get("seed")
        if not isinstance(text_, str) or not text_.strip():
            problems.append("prompt is required")
        if not isinstance(profile, str) or not profile:
            problems.append("profile is required")
        if isinstance(size, bool) or not isinstance(size, (int, float)) or size <= 0:
            problems.append("size must be a number of metres")
        # Fixed, so every variant of a row draws the same concepts
        if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
            problems.append("seed must be a whole number, 0 or more")
        if problems:
            errors.extend(f"prompt {row}: {p}" for p in problems)
        else:
            prompts.append(Prompt(text_.strip(), profile, float(size), seed))

    if errors:
        raise StudyError("; ".join(errors))
    return Study(
        name=name, description=str(data.get("description") or ""), provider=provider, mode=mode,
        variants={variant: dict(settings) for variant, settings in variants.items()},
        prompts=tuple(prompts),
    )


def submissions(study: Study, provider: str | None = None) -> list[tuple[StudyKey, dict[str, Any]]]:
    """Every job of the study as a POST /assets body, row by row, each row's
    variants in the file's order. `provider` swaps the study's own (a rehearsal)."""
    provider = provider or study.provider
    errors = [
        f"variant {variant!r}: {e}"
        for variant, settings in study.variants.items()
        for e in generation.check(provider, settings)
    ]
    if errors:
        raise StudyError("; ".join(errors))
    jobs = []
    for row, prompt in enumerate(study.prompts, start=1):
        for variant, settings in study.variants.items():
            key = StudyKey(study.name, provider, row, variant)
            jobs.append((key, {
                "idempotency_key": job_key(study.name, provider, row, variant),
                "prompt": prompt.prompt,
                "mode": study.mode,
                "profile": prompt.profile,
                "declared_size_meters": prompt.size,
                "provider": provider,
                "seed": prompt.seed,
                "generation": settings or None,
            }))
    return jobs
