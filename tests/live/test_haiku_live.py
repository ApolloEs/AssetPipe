"""One real call to Claude: the request the Haiku classifier sends is accepted
and its reply parses. Costs money, so it runs only when asked for twice over:

    $env:ANTHROPIC_LIVE = "1"; uv run --env-file .env pytest tests/live -m anthropic

It also needs ANTHROPIC_API_KEY. A key in .env alone never triggers it.
"""

from __future__ import annotations

import os

import pytest

from assetpipe.classifier import build_classifier
from assetpipe.config import PROJECT_ROOT, load_settings
from assetpipe.contract.profile import list_profiles

pytestmark = [
    pytest.mark.anthropic,
    pytest.mark.skipif(
        not (os.environ.get("ANTHROPIC_API_KEY") and os.environ.get("ANTHROPIC_LIVE") == "1"),
        reason="a paid call: set ANTHROPIC_API_KEY and ANTHROPIC_LIVE=1",
    ),
]


def test_a_pine_tree_is_classified_by_haiku() -> None:
    settings = load_settings({**os.environ, "DATABASE_URL": "postgresql+psycopg://unused/x"})
    classifier = build_classifier(settings)
    assert classifier.version == f"{settings.classifier_model}+prompt-1"

    suggestion = classifier.classify(
        "a pine tree in a planter", list_profiles(PROJECT_ROOT / "profiles")
    )
    assert suggestion.mode == "single"
    assert suggestion.profile == "foliage"
    assert suggestion.reason
