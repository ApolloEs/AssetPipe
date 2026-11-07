"""One real call to Claude: the request the classifier role sends is accepted
and its reply parses. Costs money, so it runs only when asked for twice over:

    $env:ANTHROPIC_LIVE = "1"; uv run --env-file .env pytest tests/live -m anthropic -s

It also needs ANTHROPIC_API_KEY. A key in .env alone never triggers it.
With -s it prints the call's token usage and what it cost at list price.
"""

from __future__ import annotations

import os
from typing import Any

import pytest

from assetpipe.classifier import build_classifier
from assetpipe.config import PROJECT_ROOT, load_settings
from assetpipe.contract.profile import list_profiles
from assetpipe.costs.prices import api_call_cost
from assetpipe.llm.config import load_models

pytestmark = [
    pytest.mark.anthropic,
    pytest.mark.skipif(
        not (os.environ.get("ANTHROPIC_API_KEY") and os.environ.get("ANTHROPIC_LIVE") == "1"),
        reason="a paid call: set ANTHROPIC_API_KEY and ANTHROPIC_LIVE=1",
    ),
]


def test_a_pine_tree_is_classified() -> None:
    settings = load_settings({**os.environ, "DATABASE_URL": "postgresql+psycopg://unused/x"})
    classifier = build_classifier(settings)
    assert classifier.version == load_models().version("classifier")

    # Keep the response, to report what the one call used
    responses: list[Any] = []
    client = classifier._backend._client
    create = client.messages.create

    def recording_create(**kwargs: Any) -> Any:
        responses.append(create(**kwargs))
        return responses[-1]

    client.messages.create = recording_create  # type: ignore[method-assign]

    suggestion = classifier.classify(
        "a pine tree in a planter", list_profiles(PROJECT_ROOT / "profiles")
    )
    assert suggestion.mode == "single"
    assert suggestion.profile == "foliage"
    assert suggestion.reason

    (response,) = responses
    usage = response.usage
    cost, _ = api_call_cost(response.model, usage.input_tokens, usage.output_tokens)
    cost = cost or 0.0
    print(
        f"\n{response.model}: {usage.input_tokens} input + {usage.output_tokens} output tokens"
        f" = ${cost:.6f} at list price\nsuggestion: {suggestion}"
    )
