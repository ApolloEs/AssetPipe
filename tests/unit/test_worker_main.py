"""The worker entry point's pieces that need no database."""

from __future__ import annotations

import threading

import pytest

from assetpipe.classifier.keywords import KeywordClassifier
from assetpipe.providers.fixture import LocalFixtureProvider
from assetpipe.stages import build_stages
from assetpipe.worker.__main__ import make_stop_handler


def test_first_stop_signal_is_graceful_and_the_second_is_immediate() -> None:
    stop = threading.Event()
    handler = make_stop_handler(stop)

    handler(15, None)  # SIGTERM: finish the current task
    assert stop.is_set()

    with pytest.raises(KeyboardInterrupt):  # again: stop now
        handler(15, None)


def test_build_stages_offers_exactly_the_stages_that_exist(tmp_path) -> None:
    stages = build_stages({"fixture": LocalFixtureProvider(tmp_path)}, KeywordClassifier())
    assert set(stages) == {
        "concept", "classify", "mesh", "normalize", "validate", "optimize", "catalog",
    }
    assert all(callable(stage) for stage in stages.values())
