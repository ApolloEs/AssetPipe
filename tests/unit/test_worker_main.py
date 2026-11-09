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
        "concept", "classify", "views", "mesh", "preview", "judge", "kit_plan", "normalize", "validate", "optimize",
        "catalog", "kit_assemble",
    }
    assert all(callable(stage) for stage in stages.values())


class FakeProvider:
    def __init__(self, ok: bool) -> None:
        self.ok, self.asked = ok, 0

    def health(self):
        from assetpipe.providers.base import HealthStatus

        self.asked += 1
        return HealthStatus(self.ok, "fake")


def test_the_gpu_role_runs_only_provider_stages_for_gpu_providers(tmp_path) -> None:
    from assetpipe.worker.__main__ import route_for

    stages = {"concept": 1, "classify": 2, "mesh": 3, "normalize": 4}
    gpu_stages, route = route_for("gpu", stages, {"trellis2": FakeProvider(True)})
    assert set(gpu_stages) == {"concept", "mesh"}
    assert route.providers == ("trellis2",) and route.exclude_providers is None
    general_stages, route = route_for("general", stages, {})
    assert general_stages == stages and route.exclude_providers == ("trellis2",)


def test_the_gpu_worker_asks_the_gpu_at_most_every_ten_seconds() -> None:
    from assetpipe.worker.__main__ import HealthGate

    now = [0.0]
    provider = FakeProvider(False)
    gate = HealthGate([provider], every=10, clock=lambda: now[0])
    assert gate() is False and gate() is False and provider.asked == 1
    provider.ok = True
    now[0] = 9.9
    assert gate() is False
    now[0] = 10.0
    assert gate() is True and provider.asked == 2
