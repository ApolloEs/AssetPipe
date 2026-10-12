"""Generation providers. build_providers is the one place the set is assembled."""

from __future__ import annotations

from assetpipe.config import Settings
from assetpipe.providers.base import Provider
from assetpipe.providers.fixture import LocalFixtureProvider


def build_providers(settings: Settings) -> dict[str, Provider]:
    """Every provider this deployment offers, keyed by the name jobs.provider stores."""
    fixture = LocalFixtureProvider(settings.fixtures_dir)
    return {fixture.name: fixture}
