"""Pipeline stages. Each module builds one Stage: (StageContext) -> Outcome."""

from __future__ import annotations

from collections.abc import Mapping

from assetpipe.providers.base import Provider


def provider_for(providers: Mapping[str, Provider], name: str) -> Provider:
    """The provider a job names. Unknown names fail the attempt with a clear message."""
    provider = providers.get(name)
    if provider is None:
        raise LookupError(f"no provider named {name!r}")
    return provider
