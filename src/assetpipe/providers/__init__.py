"""Generation providers. build_providers is the one place the set is assembled."""

from __future__ import annotations

from assetpipe.config import Settings
from assetpipe.providers.base import Provider
from assetpipe.providers.fixture import LocalFixtureProvider
from assetpipe.providers.trellis2 import Trellis2Provider

# Providers whose concept and mesh tasks need the rented GPU: only the GPU
# worker claims them, and only the gpu-manager's demand counts them.
GPU_PROVIDERS = ("trellis2",)


def build_providers(settings: Settings) -> dict[str, Provider]:
    """Every provider this deployment offers, keyed by the name jobs.provider stores.

    The real generator exists only when a GPU server is configured (GPU_URL):
    without one, a job could choose it and then wait on retries forever.
    """
    fixture = LocalFixtureProvider(settings.fixtures_dir)
    providers: dict[str, Provider] = {fixture.name: fixture}
    if settings.gpu_url:
        gpu = Trellis2Provider(
            settings.gpu_url, settings.trellis_pipeline_type, settings.generated_output_licence
        )
        providers[gpu.name] = gpu
    return providers
