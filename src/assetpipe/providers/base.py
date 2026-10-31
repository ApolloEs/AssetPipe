"""The provider interface: prompt -> concept images -> raw mesh

Every generation backend implements Provider. No stage after mesh generation
may depend on which provider produced an asset. Adding a provider must never
require changing a downstream stage

Providers own generation only, never normalisation or conventions
They write every file into the `out_dir` they are given, which is always the 
calling stage's per-attempt workdir, so no provider can escape the delete-on-abort rule
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol


class ProviderError(Exception):
    """Generation failed. The worker records it and the task is retried"""

class ProviderUnavailable(ProviderError):
    """The backend is unreachable or not running, eg no GPU worker is up"""

@dataclass(frozen=True)
class ConceptImage:
    path: Path
    seed: int # this candidates own seed, so a chosen image can be reproduced
    view: str | None = None  # for generate_views: which side it shows (back, side, top)
    # This image's share of the GPU time its request took: recorded as a cost event
    gpu_seconds: float = 0.0

@dataclass(frozen=True)
class MeshParams:
    seed: int
    # A hint only, the normalise stage enforces the real budget either way
    target_triangles: int | None = None
    # The generator's resolution setting for this mesh (e.g. TRELLIS.2's
    # "1024_cascade" for thin parts); None: the provider's default
    pipeline_type: str | None = None

@dataclass(frozen=True)
class RawMesh:
    path: Path # a GLB file inside out_dir
    gpu_seconds: float = 0.0 # Recorded as a cost event
    # Where "up" points in this file, as a glTF axis ("+Z"), when the provider
    # knows its own output convention. None: the reviewer chooses at the asset gate.
    up_axis: str | None = None
    # The generation settings the mesh was actually made with, its own
    # defaults filled in ({"pipeline_type": "512"}), and whatever the generator
    # measured while making it (TRELLIS.2: sampled_faces, peak_vram_gb, ...).
    # Both are recorded on the part (part_jobs.mesh_generation).
    settings: dict[str, Any] = field(default_factory=dict)
    stats: dict[str, Any] = field(default_factory=dict)

@dataclass(frozen=True)
class ProviderCapabilities:
    text_conditioning: bool
    pbr_output: bool
    poly_target: bool
    multi_view_input: bool
    max_concepts: int
    # SPDX identifier of the licence the output can ship under ("CC0-1.0").
    # None means unknown, and an unknown licence fails provenance (F1).
    output_licence: str | None = None
    # Redraws a concept from a reference image (edit_concepts, generate_views):
    # the concept gate offers Edit and Other views only when it does
    image_editing: bool = False

@dataclass(frozen=True)
class HealthStatus:
    ok: bool
    detail: str = ""

class Provider(Protocol):
    """What every generation backend must provide. Structural: no inheritance"""
    name: str           # Stored in jobs.provider
    model_version: str  # Stored in jobs.provider_model_version (provenance, group F)

    def generate_concepts(
        self, prompt: str, n: int, seed: int, out_dir: Path
    ) -> list[ConceptImage]: ...

    def edit_concepts(
        self, image: Path, instruction: str, prompt: str, n: int, seed: int, out_dir: Path
    ) -> list[ConceptImage]:
        """n redraws of `image`, changed as `instruction` says; `prompt` describes the object."""
        ...

    def generate_views(
        self, image: Path, prompt: str, views: list[str], seed: int, out_dir: Path
    ) -> list[ConceptImage]:
        """`image`'s object from each named side, one image per view, each tagged with it."""
        ...

    def generate_mesh(self, image: Path, params: MeshParams, out_dir: Path) -> RawMesh: ...

    def capabilities(self) -> ProviderCapabilities: ...

    def health(self) -> HealthStatus: ...