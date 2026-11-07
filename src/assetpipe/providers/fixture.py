"""LocalFixtureProvider: pre-made assets served from disk

No GPU, no network, no cost. it runs in CI and offline, and teh whole pipeline is developed against it

Layout relative to the fixtures dir:
    source/<name>.glb       the clean CC0 original (plus source/Textures/)
    images/<name>.png       its preview served as a "concept image"
    generated/<name>.glb    the same mesh with defects applied by dirty.py. This is what generate_mesh
                            hands out, repairing it is the normalize stage's job
"""

from __future__ import annotations

import hashlib
import json
import random
import re
import shutil
import time
from dataclasses import dataclass
from pathlib import Path

from assetpipe.contract.profile import AXES as UP_AXES
from assetpipe.providers.base import (
    ConceptImage,
    HealthStatus,
    MeshParams,
    ProviderCapabilities,
    ProviderError,
    RawMesh,
)


@dataclass(frozen=True)
class FixtureAsset:
    name: str
    image: Path
    image_digest: str   # identifies the image by content, whatever it is renamed to
    raw_mesh: Path      # in generated/; missing until dirty.py has run

def _digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()

class LocalFixtureProvider:
    name = "fixture"

    def __init__(
        self,
        fixtures_dir: Path,
        *,
        latency: float = 0.0,
        failure_rate: float = 0.0,
        rng: random.Random | None = None,
    ) -> None:
        if latency < 0:
            raise ValueError("latency must not be negative")
        if not 0.0 <= failure_rate <= 1.0:
            raise ValueError("failure_rate must be between 0 and 1")

        self._latency = latency
        self._failure_rate = failure_rate
        self._rng = rng or random.Random()
        self._assets = self._load_catalogue(fixtures_dir)
        self.model_version = self._fingerprint(fixtures_dir)

    @property
    def asset_names(self) -> list[str]:
        """What this provider can serve. The new-job form shows it as a hint:
        a prompt naming one of these words gets that asset first."""
        return [asset.name for asset in self._assets]

    # Provider Interface --------------------------------------------------------------------------------
    
    def generate_concepts(
        self, prompt: str, n: int, seed: int, out_dir: Path
    ) -> list[ConceptImage]:
        # Assets first: with none, max_concepts is 0 and the real problem is the data.
        if not self._assets:
            raise ProviderError("no fixture assets found")
        if n < 1:
            raise ValueError("n must be at least 1")
        self._simulate("concept generation")

        order = self._candidate_order(prompt, seed)
        out_dir.mkdir(parents=True, exist_ok=True)
        concepts = []
        for i in range(n):
            asset = order[i % len(order)]
            target = out_dir / f"concept-{i}.png"
            shutil.copyfile(asset.image, target)
            concepts.append(ConceptImage(path=target, seed=seed+i))
        return concepts

    def edit_concepts(
        self, image: Path, instruction: str, prompt: str, n: int, seed: int, out_dir: Path
    ) -> list[ConceptImage]:
        """No image model here: the reference comes back unchanged, n times. It is
        still a fixture image, so the rest of the flow (a mesh from it) works offline."""
        self._simulate("concept edit")
        return self._copies(image, [f"edit-{i}" for i in range(n)], seed, out_dir)

    def generate_views(
        self, image: Path, prompt: str, views: list[str], seed: int, out_dir: Path
    ) -> list[ConceptImage]:
        """The reference unchanged, once per view, tagged with it (see edit_concepts)."""
        self._simulate("view generation")
        return [
            ConceptImage(path=c.path, seed=c.seed, view=view)
            for c, view in zip(self._copies(image, [f"view-{v}" for v in views], seed, out_dir), views, strict=True)
        ]

    def _copies(self, image: Path, names: list[str], seed: int, out_dir: Path) -> list[ConceptImage]:
        self._asset_for_image(image)  # the reference must be readable, as for a real provider
        out_dir.mkdir(parents=True, exist_ok=True)
        copies = []
        for i, name in enumerate(names):
            target = out_dir / f"{name}.png"
            shutil.copyfile(image, target)
            copies.append(ConceptImage(path=target, seed=seed + i))
        return copies

    def generate_mesh(
            self, image: Path, params: MeshParams, out_dir: Path
    ) -> RawMesh:
        # Params is ignored, a fixture mesh is the same whatever the seed or budget.
        # The settings are still reported as used, so the flow that records
        # them can be rehearsed offline.
        self._simulate("mesh generation")
        asset = self._asset_for_image(image)
        if not asset.raw_mesh.exists():
            raise ProviderError(
                f"{asset.raw_mesh.name} has not been generated: run `python fixtures/dirty.py`"
            )

        out_dir.mkdir(parents=True, exist_ok=True)
        target = out_dir / "raw.glb"
        shutil.copyfile(asset.raw_mesh, target)
        settings = {"pipeline_type": params.pipeline_type} if params.pipeline_type else {}
        return RawMesh(path=target, up_axis=self._known_up_axis(asset), settings=settings)

    def capabilities(self) -> ProviderCapabilities:
        return ProviderCapabilities(
            text_conditioning=True,     # by keyword match, but text does steer the result
            pbr_output=False,
            poly_target=False,
            multi_view_input=False,
            # One distinct image per asset; more would show duplicates at the gate.
            max_concepts=len(self._assets),
            # Every fixture is CC0 (fixtures/source/LICENCES.md), so its output is too.
            output_licence="CC0-1.0",
            image_editing=True,  # it hands the reference back: enough to exercise the gates offline
        )

    def health(self) -> HealthStatus:
        if not self._assets:
            return HealthStatus(False, "no fixture assets: need source/<name>.glb + images/<name>.png")
        missing = [a.name for a in self._assets if not a.raw_mesh.exists()]
        if missing:
            return HealthStatus(
                False, f"not generated  yet: {', '.join(missing)} (run fixtures/dirty.py)"
            )
        return HealthStatus(True, f"{len(self._assets)} assets")

    # Intervals -------------------------------------------------------------------------------------------

    @staticmethod
    def _load_catalogue(root: Path) -> list[FixtureAsset]:
        assets = []
        for mesh in sorted ((root / "source").glob("*.glb")):   # sorted: same order everywhere
            image = root / "images" / f"{mesh.stem}.png"
            if image.exists():
                assets.append(
                    FixtureAsset(
                        name=mesh.stem,
                        image=image,
                        image_digest=_digest(image),
                        raw_mesh= root / "generated" / mesh.name
                    )
                )
        return assets

    @staticmethod
    def _fingerprint(root: Path) -> str:
        """A hash of every input that decides what this provider serves
        
        Inputs, non outputs: generated/ is fully determined by these files and dirty.py,
        so the version is the same before and after dirty.py runs
        """
        inputs = sorted(
            [
                *(root / "source").rglob("*.glb"),
                *(root / "source").rglob("*.png"),
                *(root / "images").glob("*.png"),
                *[p for p in [root / "dirty.py"] if p.exists()]
            ]
        )
        h = hashlib.sha256()
        for path in inputs:
            h.update(path.relative_to(root).as_posix().encode())
            h.update(path.read_bytes())
        return f"fixture-{h.hexdigest()[:8]}"

    def _candidate_order(self, prompt: str, seed: int) -> list[FixtureAsset]:
        """Assets named in the prompt first, then the rest shuffled by seed"""
        words = set(re.findall(r"[a-z]+", prompt.lower()))
        matched = [a for a in self._assets if words & set(a.name.split("-"))]
        rest = [a for a in self._assets if a not in matched]
        random.Random(seed).shuffle(rest)   # own Random, same seed same order
        return matched + rest

    @staticmethod
    def _known_up_axis(asset: FixtureAsset) -> str | None:
        """The up axis dirty.py recorded beside the mesh, if it did.

        A missing or unreadable sidecar means "unknown", which is safe: the
        asset gate then asks the reviewer instead.
        """
        sidecar = asset.raw_mesh.with_suffix(".json")
        try:
            up_axis = json.loads(sidecar.read_text(encoding="utf-8")).get("up_axis")
        except (OSError, ValueError, AttributeError):
            return None
        return up_axis if up_axis in UP_AXES else None

    def _asset_for_image(self, image: Path) -> FixtureAsset:
        """The fixture an image shows. Any other image, such as your own
        uploaded one (decision 0015), gets a fixture picked by its content: the
        same image always the same one, so an upload job runs offline too."""
        if not self._assets:
            raise ProviderError("no fixture assets to serve")
        digest = _digest(image)
        for asset in self._assets:
            if asset.image_digest == digest:
                return asset
        return self._assets[int(digest, 16) % len(self._assets)]

    def _simulate(self, operation: str) -> None:
        """Configurable latency and failure rate"""
        if self._latency:
            time.sleep(self._latency)
        if self._rng.random() < self._failure_rate:
            raise ProviderError(f"simulated {operation} failure")