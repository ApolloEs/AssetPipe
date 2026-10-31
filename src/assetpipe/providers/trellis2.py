"""Real generation on a rented GPU: FLUX.2 [klein] for concepts, TRELLIS.2 for meshes.

Both models run behind gpu/server.py on the GPU host, which listens only on
its own loopback; the worker reaches it through an SSH tunnel (the
gpu-tunnel compose service). This provider is a plain HTTP client of that
server: it sends the request, writes what comes back into the attempt's
workdir, and maps failures onto the provider errors the queue understands.

    GET  /health    the models' exact revisions, free VRAM
    POST /concepts  {prompt, n, seed}          -> {images: [{seed, png}], seconds, versions}
    POST /edit      {image, instruction, prompt, n, seed}   -> the same
    POST /views     {image, prompt, views, seed}             -> the same, each image with its view
    POST /mesh      {image, seed, target_triangles, pipeline_type}
                                               -> GLB bytes; X-GPU-Seconds, X-Versions,
                                                  X-Mesh-Stats headers

The server runs one request at a time, so a request may wait for another job's;
the timeouts allow for that.

Licence: while the GPU stack contains a component licensed for non-commercial
use only (nvdiffrast, in images from before decision 0006), the server says so
and the output is labelled LicenseRef-Evaluation-Only, whatever
GENERATED_OUTPUT_LICENCE says (decision 0005). Not knowing counts as
non-commercial.
"""

from __future__ import annotations

import base64
import json
import socket
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

from assetpipe.providers.base import (
    ConceptImage,
    HealthStatus,
    MeshParams,
    ProviderCapabilities,
    ProviderError,
    ProviderUnavailable,
    RawMesh,
)

MAX_CONCEPTS = 4
CONCEPT_TIMEOUT_SECONDS = 300
MESH_TIMEOUT_SECONDS = 900  # a 1024 mesh takes ~4 min on a 3090, and may queue behind another
HEALTH_TIMEOUT_SECONDS = 10
# TRELLIS.2 writes glTF's convention: +Y up (measured in the spike, decision 0002)
UP_AXIS = "+Y"
EVALUATION_ONLY = "LicenseRef-Evaluation-Only"
# capabilities() asks the server at most this often while it does not know
LICENCE_RECHECK_SECONDS = 60
LICENCE_TIMEOUT_SECONDS = 3


class Trellis2Provider:
    name = "trellis2"

    def __init__(self, base_url: str, pipeline_type: str, output_licence: str) -> None:
        self.base_url = base_url.rstrip("/")
        # The resolution when neither the job nor its profile names one
        self.pipeline_type = pipeline_type
        self.output_licence = output_licence
        self._versions: dict[str, str] | None = None
        # The server's list of non-commercial components; None until it has said
        self._noncommercial: list | None = None
        self._licence_asked_at = float("-inf")

    # Provider interface --------------------------------------------------------------

    @property
    def model_version(self) -> str:
        """Every model's exact revision and the concept prompt template: what a
        job's provenance needs to be reproducible, with each mesh's settings
        (part_jobs.mesh_generation)."""
        if self._versions is None:
            self._versions = self._get("/health", HEALTH_TIMEOUT_SECONDS)["versions"]
        return version_string(self._versions)

    def generate_concepts(self, prompt: str, n: int, seed: int, out_dir: Path) -> list[ConceptImage]:
        if not 1 <= n <= MAX_CONCEPTS:
            raise ValueError(f"n must be 1 to {MAX_CONCEPTS}")
        reply = self._post_json("/concepts", {"prompt": prompt, "n": n, "seed": seed}, CONCEPT_TIMEOUT_SECONDS)
        return self._save_images(reply, n, out_dir, "concept")

    def edit_concepts(
        self, image: Path, instruction: str, prompt: str, n: int, seed: int, out_dir: Path
    ) -> list[ConceptImage]:
        if not 1 <= n <= MAX_CONCEPTS:
            raise ValueError(f"n must be 1 to {MAX_CONCEPTS}")
        body = {"image": _b64(image), "instruction": instruction, "prompt": prompt, "n": n, "seed": seed}
        return self._save_images(self._post_json("/edit", body, CONCEPT_TIMEOUT_SECONDS), n, out_dir, "edit")

    def generate_views(
        self, image: Path, prompt: str, views: list[str], seed: int, out_dir: Path
    ) -> list[ConceptImage]:
        body = {"image": _b64(image), "prompt": prompt, "views": list(views), "seed": seed}
        return self._save_images(self._post_json("/views", body, CONCEPT_TIMEOUT_SECONDS), len(views), out_dir, "view")

    def _save_images(self, reply: dict[str, Any], n: int, out_dir: Path, prefix: str) -> list[ConceptImage]:
        try:
            images = reply["images"]
            self._versions = reply["versions"]
            self._remember_licence(reply)
        except (KeyError, TypeError):
            raise ProviderError("the GPU server's image reply is missing images or versions") from None
        if len(images) != n:
            raise ProviderError(f"asked for {n} images, the GPU server returned {len(images)}")
        try:
            # One request drew them all: each image carries an equal share of its GPU time
            share = max(float(reply.get("seconds") or 0), 0.0) / max(n, 1)
        except (TypeError, ValueError):
            raise ProviderError("the GPU server's image reply has a malformed seconds") from None
        out_dir.mkdir(parents=True, exist_ok=True)
        saved = []
        for i, image in enumerate(images):
            view = image.get("view") if isinstance(image, dict) else None
            path = out_dir / f"{prefix}-{view or i}.png"
            try:
                path.write_bytes(base64.b64decode(image["png"], validate=True))
                saved.append(ConceptImage(path=path, seed=int(image["seed"]), view=view, gpu_seconds=share))
            except (KeyError, ValueError, TypeError):
                raise ProviderError(f"image {i} in the GPU server's reply is not a valid image") from None
        return saved

    def generate_mesh(self, image: Path, params: MeshParams, out_dir: Path) -> RawMesh:
        pipeline_type = params.pipeline_type or self.pipeline_type
        body = {
            "image": _b64(image),
            "seed": params.seed,
            "target_triangles": params.target_triangles,
            "pipeline_type": pipeline_type,
        }
        data, headers = self._request("POST", "/mesh", body, MESH_TIMEOUT_SECONDS)
        if data[:4] != b"glTF":
            raise ProviderError("the GPU server's mesh reply is not a GLB")
        try:
            gpu_seconds = float(headers.get("X-GPU-Seconds", "0"))
            if headers.get("X-Versions"):
                self._versions = json.loads(headers["X-Versions"])
            if headers.get("X-Noncommercial") is not None:
                self._noncommercial = json.loads(headers["X-Noncommercial"])
            # Servers from before decision 0010 send none: nothing measured
            stats = json.loads(headers.get("X-Mesh-Stats") or "{}")
        except ValueError:
            raise ProviderError("the GPU server's mesh reply has malformed headers") from None
        if not isinstance(stats, dict):
            raise ProviderError("the GPU server's mesh reply has malformed headers")
        out_dir.mkdir(parents=True, exist_ok=True)
        path = out_dir / "raw.glb"
        path.write_bytes(data)
        return RawMesh(
            path=path, gpu_seconds=gpu_seconds, up_axis=UP_AXIS,
            settings={"pipeline_type": pipeline_type}, stats=stats,
        )

    def capabilities(self) -> ProviderCapabilities:
        return ProviderCapabilities(
            text_conditioning=True,
            pbr_output=True,
            poly_target=True,  # TRELLIS.2's exporter decimates to MeshParams.target_triangles
            multi_view_input=False,
            max_concepts=MAX_CONCEPTS,
            output_licence=self._licence(),
            image_editing=True,  # FLUX.2 [klein] takes reference images (/edit, /views)
        )

    def _licence(self) -> str:
        """The configured licence only when the server has said its stack is
        free of non-commercial components; evaluation-only otherwise."""
        if self._noncommercial is None and time.monotonic() - self._licence_asked_at > LICENCE_RECHECK_SECONDS:
            self._licence_asked_at = time.monotonic()
            try:
                self._remember_licence(self._get("/health", LICENCE_TIMEOUT_SECONDS))
            except ProviderError:
                pass
        if self._noncommercial is None or self._noncommercial:
            return EVALUATION_ONLY
        return self.output_licence

    def _remember_licence(self, reply: dict[str, Any]) -> None:
        if isinstance(reply.get("noncommercial"), list):
            self._noncommercial = reply["noncommercial"]

    def health(self) -> HealthStatus:
        try:
            reply = self._get("/health", HEALTH_TIMEOUT_SECONDS)
        except ProviderError as exc:
            return HealthStatus(False, str(exc))
        if not reply.get("ready"):
            return HealthStatus(False, f"GPU server is up but not ready: {reply.get('detail', 'loading')}")
        self._versions = reply.get("versions") or self._versions
        self._remember_licence(reply)
        return HealthStatus(True, f"{reply.get('gpu', 'GPU')}, {reply.get('vram_free_gb', '?')} GB free")

    # HTTP --------------------------------------------------------------------------

    def _get(self, path: str, timeout: float) -> dict[str, Any]:
        data, _ = self._request("GET", path, None, timeout)
        return _json(data)

    def _post_json(self, path: str, body: dict[str, Any], timeout: float) -> dict[str, Any]:
        data, _ = self._request("POST", path, body, timeout)
        return _json(data)

    def _request(self, method: str, path: str, body: dict | None, timeout: float) -> tuple[bytes, Any]:
        request = urllib.request.Request(
            self.base_url + path,
            data=None if body is None else json.dumps(body).encode("utf-8"),
            method=method,
            headers={"Content-Type": "application/json"} if body is not None else {},
        )
        try:
            with urllib.request.urlopen(request, timeout=timeout) as response:
                return response.read(), response.headers
        except urllib.error.HTTPError as exc:
            message = _error_message(exc)
            if exc.code == 503:
                raise ProviderUnavailable(f"GPU server not ready: {message}") from None
            raise ProviderError(f"GPU server refused {method} {path} ({exc.code}): {message}") from None
        except (urllib.error.URLError, ConnectionError) as exc:
            # No tunnel, no instance, or the server not started yet: retry later
            raise ProviderUnavailable(f"GPU server unreachable at {self.base_url}: {exc}") from None
        except (TimeoutError, socket.timeout):
            raise ProviderUnavailable(f"GPU server did not answer {method} {path} within {timeout:.0f}s") from None


def version_string(versions: dict[str, str]) -> str:
    """One line for jobs.provider_model_version: each component and its revision.
    The resolution is a per-mesh setting, recorded on the part instead."""
    parts = [f"{name}@{versions[name]}" for name in sorted(versions) if name != "template"]
    template = versions.get("template", "?")
    return "trellis2 " + " ".join(parts) + f" concept-template@{template}"


def _b64(path: Path) -> str:
    return base64.b64encode(path.read_bytes()).decode("ascii")


def _json(data: bytes) -> dict[str, Any]:
    try:
        reply = json.loads(data)
    except ValueError:
        raise ProviderError(f"the GPU server's reply is not JSON: {data[:80]!r}") from None
    if not isinstance(reply, dict):
        raise ProviderError("the GPU server's reply is not a JSON object")
    return reply


def _error_message(exc: urllib.error.HTTPError) -> str:
    try:
        return str(json.loads(exc.read()).get("error", exc.reason))
    except (ValueError, AttributeError):
        return str(exc.reason)
