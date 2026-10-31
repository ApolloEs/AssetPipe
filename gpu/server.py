"""The GPU host's inference server: FLUX.2 [klein] concepts and TRELLIS.2 meshes.

Runs on the rented machine, started by gpu/setup.sh once everything is installed:

    python server.py --trellis /root/TRELLIS.2 [--host 127.0.0.1] [--port 8100]

It listens on the instance's own loopback only. The pipeline's worker reaches
it through an SSH tunnel, so nothing is exposed and the SSH key is the only
credential. Standard library HTTP, no framework.

    GET  /health    {ready, busy, gpu, vram_free_gb, versions, noncommercial, detail}
    POST /concepts  {prompt, n, seed} -> {images: [{seed, png (base64)}], seconds, versions}
    POST /edit      {image, instruction, prompt, n, seed} -> the same, redrawn from the image
    POST /views     {image, prompt, views, seed} -> one image per view (back, side, top), each with its view
    POST /mesh      {image (base64 PNG), seed, target_triangles, pipeline_type}
                    -> GLB bytes, with X-GPU-Seconds, X-Versions and X-Mesh-Stats headers
                       (X-Mesh-Stats: {sampled_faces, sample_seconds, export_seconds, peak_vram_gb})

One request runs at a time (a lock), whichever model it needs. FLUX.2 runs
with model CPU offload, so between requests it holds no GPU memory, and
TRELLIS.2 keeps the card to itself while it works. Both fit a 24 GB card
only because they never run together.

The request checks and the concept prompt template are plain functions
(tests/unit/test_gpu_server.py); torch and the models load only in main().
"""

from __future__ import annotations

import argparse
import base64
import importlib.metadata
import io
import json
import os
import subprocess
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

FLUX_MODEL = "black-forest-labs/FLUX.2-klein-4B"
TRELLIS_MODEL = "microsoft/TRELLIS.2-4B"
DINOV3_MODEL = "facebook/dinov3-vitl16-pretrain-lvd1689m"
MIT_REMBG = "ZhengPeng7/BiRefNet"  # not the gated, non-commercial RMBG-2.0 (F2)
MIT_CONFIG = "pipeline_mit_rembg.json"

PIPELINE_TYPES = ("512", "1024", "1024_cascade")
MAX_CONCEPTS = 4
MAX_PROMPT = 2000
MAX_IMAGE_BYTES = 20 * 2**20
CONCEPT_SIZE = 1024
CONCEPT_STEPS = 4  # FLUX.2 [klein] is distilled for 4 steps, guidance 1.0
# Simplified before export: on a 24 GB card CuMesh ran out of memory at the
# README's 16.7M faces (spike, decision 0002)
PRE_EXPORT_FACES = 2_000_000
DEFAULT_TARGET_TRIANGLES = 200_000
TEXTURE_SIZE = 2048

# The concept prompt, wrapped so the image suits image-to-3D: one whole object,
# nothing cropped, a plain background TRELLIS.2's background remover can cut.
# TRELLIS.2 builds the mesh from this one image and guesses what it hides, so
# every part should show: a leg behind the body comes out missing (version 2).
# Any edit bumps the version: it is part of every job's provenance.
TEMPLATE_VERSION = "2"
CONCEPT_TEMPLATE = (
    "{prompt}. A single object, the whole object in view and centred, "
    "three-quarter view from slightly above, every part clearly visible and none hidden "
    "behind another, plain light grey background, soft even studio light, no text"
)
# A concept redrawn from a reference image (the gate's Edit): the instruction
# first, the object's description after it, the same staging as a concept
EDIT_TEMPLATE = (
    "{instruction}. Keep everything else about the object the same: {prompt}. "
    "The whole object in view and centred, every part clearly visible, "
    "plain light grey background, soft even studio light, no text"
)
# The same object from another side (the gate's Other views)
VIEW_TEMPLATE = (
    "The same object seen {view}: the same shape, parts, materials and proportions. {prompt}. "
    "The whole object in view and centred, plain light grey background, soft even studio light, no text"
)
VIEWS = {"back": "from behind", "side": "from the side", "top": "from above, looking down"}
MAX_INSTRUCTION = 500


# Installed components whose licence forbids commercial use. While any is
# present, the provider labels its output evaluation-only (decision 0005).
# nvdiffrast did the UV rasterization in o_voxel's GLB export, and nvdiffrec
# (renderutils) came with it for TRELLIS.2's renderers. The image has neither
# since gpu/uvraster.py took that over (decision 0006); this stays as the guard.
NONCOMMERCIAL = {
    "nvdiffrast": "NVIDIA Source Code License: non-commercial, research or evaluation only",
    "nvdiffrec": "NVIDIA Source Code License: non-commercial, research or evaluation only",
    "renderutils": "NVIDIA Source Code License: non-commercial, research or evaluation only",
}


def noncommercial_components(distributions=None) -> list[dict[str, str]]:
    """Every installed package matching NONCOMMERCIAL, with its version and licence."""
    found = []
    for dist in importlib.metadata.distributions() if distributions is None else distributions:
        name = (dist.metadata["Name"] or "").lower()
        for marker, licence in NONCOMMERCIAL.items():
            if marker in name:
                found.append({"name": name, "version": dist.version, "licence": licence})
                break
    return sorted(found, key=lambda c: c["name"])


class BadRequest(ValueError):
    """The request is malformed: answered 400 with the message."""


def concept_prompt(prompt: str) -> str:
    return CONCEPT_TEMPLATE.format(prompt=prompt.strip().rstrip("."))


def parse_concepts(body: Any) -> tuple[str, int, int]:
    if not isinstance(body, dict):
        raise BadRequest("body must be a JSON object")
    prompt, n, seed = body.get("prompt"), body.get("n"), body.get("seed")
    if not isinstance(prompt, str) or not prompt.strip() or len(prompt) > MAX_PROMPT:
        raise BadRequest(f"prompt must be text of 1 to {MAX_PROMPT} characters")
    if not _whole(n) or not 1 <= n <= MAX_CONCEPTS:
        raise BadRequest(f"n must be a whole number from 1 to {MAX_CONCEPTS}")
    if not _whole(seed) or seed < 0:
        raise BadRequest("seed must be a whole number, 0 or more")
    return prompt.strip(), n, seed


def edit_prompt(instruction: str, prompt: str) -> str:
    return EDIT_TEMPLATE.format(instruction=instruction.strip().rstrip("."), prompt=prompt.strip().rstrip("."))


def view_prompt(view: str, prompt: str) -> str:
    return VIEW_TEMPLATE.format(view=VIEWS[view], prompt=prompt.strip().rstrip("."))


def parse_edit(body: Any) -> tuple[bytes, str, str, int, int]:
    """/edit: a reference image, what to change, the object's description, how many, the seed."""
    image = _png(body)
    instruction = body.get("instruction")
    if not isinstance(instruction, str) or not instruction.strip() or len(instruction) > MAX_INSTRUCTION:
        raise BadRequest(f"instruction must be text of 1 to {MAX_INSTRUCTION} characters")
    prompt, n, seed = parse_concepts(body)
    return image, instruction.strip(), prompt, n, seed


def parse_views(body: Any) -> tuple[bytes, str, list[str], int]:
    """/views: a reference image, the object's description, which views, the seed."""
    image = _png(body)
    views, prompt, seed = body.get("views"), body.get("prompt"), body.get("seed")
    if not isinstance(views, list) or not views or len(views) > len(VIEWS) or any(v not in VIEWS for v in views):
        raise BadRequest(f"views must be a list of {', '.join(VIEWS)}")
    if not isinstance(prompt, str) or not prompt.strip() or len(prompt) > MAX_PROMPT:
        raise BadRequest(f"prompt must be text of 1 to {MAX_PROMPT} characters")
    if not _whole(seed) or seed < 0:
        raise BadRequest("seed must be a whole number, 0 or more")
    return image, prompt.strip(), views, seed


def _png(body: Any) -> bytes:
    if not isinstance(body, dict):
        raise BadRequest("body must be a JSON object")
    try:
        image = base64.b64decode(body.get("image", ""), validate=True)
    except (ValueError, TypeError):
        raise BadRequest("image must be a base64 PNG") from None
    if not image.startswith(b"\x89PNG") or len(image) > MAX_IMAGE_BYTES:
        raise BadRequest(f"image must be a PNG of at most {MAX_IMAGE_BYTES // 2**20} MB")
    return image


def parse_mesh(body: Any) -> tuple[bytes, int, int, str]:
    image = _png(body)
    seed, target, pipeline_type = body.get("seed"), body.get("target_triangles"), body.get("pipeline_type")
    if not _whole(seed) or seed < 0:
        raise BadRequest("seed must be a whole number, 0 or more")
    if target is None:
        target = DEFAULT_TARGET_TRIANGLES
    if not _whole(target) or not 1000 <= target <= 2_000_000:
        raise BadRequest("target_triangles must be from 1,000 to 2,000,000")
    if pipeline_type not in PIPELINE_TYPES:
        raise BadRequest(f"pipeline_type must be one of {', '.join(PIPELINE_TYPES)}")
    return image, seed, target, pipeline_type


def _whole(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


# --- the models (GPU only) ------------------------------------------------------------


class Models:
    """Both pipelines, loaded once. Every call holds the lock: one at a time."""

    def __init__(self, trellis_dir: Path) -> None:
        import torch
        from diffusers import Flux2KleinPipeline
        from huggingface_hub import snapshot_download

        self.torch = torch
        self.lock = threading.Lock()
        self.busy = False

        flux_dir = Path(snapshot_download(FLUX_MODEL))
        self.flux = Flux2KleinPipeline.from_pretrained(str(flux_dir), torch_dtype=torch.bfloat16)
        self.flux.enable_model_cpu_offload()  # holds no GPU memory between requests

        trellis_root = Path(snapshot_download(TRELLIS_MODEL))
        config = json.loads((trellis_root / "pipeline.json").read_text())
        config["args"]["rembg_model"]["args"]["model_name"] = MIT_REMBG
        (trellis_root / MIT_CONFIG).write_text(json.dumps(config, indent=2))
        from trellis2.pipelines import Trellis2ImageTo3DPipeline

        self.trellis = Trellis2ImageTo3DPipeline.from_pretrained(str(trellis_root), MIT_CONFIG)
        self.trellis.cuda()

        self.versions = {
            "flux2-klein-4b": _revision(flux_dir),
            "trellis2-4b": _revision(trellis_root),
            "trellis2-code": _git_commit(trellis_dir),
            "dinov3": _revision(Path(snapshot_download(DINOV3_MODEL))),
            "birefnet": _revision(Path(snapshot_download(MIT_REMBG))),
            "template": TEMPLATE_VERSION,
        }
        self.gpu = torch.cuda.get_device_name(0)

    def concepts(self, prompt: str, n: int, seed: int) -> list[dict[str, Any]]:
        return self._draw([(concept_prompt(prompt), seed + i, {}) for i in range(n)])

    def edit(self, png: bytes, instruction: str, prompt: str, n: int, seed: int) -> list[dict[str, Any]]:
        """n redraws of the reference image, changed as the instruction says."""
        reference = self._image(png)
        return self._draw([(edit_prompt(instruction, prompt), seed + i, {}) for i in range(n)], reference)

    def views(self, png: bytes, prompt: str, views: list[str], seed: int) -> list[dict[str, Any]]:
        """The reference image's object from each named side, one image per view."""
        reference = self._image(png)
        return self._draw([(view_prompt(v, prompt), seed + i, {"view": v}) for i, v in enumerate(views)], reference)

    def _image(self, png: bytes):
        from PIL import Image

        return Image.open(io.BytesIO(png)).convert("RGB")

    def _draw(self, jobs: list[tuple[str, int, dict]], reference=None) -> list[dict[str, Any]]:
        """FLUX.2 [klein], one image per (prompt, seed); with a reference image, from it."""
        torch = self.torch
        images = []
        for text_prompt, seed, extra in jobs:
            image = self.flux(
                prompt=text_prompt,
                **({"image": [reference]} if reference is not None else {}),
                height=CONCEPT_SIZE,
                width=CONCEPT_SIZE,
                guidance_scale=1.0,
                num_inference_steps=CONCEPT_STEPS,
                generator=torch.Generator(device="cuda").manual_seed(seed),
            ).images[0]
            buffer = io.BytesIO()
            image.save(buffer, format="PNG")
            images.append({"seed": seed, "png": base64.b64encode(buffer.getvalue()).decode("ascii"), **extra})
        torch.cuda.empty_cache()
        return images

    def mesh(self, png: bytes, seed: int, target: int, pipeline_type: str, workdir: Path) -> tuple[bytes, dict]:
        """The GLB, and what making it measured: how many faces the sampler
        produced before simplifying (the detail a resolution captures, which
        the exported triangle count no longer shows), each phase's time and
        the peak VRAM (whether a setting fits a 24 GB card)."""
        torch = self.torch
        try:
            torch.cuda.reset_peak_memory_stats()
            started = time.monotonic()
            mesh, sampled_faces = self.generate(png, seed, pipeline_type)
            sampled = time.monotonic()
            glb = self.export(mesh, target, workdir)
            return glb, {
                "sampled_faces": sampled_faces,
                "sample_seconds": round(sampled - started, 2),
                "export_seconds": round(time.monotonic() - sampled, 2),
                "peak_vram_gb": round(torch.cuda.max_memory_allocated() / 2**30, 2),
            }
        finally:
            torch.cuda.empty_cache()

    def generate(self, png: bytes, seed: int, pipeline_type: str):
        """TRELLIS.2's raw mesh with its voxel attributes, simplified for export,
        and its face count before simplifying."""
        from PIL import Image

        mesh = self.trellis.run(Image.open(io.BytesIO(png)), seed=seed, pipeline_type=pipeline_type)[0]
        sampled_faces = int(mesh.faces.shape[0])
        mesh.simplify(PRE_EXPORT_FACES)
        return mesh, sampled_faces

    def export(self, mesh, target: int, workdir: Path) -> bytes:
        """Remesh, unwrap and bake to a GLB (o_voxel.postprocess.to_glb)."""
        import o_voxel

        glb = o_voxel.postprocess.to_glb(
            vertices=mesh.vertices, faces=mesh.faces,
            attr_volume=mesh.attrs, coords=mesh.coords,
            attr_layout=mesh.layout, voxel_size=mesh.voxel_size,
            aabb=[[-0.5, -0.5, -0.5], [0.5, 0.5, 0.5]],
            decimation_target=target, texture_size=TEXTURE_SIZE,
            remesh=True, remesh_band=1, remesh_project=0, verbose=False,
        )
        path = workdir / f"mesh-{time.monotonic_ns()}.glb"
        glb.export(str(path))  # plain PNG textures: the contract reads them
        data = path.read_bytes()
        path.unlink()
        return data

    def vram_free_gb(self) -> float:
        free, _ = self.torch.cuda.mem_get_info()
        return round(free / 2**30, 1)


def _revision(snapshot: Path) -> str:
    """A Hugging Face snapshot folder is named by its commit: the exact weights."""
    return snapshot.name[:12]


def _git_commit(repo: Path) -> str:
    return subprocess.run(
        ["git", "-C", str(repo), "rev-parse", "--short=12", "HEAD"],
        capture_output=True, text=True, check=True,
    ).stdout.strip()


# --- HTTP -----------------------------------------------------------------------------


class State:
    models: Models | None = None
    detail = "loading models"
    workdir = Path("/tmp")
    noncommercial: list[dict[str, str]] = []


def make_handler(state: State) -> type[BaseHTTPRequestHandler]:
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            if self.path != "/health":
                return self._json(404, {"error": "not found"})
            models = state.models
            if models is None:
                return self._json(200, {"ready": False, "busy": False, "detail": state.detail,
                                        "noncommercial": state.noncommercial})
            return self._json(200, {
                "ready": True, "busy": models.busy, "gpu": models.gpu,
                "vram_free_gb": models.vram_free_gb(), "versions": models.versions,
                "noncommercial": state.noncommercial, "detail": state.detail,
            })

        def do_POST(self) -> None:
            parsers = {"/concepts": parse_concepts, "/edit": parse_edit, "/views": parse_views, "/mesh": parse_mesh}
            if self.path not in parsers:
                return self._json(404, {"error": "not found"})
            models = state.models
            if models is None:
                return self._json(503, {"error": state.detail})
            try:
                length = int(self.headers.get("Content-Length", "0"))
                body = json.loads(self.rfile.read(length) or b"null")
                request = parsers[self.path](body)
            except (BadRequest, ValueError) as exc:
                return self._json(400, {"error": str(exc)})

            with models.lock:
                models.busy = True
                started = time.monotonic()
                try:
                    if self.path != "/mesh":
                        draw = {"/concepts": models.concepts, "/edit": models.edit, "/views": models.views}
                        images = draw[self.path](*request)
                        seconds = time.monotonic() - started
                        return self._json(200, {
                            "images": images, "seconds": round(seconds, 2), "versions": models.versions,
                            "noncommercial": state.noncommercial,
                        })
                    glb, stats = models.mesh(*request, workdir=state.workdir)
                    seconds = time.monotonic() - started
                    self.send_response(200)
                    self.send_header("Content-Type", "model/gltf-binary")
                    self.send_header("Content-Length", str(len(glb)))
                    self.send_header("X-GPU-Seconds", f"{seconds:.2f}")
                    self.send_header("X-Versions", json.dumps(models.versions))
                    self.send_header("X-Noncommercial", json.dumps(state.noncommercial))
                    self.send_header("X-Mesh-Stats", json.dumps(stats))
                    self.end_headers()
                    self.wfile.write(glb)
                except Exception as exc:  # a failed generation is an answer, not a crash
                    return self._json(500, {"error": f"{type(exc).__name__}: {exc}"[:500]})
                finally:
                    models.busy = False

        def _json(self, status: int, payload: dict[str, Any]) -> None:
            data = json.dumps(payload).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def log_message(self, fmt: str, *args: Any) -> None:
            print(f"{self.log_date_time_string()} {fmt % args}", flush=True)

    return Handler


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--trellis", type=Path, required=True, help="the TRELLIS.2 checkout")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8100)
    parser.add_argument("--workdir", type=Path, default=Path("/root/gpu-work"))
    args = parser.parse_args()
    os.environ.setdefault("OPENCV_IO_ENABLE_OPENEXR", "1")
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

    state = State()
    state.workdir = args.workdir
    state.noncommercial = noncommercial_components()
    if state.noncommercial:
        print(f"non-commercial components installed: {[c['name'] for c in state.noncommercial]}; "
              "output is evaluation-only", flush=True)
    args.workdir.mkdir(parents=True, exist_ok=True)
    # Serve /health at once, so the worker can see it loading instead of nothing
    server = ThreadingHTTPServer((args.host, args.port), make_handler(state))
    threading.Thread(target=server.serve_forever, daemon=True).start()
    print(f"listening on {args.host}:{args.port}, loading models", flush=True)

    started = time.monotonic()
    models = Models(args.trellis)
    print(f"models loaded in {time.monotonic() - started:.0f}s: {models.versions}", flush=True)
    state.detail = "warming up"
    # The first job of each model is several times slower (kernels compile, caches
    # fill): pay that now, not on a reviewer's job.
    warm = models.concepts("a wooden chair", 1, 0)[0]
    models.mesh(base64.b64decode(warm["png"]), 0, 20000, "512", args.workdir)
    state.models = models
    state.detail = f"ready after {time.monotonic() - started:.0f}s"
    print(state.detail, flush=True)
    threading.Event().wait()  # serve until killed


if __name__ == "__main__":
    main()
