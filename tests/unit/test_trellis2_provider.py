"""The trellis2 provider against a fake GPU server: no GPU, no network beyond loopback."""

from __future__ import annotations

import base64
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

from assetpipe.config import load_settings
from assetpipe.providers import build_providers
from assetpipe.providers.base import MeshParams, ProviderError, ProviderUnavailable
from assetpipe.providers.trellis2 import Trellis2Provider, version_string

PNG = b"\x89PNG\r\n\x1a\n" + b"fake image"
GLB = b"glTF" + b"\x02\x00\x00\x00" + b"fake mesh"
VERSIONS = {"flux2-klein-4b": "aaa", "trellis2-4b": "bbb", "template": "1"}
NVDIFFRAST = [{"name": "nvdiffrast", "version": "0.4.0", "licence": "NVIDIA Source Code License"}]
MESH_STATS = {"sampled_faces": 1_843_212, "sample_seconds": 30.1, "export_seconds": 11.4, "peak_vram_gb": 14.2}


class FakeGpu:
    """Answers like gpu/server.py; `mode` switches it into failure cases."""

    def __init__(self) -> None:
        self.mode = "ok"
        self.noncommercial = NVDIFFRAST
        # X-Mesh-Stats as sent; None: a server from before decision 0010 sends none
        self.mesh_stats: str | None = json.dumps(MESH_STATS)
        self.requests: list[dict] = []
        fake = self

        class Handler(BaseHTTPRequestHandler):
            def do_GET(self) -> None:
                self._reply(200, {"ready": fake.mode != "loading", "detail": "warming up",
                                  "gpu": "RTX 3090", "vram_free_gb": 20.1, "versions": VERSIONS,
                                  "noncommercial": fake.noncommercial})

            def do_POST(self) -> None:
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                fake.requests.append({"path": self.path, **body})
                if fake.mode == "busy":
                    return self._reply(503, {"error": "loading models"})
                if fake.mode == "broken":
                    return self._reply(500, {"error": "CUDA out of memory"})
                if fake.mode == "garbage":
                    return self._raw(200, b"<html>not json</html>", {})
                if self.path in ("/concepts", "/edit", "/views"):
                    if self.path == "/views":
                        images = [{"seed": body["seed"] + i, "png": base64.b64encode(PNG).decode(), "view": v}
                                  for i, v in enumerate(body["views"])]
                    else:
                        images = [{"seed": body["seed"] + i, "png": base64.b64encode(PNG).decode()}
                                  for i in range(body["n"])]
                    return self._reply(200, {"images": images, "seconds": 3.2, "versions": VERSIONS,
                                             "noncommercial": fake.noncommercial})
                headers = {"X-GPU-Seconds": "41.5", "X-Versions": json.dumps(VERSIONS),
                           "X-Noncommercial": json.dumps(fake.noncommercial)}
                if fake.mesh_stats is not None:
                    headers["X-Mesh-Stats"] = fake.mesh_stats
                self._raw(200, GLB, headers)

            def _reply(self, status: int, payload: dict) -> None:
                self._raw(status, json.dumps(payload).encode(), {"Content-Type": "application/json"})

            def _raw(self, status: int, data: bytes, headers: dict) -> None:
                self.send_response(status)
                for key, value in headers.items():
                    self.send_header(key, value)
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def log_message(self, *args) -> None:
                pass

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.server.server_port}"
        threading.Thread(target=self.server.serve_forever, daemon=True).start()


@pytest.fixture
def gpu():
    fake = FakeGpu()
    yield fake
    fake.server.shutdown()


@pytest.fixture
def provider(gpu: FakeGpu) -> Trellis2Provider:
    return Trellis2Provider(gpu.url, "512", "LicenseRef-Proprietary")


def test_concepts_are_written_with_their_seeds(provider: Trellis2Provider, gpu: FakeGpu, tmp_path: Path) -> None:
    images = provider.generate_concepts("a wooden rocking horse", 4, 100, tmp_path)
    assert [image.seed for image in images] == [100, 101, 102, 103]
    assert all(image.path.read_bytes() == PNG for image in images)
    assert gpu.requests == [{"path": "/concepts", "prompt": "a wooden rocking horse", "n": 4, "seed": 100}]


def test_one_request_s_gpu_time_is_shared_by_its_images(provider: Trellis2Provider, tmp_path: Path) -> None:
    concepts = provider.generate_concepts("a teapot", 4, 7, tmp_path / "c")
    views = provider.generate_views(concepts[0].path, "a teapot", ["back", "side", "top"], 7, tmp_path / "v")
    assert [image.gpu_seconds for image in concepts] == [pytest.approx(0.8)] * 4  # 3.2 s over four
    assert sum(image.gpu_seconds for image in views) == pytest.approx(3.2)


def test_a_mesh_carries_the_target_the_setting_and_reports_up_and_gpu_time(
    provider: Trellis2Provider, gpu: FakeGpu, tmp_path: Path
) -> None:
    image = tmp_path / "concept.png"
    image.write_bytes(PNG)
    raw = provider.generate_mesh(image, MeshParams(seed=7, target_triangles=30000), tmp_path / "out")
    assert raw.path.read_bytes() == GLB
    assert (raw.up_axis, raw.gpu_seconds) == ("+Y", 41.5)
    (sent,) = gpu.requests
    assert (sent["seed"], sent["target_triangles"], sent["pipeline_type"]) == (7, 30000, "512")
    assert base64.b64decode(sent["image"]) == PNG
    # the default it filled in, and what the server measured
    assert (raw.settings, raw.stats) == ({"pipeline_type": "512"}, MESH_STATS)


def test_a_server_without_mesh_stats_still_meshes(provider: Trellis2Provider, gpu: FakeGpu, tmp_path: Path) -> None:
    image = tmp_path / "concept.png"
    image.write_bytes(PNG)
    gpu.mesh_stats = None
    assert provider.generate_mesh(image, MeshParams(seed=7), tmp_path / "a").stats == {}
    for malformed in ("not json", "[1, 2]"):
        gpu.mesh_stats = malformed
        with pytest.raises(ProviderError, match="malformed headers"):
            provider.generate_mesh(image, MeshParams(seed=7), tmp_path / "b")


def test_the_model_version_names_every_revision_but_no_setting(provider: Trellis2Provider) -> None:
    # The resolution is per mesh (part_jobs.mesh_generation), not per job
    assert provider.model_version == "trellis2 flux2-klein-4b@aaa trellis2-4b@bbb concept-template@1"
    assert version_string(VERSIONS) == provider.model_version


def test_health_and_capabilities(provider: Trellis2Provider, gpu: FakeGpu) -> None:
    health = provider.health()
    assert health.ok and "RTX 3090" in health.detail
    gpu.mode = "loading"
    assert not provider.health().ok
    capabilities = provider.capabilities()
    assert capabilities.poly_target and capabilities.text_conditioning


def test_output_is_evaluation_only_while_the_stack_has_non_commercial_parts(
    provider: Trellis2Provider, gpu: FakeGpu, tmp_path: Path
) -> None:
    """nvdiffrast is licensed for research and evaluation only (decision 0005)."""
    assert provider.capabilities().output_licence == "LicenseRef-Evaluation-Only"
    gpu.noncommercial = []  # the stack after the licence fix
    provider.generate_concepts("a crate", 1, 0, tmp_path)  # every reply refreshes it
    assert provider.capabilities().output_licence == "LicenseRef-Proprietary"
    gpu.noncommercial = NVDIFFRAST
    provider.generate_mesh(tmp_path / "concept-0.png", MeshParams(seed=0), tmp_path / "out")
    assert provider.capabilities().output_licence == "LicenseRef-Evaluation-Only"


def test_not_knowing_counts_as_non_commercial() -> None:
    provider = Trellis2Provider("http://127.0.0.1:9", "512", "LicenseRef-Proprietary")
    assert provider.capabilities().output_licence == "LicenseRef-Evaluation-Only"


@pytest.mark.parametrize(
    ("mode", "error", "message"),
    [
        ("busy", ProviderUnavailable, "not ready"),
        ("broken", ProviderError, "CUDA out of memory"),
        ("garbage", ProviderError, "not JSON"),
    ],
)
def test_failures_map_onto_provider_errors(
    provider: Trellis2Provider, gpu: FakeGpu, tmp_path: Path, mode: str, error: type, message: str
) -> None:
    gpu.mode = mode
    with pytest.raises(error, match=message):
        provider.generate_concepts("a crate", 1, 0, tmp_path)


def test_no_server_is_unavailable_so_the_task_retries(tmp_path: Path) -> None:
    provider = Trellis2Provider("http://127.0.0.1:9", "512", "LicenseRef-Proprietary")
    with pytest.raises(ProviderUnavailable, match="unreachable"):
        provider.generate_concepts("a crate", 1, 0, tmp_path)
    assert not provider.health().ok


BASE = {"DATABASE_URL": "postgresql+psycopg://u:p@localhost:5432/db"}


def test_the_gpu_provider_exists_only_with_a_gpu_url(tmp_path: Path) -> None:
    assert set(build_providers(load_settings({**BASE, "FIXTURES_DIR": str(tmp_path)}))) == {"fixture"}
    settings = load_settings({**BASE, "FIXTURES_DIR": str(tmp_path), "GPU_URL": "http://gpu-tunnel:8100/"})
    providers = build_providers(settings)
    assert set(providers) == {"fixture", "trellis2"}
    assert providers["trellis2"].base_url == "http://gpu-tunnel:8100"


def test_an_edit_sends_the_reference_and_the_instruction(provider: Trellis2Provider, gpu: FakeGpu, tmp_path: Path) -> None:
    reference = tmp_path / "chosen.png"
    reference.write_bytes(PNG)
    images = provider.edit_concepts(reference, "all eight legs visible", "a spider", 2, 2000, tmp_path / "out")
    assert [i.seed for i in images] == [2000, 2001] and all(i.view is None for i in images)
    (sent,) = gpu.requests
    assert (sent["path"], sent["instruction"], sent["prompt"], sent["n"]) == ("/edit", "all eight legs visible", "a spider", 2)
    assert base64.b64decode(sent["image"]) == PNG


def test_views_come_back_tagged_with_their_side(provider: Trellis2Provider, gpu: FakeGpu, tmp_path: Path) -> None:
    reference = tmp_path / "chosen.png"
    reference.write_bytes(PNG)
    images = provider.generate_views(reference, "a spider", ["back", "top"], 7, tmp_path / "out")
    assert [(i.view, i.path.name) for i in images] == [("back", "view-back.png"), ("top", "view-top.png")]
    assert provider.capabilities().image_editing


def test_a_mesh_can_ask_for_another_resolution(provider: Trellis2Provider, gpu: FakeGpu, tmp_path: Path) -> None:
    image = tmp_path / "concept.png"
    image.write_bytes(PNG)
    raw = provider.generate_mesh(image, MeshParams(seed=1, pipeline_type="1024_cascade"), tmp_path / "out")
    assert gpu.requests[-1]["pipeline_type"] == "1024_cascade"
    assert raw.settings == {"pipeline_type": "1024_cascade"}
